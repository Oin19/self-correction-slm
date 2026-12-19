"""DPO preference-pair collection, independent execution validation, and training entry points."""

import ast
import hashlib
import inspect
import json
import os
import re
import statistics
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple

from src.debugging.debug_loop import _execute, agentic_debug_loop, batch_agentic_debug_loop
from src.utils.repro import (
    collect_checkpoint_lineage,
    compute_file_sha256,
    git_commit_sha,
    set_global_seed,
    write_runtime_manifest,
)
from src.utils.test_cases import normalize_tests

if TYPE_CHECKING:
    from datasets import Dataset


def _apply_trl_transformers_compat_shims() -> None:
    """Ensure trl<0.12 DPOTrainer works cleanly with newer transformers (>=4.46 / 5.x)."""
    try:
        import transformers.models.auto.modeling_auto as _modeling_auto

        if not hasattr(_modeling_auto, "MODEL_FOR_VISION_2_SEQ_MAPPING_NAMES"):
            _modeling_auto.MODEL_FOR_VISION_2_SEQ_MAPPING_NAMES = getattr(
                _modeling_auto, "MODEL_FOR_IMAGE_TEXT_TO_TEXT_MAPPING_NAMES", {}
            )
    except Exception:
        pass

    try:
        from transformers import Trainer

        if not getattr(Trainer.__init__, "_trl_compat_patched", False):
            orig_init = Trainer.__init__
            sig = inspect.signature(orig_init)
            if "tokenizer" not in sig.parameters and "processing_class" in sig.parameters:

                def _patched_trainer_init(self, *args, _orig=orig_init, **kwargs):
                    if "tokenizer" in kwargs and "processing_class" not in kwargs:
                        kwargs["processing_class"] = kwargs.pop("tokenizer")
                    elif "tokenizer" in kwargs:
                        kwargs.pop("tokenizer")
                    return _orig(self, *args, **kwargs)

                _patched_trainer_init._trl_compat_patched = True
                Trainer.__init__ = _patched_trainer_init
    except Exception:
        pass


def parse_apps_test_cases(prob: dict) -> list:
    """Extract executor-ready tests via the same normalizer PPO/eval use."""
    return normalize_tests(prob)


def make_preference_pairs(
    problems,
    model,
    tokenizer,
    K: int = 3,
    seed: int = 42,
    checkpoint_path: Optional[str] = None,
    max_gen_time: Optional[float] = None,
):
    """Collect (chosen, rejected) preference pairs from execution debug loop rollouts.

    When ``checkpoint_path`` is set, each problem's outcome (pair or ``None``) is
    appended to a JSONL file immediately after it is processed, so an interrupted
    or frozen run resumes without recomputing finished problems.
    """
    from datasets import Dataset

    set_global_seed(seed)
    pairs: List[dict] = []
    processed: dict = {}

    if checkpoint_path and os.path.exists(checkpoint_path):
        with open(checkpoint_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    entry = json.loads(line)
                except json.JSONDecodeError:
                    continue  # interrupted mid-write: that problem is reprocessed
                processed[entry["idx"]] = entry.get("pair")
        pairs = [p for p in processed.values() if p]
        print(
            f"Resuming from {checkpoint_path}: {len(processed)} problems already "
            f"processed, {len(pairs)} pairs recovered.",
            flush=True,
        )

    total = len(problems)
    print(f"Starting DPO preference pair generation across {total} APPS problems (seed={seed})...", flush=True)

    ck = open(checkpoint_path, "a", encoding="utf-8") if checkpoint_path else None
    if ck and os.path.getsize(checkpoint_path) > 0:
        with open(checkpoint_path, "rb") as f:
            f.seek(-1, os.SEEK_END)
            if f.read(1) != b"\n":
                ck.write("\n")  # interrupted write left no newline: don't merge records
    try:
        for idx, prob in enumerate(problems):
            if idx in processed:
                continue
            question = prob.get("question", prob.get("prompt", ""))
            test_cases = parse_apps_test_cases(prob)
            pair = None
            if test_cases:
                history = agentic_debug_loop(
                    model, tokenizer, question, test_cases, K=K, max_gen_time=max_gen_time
                )

                ac_turns = [h for h in history if h["result"]["status"] == "AC"]
                bad_turns = [h for h in history if h["result"]["status"] in ("CE", "RE", "WA", "TLE", "MLE")]

                if ac_turns and bad_turns:
                    pair = {
                        "prompt": question,
                        "chosen": ac_turns[0]["code"],
                        "rejected": bad_turns[0]["code"],
                    }
                # No reference-solution fallback: DPO pairs must come from the model's
                # own execution-grounded rollouts so the comparison remains methodologically clean.

            processed[idx] = pair
            if pair:
                pairs.append(pair)
            if ck:
                ck.write(json.dumps({"idx": idx, "pair": pair}) + "\n")
                ck.flush()

            if (idx + 1) % 5 == 0 or (idx + 1) == total:
                print(
                    f"   [Progress: {idx + 1}/{total}] Generated {len(pairs)} preference pairs...",
                    flush=True,
                )
    finally:
        if ck:
            ck.close()

    return Dataset.from_list(pairs)


def is_severed_snippet(code: str) -> bool:
    """Detect inline-backtick extraction artifacts (e.g. standalone `print(fn(...))` lines with no definition or stdin read)."""
    if not isinstance(code, str) or not code.strip():
        return True
    lines = [ln.strip() for ln in code.strip().splitlines() if ln.strip() and not ln.strip().startswith("#")]
    if not lines:
        return True
    joined = "\n".join(lines)
    has_def_or_stdin = any(kw in joined for kw in ("def ", "class ", "input(", "sys.stdin"))
    if not has_def_or_stdin and all(ln.startswith("print(") for ln in lines):
        return True
    return False


def _strip_import_lines(code: str) -> str:
    kept = []
    for ln in (code or "").splitlines():
        s = ln.strip()
        if s.startswith("import ") or s.startswith("from "):
            continue
        if s:
            kept.append(s)
    return "\n".join(kept)


def _normalize_class_self_wrapper(code: str) -> str:
    lines = []
    for ln in (code or "").splitlines():
        s = ln.strip()
        if not s or s.startswith("class Solution"):
            continue
        s = re.sub(r"\bself\s*,\s*", "", s)
        s = re.sub(r"\(\s*self\s*\)", "()", s)
        s = s.replace("self.", "")
        lines.append(s)
    return "\n".join(lines)


def classify_repair_category(chosen: str, rejected: str, rejected_status: str = "") -> str:
    """Deterministically categorize how ``chosen`` repaired ``rejected``."""
    if rejected_status == "CE":
        return "syntax_or_indentation_repair"
    try:
        ast.parse(rejected or "")
    except SyntaxError:
        return "syntax_or_indentation_repair"

    if _strip_import_lines(chosen) == _strip_import_lines(rejected):
        return "import_or_dependency_repair"

    if _normalize_class_self_wrapper(chosen) == _normalize_class_self_wrapper(rejected):
        return "signature_or_self_repair"

    # Check if function definitions match identically and only top-level entrypoint/IO wrapper changed
    try:
        c_tree = ast.parse(chosen or "")
        r_tree = ast.parse(rejected or "")
        c_defs = [ast.unparse(n) for n in c_tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef))]
        r_defs = [ast.unparse(n) for n in r_tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef))]
        if c_defs and c_defs == r_defs:
            return "io_or_entrypoint_wrapper_repair"
    except Exception:
        pass

    return "algorithmic_logic_repair"


def _measure_token_len(text: str, tokenizer) -> Tuple[int, str]:
    if tokenizer is not None and callable(tokenizer):
        try:
            enc = tokenizer(text, add_special_tokens=True, truncation=False)
            ids = enc["input_ids"] if isinstance(enc, dict) else getattr(enc, "input_ids", enc)
            if ids and isinstance(ids[0], list):
                ids = ids[0]
            return (len(ids), "measured_tokenizer")
        except Exception:
            pass
    if tokenizer is not None and hasattr(tokenizer, "encode"):
        try:
            return (len(tokenizer.encode(text)), "measured_tokenizer")
        except Exception:
            pass
    return (max(1, int(round(len(text or "") / 3.6))), "estimated_char_div_3.6")


def compute_dpo_truncation_stats(
    pairs: List[Dict[str, Any]],
    tokenizer=None,
    max_prompt_length: int = 768,
    max_length: int = 1280,
) -> Dict[str, Any]:
    """Compute exact prompt and full-sequence token truncation statistics for DPO pairs."""
    if not pairs:
        return {
            "num_pairs": 0,
            "token_count_source": "measured_tokenizer" if tokenizer is not None else "estimated_char_div_3.6",
            "max_prompt_length": max_prompt_length,
            "max_length": max_length,
            "prompts_truncated_count": 0,
            "prompts_truncated_rate": 0.0,
            "legacy_128_prompts_truncated_count": 0,
            "legacy_128_prompts_truncated_rate": 0.0,
            "any_sequence_truncated_count": 0,
            "any_sequence_truncated_rate": 0.0,
        }

    p_lens: List[int] = []
    c_tot_lens: List[int] = []
    r_tot_lens: List[int] = []
    source = "estimated_char_div_3.6"
    for p in pairs:
        pr = str(p.get("prompt", ""))
        ch = str(p.get("chosen", ""))
        rj = str(p.get("rejected", ""))
        plen, source = _measure_token_len(pr, tokenizer)
        clen, _ = _measure_token_len(pr + "\n" + ch, tokenizer)
        rlen, _ = _measure_token_len(pr + "\n" + rj, tokenizer)
        p_lens.append(plen)
        c_tot_lens.append(clen)
        r_tot_lens.append(rlen)

    sorted_p = sorted(p_lens)
    p95_idx = min(len(sorted_p) - 1, int(round(0.95 * (len(sorted_p) - 1))))
    p_trunc = sum(1 for x in p_lens if x > max_prompt_length)
    p_trunc_128 = sum(1 for x in p_lens if x > 128)
    c_trunc = sum(1 for x in c_tot_lens if x > max_length)
    r_trunc = sum(1 for x in r_tot_lens if x > max_length)
    any_seq_trunc = sum(
        1 for c_l, r_l in zip(c_tot_lens, r_tot_lens) if c_l > max_length or r_l > max_length
    )
    n = len(pairs)
    return {
        "num_pairs": n,
        "token_count_source": source,
        "max_prompt_length": max_prompt_length,
        "max_length": max_length,
        "prompt_tokens_min": min(p_lens),
        "prompt_tokens_median": round(float(statistics.median(p_lens)), 1),
        "prompt_tokens_mean": round(float(statistics.mean(p_lens)), 1),
        "prompt_tokens_p95": sorted_p[p95_idx],
        "prompt_tokens_max": max(p_lens),
        "prompts_truncated_count": p_trunc,
        "prompts_truncated_rate": round(p_trunc / n, 4),
        "legacy_128_prompts_truncated_count": p_trunc_128,
        "legacy_128_prompts_truncated_rate": round(p_trunc_128 / n, 4),
        "chosen_total_tokens_max": max(c_tot_lens),
        "rejected_total_tokens_max": max(r_tot_lens),
        "chosen_sequences_truncated_count": c_trunc,
        "rejected_sequences_truncated_count": r_trunc,
        "any_sequence_truncated_count": any_seq_trunc,
        "any_sequence_truncated_rate": round(any_seq_trunc / n, 4),
    }


def validate_and_deduplicate_dpo_pairs(
    raw_entries: List[Dict[str, Any]],
    problems=None,
    tokenizer=None,
    max_prompt_length: int = 768,
    max_length: int = 1280,
    sft_checkpoint_path: Optional[str] = None,
    report_out_path: Optional[str] = None,
    verified_jsonl_out_path: Optional[str] = None,
    exec_timeout: float = 4.0,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Deduplicate and independently verify DPO preference pairs in the Python execution sandbox.

    Accepts either checkpoint rows ``{"idx": idx, "pair": {...}}`` or direct pair dicts
    ``{"prompt": ..., "chosen": ..., "rejected": ..., "idx": ...}``.
    """
    total_records = len(raw_entries)
    candidate_records = 0
    severed_dropped = 0
    identical_dropped = 0
    duplicates_dropped = 0
    missing_tests_dropped = 0
    chosen_not_ac_dropped = 0
    rejected_Unexpected_ac_dropped = 0

    seen_exact_keys = set()
    seen_prompt_chosen_keys = set()
    verified_pairs: List[Dict[str, Any]] = []
    category_counts: Dict[str, int] = {}
    rejected_status_counts: Dict[str, int] = {}

    for pos, item in enumerate(raw_entries):
        if not isinstance(item, dict):
            continue
        if "pair" in item:
            pair = item.get("pair")
            prob_idx = item.get("idx", pos)
            explicit_tests = item.get("test_cases")
        else:
            pair = item
            prob_idx = item.get("idx", pos)
            explicit_tests = item.get("test_cases")

        if not pair or not isinstance(pair, dict):
            continue
        candidate_records += 1

        prompt = str(pair.get("prompt", "")).strip()
        chosen = str(pair.get("chosen", "")).strip()
        rejected = str(pair.get("rejected", "")).strip()

        if not prompt or not chosen or not rejected or chosen == rejected:
            identical_dropped += 1
            continue

        if is_severed_snippet(chosen) or is_severed_snippet(rejected):
            severed_dropped += 1
            continue

        exact_key = hashlib.sha256(f"{prompt}\0{chosen}\0{rejected}".encode("utf-8")).hexdigest()
        pc_key = hashlib.sha256(f"{prompt}\0{chosen}".encode("utf-8")).hexdigest()
        if exact_key in seen_exact_keys or pc_key in seen_prompt_chosen_keys:
            duplicates_dropped += 1
            continue

        tests = explicit_tests
        if tests is None and problems is not None and isinstance(prob_idx, int) and 0 <= prob_idx < len(problems):
            tests = parse_apps_test_cases(problems[prob_idx])
        if not tests:
            missing_tests_dropped += 1
            continue

        chosen_res = _execute(chosen, tests, timeout=exec_timeout)
        if chosen_res.status != "AC":
            chosen_not_ac_dropped += 1
            continue

        rejected_res = _execute(rejected, tests, timeout=exec_timeout)
        if rejected_res.status == "AC":
            rejected_Unexpected_ac_dropped += 1
            continue

        seen_exact_keys.add(exact_key)
        seen_prompt_chosen_keys.add(pc_key)

        cat = classify_repair_category(chosen, rejected, rejected_status=rejected_res.status)
        category_counts[cat] = category_counts.get(cat, 0) + 1
        rejected_status_counts[rejected_res.status] = rejected_status_counts.get(rejected_res.status, 0) + 1

        verified_pairs.append(
            {
                "idx": prob_idx,
                "prompt": pair["prompt"],
                "chosen": pair["chosen"],
                "rejected": pair["rejected"],
                "chosen_status": chosen_res.status,
                "rejected_status": rejected_res.status,
                "repair_category": cat,
                "pair_sha256": exact_key,
            }
        )

    trunc_stats = compute_dpo_truncation_stats(
        verified_pairs,
        tokenizer=tokenizer,
        max_prompt_length=max_prompt_length,
        max_length=max_length,
    )
    algo_count = category_counts.get("algorithmic_logic_repair", 0)
    report: Dict[str, Any] = {
        "protocol_version": "v2",
        "git_commit": git_commit_sha() or None,
        "total_scanned_records": total_records,
        "raw_non_null_candidates": candidate_records,
        "final_valid_pair_count": len(verified_pairs),
        "filtering_breakdown": {
            "severed_or_empty_snippet_dropped": severed_dropped,
            "identical_or_malformed_dropped": identical_dropped,
            "duplicates_dropped": duplicates_dropped,
            "missing_executable_tests_dropped": missing_tests_dropped,
            "chosen_failed_reexecution_dropped": chosen_not_ac_dropped,
            "rejected_passed_reexecution_dropped": rejected_Unexpected_ac_dropped,
        },
        "independent_execution_verified": True,
        "deduplicated": True,
        "repair_categories": category_counts,
        "algorithmic_logic_repair_count": algo_count,
        "algorithmic_logic_repair_share": round(algo_count / len(verified_pairs), 4) if verified_pairs else 0.0,
        "rejected_status_breakdown": rejected_status_counts,
        "prompt_and_sequence_truncation": trunc_stats,
        "sft_parent_checkpoint_lineage": collect_checkpoint_lineage(sft_checkpoint_path),
    }

    if verified_jsonl_out_path:
        os.makedirs(os.path.dirname(os.path.abspath(verified_jsonl_out_path)), exist_ok=True)
        with open(verified_jsonl_out_path, "w", encoding="utf-8") as f:
            for vp in verified_pairs:
                f.write(json.dumps(vp) + "\n")
        report["verified_pairs_jsonl"] = verified_jsonl_out_path
        report["verified_pairs_jsonl_sha256"] = compute_file_sha256(verified_jsonl_out_path)

    if report_out_path:
        os.makedirs(os.path.dirname(os.path.abspath(report_out_path)), exist_ok=True)
        with open(report_out_path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)

    return verified_pairs, report


def make_preference_pairs_v2(
    problems,
    model,
    tokenizer,
    K: int = 3,
    seed: int = 42,
    batch_size: int = 16,
    checkpoint_path: Optional[str] = None,
    verified_jsonl_out_path: Optional[str] = None,
    validation_report_out_path: Optional[str] = None,
    sft_checkpoint_path: Optional[str] = None,
    max_prompt_length: int = 768,
    max_length: int = 1280,
    max_gen_time: Optional[float] = None,
):
    """Protocol v2 batched DPO preference-pair collector with automatic deduplication & sandbox re-verification."""
    from datasets import Dataset

    set_global_seed(seed)
    raw_entries_by_idx: Dict[int, Dict[str, Any]] = {}

    if checkpoint_path:
        os.makedirs(os.path.dirname(os.path.abspath(checkpoint_path)) or ".", exist_ok=True)
        if os.path.exists(checkpoint_path):
            with open(checkpoint_path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        entry = json.loads(line)
                        raw_entries_by_idx[int(entry["idx"])] = entry
                    except Exception:
                        continue
            rec_cnt = sum(1 for e in raw_entries_by_idx.values() if e.get("pair"))
            print(
                f"[DPO v2] Resumed {len(raw_entries_by_idx)}/{len(problems)} problems "
                f"({rec_cnt} raw candidate pairs) from {checkpoint_path}",
                flush=True,
            )

    total = len(problems)
    pending = [idx for idx in range(total) if idx not in raw_entries_by_idx]
    print(
        f"[DPO v2] Scanning {len(pending)} remaining APPS problems (total={total}, batch_size={batch_size}, K={K}, seed={seed})...",
        flush=True,
    )

    ck = open(checkpoint_path, "a", encoding="utf-8") if checkpoint_path else None
    try:
        eff_bs = max(1, int(batch_size))
        for start in range(0, len(pending), eff_bs):
            batch_indices = pending[start : start + eff_bs]
            playable = []
            for idx in batch_indices:
                prob = problems[idx]
                q = prob.get("question", prob.get("prompt", ""))
                tc = parse_apps_test_cases(prob)
                if tc:
                    playable.append((idx, q, tc))
                else:
                    entry = {"idx": idx, "pair": None}
                    raw_entries_by_idx[idx] = entry
                    if ck:
                        ck.write(json.dumps(entry) + "\n")

            if playable:
                histories = batch_agentic_debug_loop(
                    model=model,
                    tokenizer=tokenizer,
                    problems=[x[1] for x in playable],
                    test_cases_list=[x[2] for x in playable],
                    K=K,
                    max_gen_time=max_gen_time,
                )
                for (idx, q, _tc), history in zip(playable, histories):
                    ac_turns = [
                        h for h in history
                        if h["result"]["status"] == "AC" and not is_severed_snippet(h.get("code", ""))
                    ]
                    bad_turns = [
                        h for h in history
                        if h["result"]["status"] in ("CE", "RE", "WA", "TLE", "MLE")
                        and not is_severed_snippet(h.get("code", ""))
                    ]
                    pair = None
                    if ac_turns and bad_turns:
                        pair = {
                            "prompt": q,
                            "chosen": ac_turns[0]["code"],
                            "rejected": bad_turns[0]["code"],
                        }
                    entry = {"idx": idx, "pair": pair}
                    raw_entries_by_idx[idx] = entry
                    if ck:
                        ck.write(json.dumps(entry) + "\n")
            if ck:
                ck.flush()
            done_n = len(raw_entries_by_idx)
            cand_n = sum(1 for e in raw_entries_by_idx.values() if e.get("pair"))
            print(f"   [DPO v2 Progress: {done_n}/{total}] Raw non-severed candidates: {cand_n}", flush=True)
    finally:
        if ck:
            ck.close()

    ordered_entries = [raw_entries_by_idx[i] for i in sorted(raw_entries_by_idx.keys())]
    verified_pairs, report = validate_and_deduplicate_dpo_pairs(
        ordered_entries,
        problems=problems,
        tokenizer=tokenizer,
        max_prompt_length=max_prompt_length,
        max_length=max_length,
        sft_checkpoint_path=sft_checkpoint_path,
        report_out_path=validation_report_out_path,
        verified_jsonl_out_path=verified_jsonl_out_path,
    )
    print(
        f"[DPO v2 Validation] Final verified & deduplicated pairs: {report['final_valid_pair_count']} | "
        f"Categories: {report['repair_categories']} | "
        f"Prompt trunc@{max_prompt_length}: {report['prompt_and_sequence_truncation']['prompts_truncated_count']}",
        flush=True,
    )
    train_rows = [{"prompt": p["prompt"], "chosen": p["chosen"], "rejected": p["rejected"]} for p in verified_pairs]
    return Dataset.from_list(train_rows), report


def run_dpo_training(
    model,
    tokenizer,
    preference_data,
    output_dir: str = "./checkpoints/dpo",
    beta: float = 0.1,
    learning_rate: float = 5e-5,
    num_train_epochs: int = 3,
    per_device_train_batch_size: int = 4,
    seed: int = 42,
    commit_sha: str = "",
    preference_split: str = "",
    debug_turns_k: int = 0,
    max_prompt_length: int = 768,
    max_length: int = 1280,
    sft_checkpoint_path: Optional[str] = None,
    validation_report: Optional[Dict[str, Any]] = None,
):
    """Run Direct Preference Optimization (DPO) training with explicit prompt/sequence budgets and runtime manifests."""
    _apply_trl_transformers_compat_shims()
    try:
        from transformers import Trainer
        from trl import DPOConfig, DPOTrainer
    except ImportError as e:
        raise ImportError(f"TRL library is required for DPO training. Install with `pip install trl`: {e}")

    # In trl<0.12, DPOTrainer.get_batch_samples(self, model, batch) was an eval generation helper
    # that collides with transformers>=4.46 Trainer.get_batch_samples(self, epoch_iterator, num_batches, device).
    if hasattr(Trainer, "get_batch_samples"):
        DPOTrainer.get_batch_samples = Trainer.get_batch_samples

    # Patch DPOTrainer.compute_loss for transformers >= 4.46 num_items_in_batch kwarg
    try:
        if not getattr(DPOTrainer.compute_loss, "_trl_compat_patched", False):
            orig_compute_loss = DPOTrainer.compute_loss
            sig = inspect.signature(orig_compute_loss)
            if "num_items_in_batch" not in sig.parameters and not any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
            ):

                def _patched_compute_loss(
                    self, model, inputs, return_outputs=False, *args, _orig=orig_compute_loss, **kwargs
                ):
                    return _orig(self, model, inputs, return_outputs=return_outputs)

                _patched_compute_loss._trl_compat_patched = True
                DPOTrainer.compute_loss = _patched_compute_loss
    except Exception:
        pass

    if not hasattr(model, "warnings_issued"):
        try:
            model.warnings_issued = {}
        except Exception:
            pass

    set_global_seed(seed)
    resolved_sha = commit_sha or git_commit_sha() or ""
    print(
        f"DPO seed={seed} commit={resolved_sha or 'unknown'} "
        f"max_prompt_length={max_prompt_length} max_length={max_length}",
        flush=True,
    )

    cfg_sig = inspect.signature(DPOConfig.__init__)
    cfg_has_varkw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in cfg_sig.parameters.values())
    cfg_kwargs: Dict[str, Any] = {
        "learning_rate": learning_rate,
        "num_train_epochs": num_train_epochs,
        "per_device_train_batch_size": per_device_train_batch_size,
        "output_dir": output_dir,
        "fp16": True,
        "seed": seed,
        "report_to": "none",
    }
    if "remove_unused_columns" in cfg_sig.parameters or cfg_has_varkw:
        cfg_kwargs["remove_unused_columns"] = False
    if "beta" in cfg_sig.parameters or cfg_has_varkw:
        cfg_kwargs["beta"] = beta
    if "max_length" in cfg_sig.parameters or cfg_has_varkw:
        cfg_kwargs["max_length"] = max_length
    if "max_prompt_length" in cfg_sig.parameters or cfg_has_varkw:
        cfg_kwargs["max_prompt_length"] = max_prompt_length
    dpo_config = DPOConfig(**cfg_kwargs)

    # On multi-GPU hosts (e.g. Kaggle T4 x2) when the model sits on a single GPU (device_map={'': 0}),
    # prevent transformers.Trainer from wrapping PeftModel in nn.DataParallel (which breaks PEFT disable_adapter in DPO).
    try:
        import torch

        if torch.cuda.is_available() and torch.cuda.device_count() > 1:
            hf_map = getattr(model, "hf_device_map", None)
            active_devs = [d for d in set(hf_map.values()) if d not in ("cpu", "disk")] if isinstance(hf_map, dict) else []
            if len(active_devs) <= 1:
                _ = dpo_config.device  # Trigger cached _setup_devices first
                dpo_config._n_gpu = 1
    except Exception:
        pass

    trainer_sig = inspect.signature(DPOTrainer.__init__)
    trainer_has_varkw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in trainer_sig.parameters.values())
    trainer_kwargs: Dict[str, Any] = {
        "model": model,
        "args": dpo_config,
        "train_dataset": preference_data,
    }
    if "ref_model" in trainer_sig.parameters or trainer_has_varkw:
        trainer_kwargs["ref_model"] = None
    if ("beta" in trainer_sig.parameters or trainer_has_varkw) and "beta" not in cfg_kwargs:
        trainer_kwargs["beta"] = beta
    if ("max_length" in trainer_sig.parameters or trainer_has_varkw) and "max_length" not in cfg_kwargs:
        trainer_kwargs["max_length"] = max_length
    if ("max_prompt_length" in trainer_sig.parameters or trainer_has_varkw) and "max_prompt_length" not in cfg_kwargs:
        trainer_kwargs["max_prompt_length"] = max_prompt_length

    if "processing_class" in trainer_sig.parameters:
        trainer_kwargs["processing_class"] = tokenizer
        dpo_trainer = DPOTrainer(**trainer_kwargs)
    elif "tokenizer" in trainer_sig.parameters:
        trainer_kwargs["tokenizer"] = tokenizer
        dpo_trainer = DPOTrainer(**trainer_kwargs)
    else:
        try:
            dpo_trainer = DPOTrainer(**trainer_kwargs, tokenizer=tokenizer)
        except TypeError:
            dpo_trainer = DPOTrainer(**trainer_kwargs, processing_class=tokenizer)

    try:
        import torch

        if torch.cuda.is_available() and torch.cuda.device_count() > 1:
            hf_map = getattr(model, "hf_device_map", None)
            active_devs = [d for d in set(hf_map.values()) if d not in ("cpu", "disk")] if isinstance(hf_map, dict) else []
            if len(active_devs) <= 1 and getattr(dpo_trainer.args, "_n_gpu", 1) > 1:
                dpo_trainer.args._n_gpu = 1
    except Exception:
        pass

    dpo_trainer.train()
    final_dir = f"{output_dir}/final"
    dpo_trainer.save_model(final_dir)
    if hasattr(tokenizer, "save_pretrained"):
        tokenizer.save_pretrained(final_dir)

    meta_payload = {
        "checkpoint_type": "dpo_execution_grounded",
        "preference_source": "model_generated_execution_rollouts",
        "reference_solution_fallback": False,
        "test_harness": "normalize_tests",
        "seed": seed,
        "commit_sha": resolved_sha or None,
        "beta": beta,
        "learning_rate": learning_rate,
        "num_train_epochs": num_train_epochs,
        "per_device_train_batch_size": per_device_train_batch_size,
        "max_prompt_length": max_prompt_length,
        "max_length": max_length,
        "num_preference_pairs": len(preference_data),
        "preference_split": preference_split,
        "debug_turns_k": debug_turns_k,
        "sft_parent_checkpoint": sft_checkpoint_path,
    }
    if validation_report is not None:
        meta_payload["pair_validation_summary"] = {
            "final_valid_pair_count": validation_report.get("final_valid_pair_count"),
            "repair_categories": validation_report.get("repair_categories"),
            "prompt_and_sequence_truncation": validation_report.get("prompt_and_sequence_truncation"),
        }
    with open(f"{final_dir}/dpo_metadata.json", "w", encoding="utf-8") as f:
        json.dump(meta_payload, f, indent=2)

    write_runtime_manifest(
        f"{final_dir}/run_manifest.json",
        payload={
            "stage": "dpo",
            "protocol_version": "v2",
            "seed": seed,
            "dataset": f"codeparrot/apps ({preference_split})",
            "hyperparameters": {
                "beta": beta,
                "learning_rate": learning_rate,
                "num_train_epochs": num_train_epochs,
                "per_device_train_batch_size": per_device_train_batch_size,
                "max_prompt_length": max_prompt_length,
                "max_length": max_length,
                "debug_turns_k": debug_turns_k,
                "num_verified_preference_pairs": len(preference_data),
            },
            "checkpoint_lineage": collect_checkpoint_lineage(final_dir, sft_checkpoint_path),
            "dpo_pair_validation": validation_report,
        },
        commit_sha=resolved_sha or None,
    )
    return dpo_trainer
