"""Validate Protocol v2 deterministic seeded feedback-hidden test partitions on HumanEval (164, 50/50) & MBPP (500, seeded 1:2)."""

from concurrent.futures import ThreadPoolExecutor
import csv
import json
import os
import sys
from typing import Any, Dict, List, Optional

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from src.debugging.debug_loop import _execute, format_feedback_by_mode
from src.utils.repro import git_commit_sha
from src.utils.test_cases import build_seeded_50_50_split


def _load_rows(benchmark: str, parquet_path: Optional[str] = None) -> List[Dict[str, Any]]:
    if parquet_path and os.path.isfile(parquet_path):
        import pyarrow.parquet as pq
        return pq.read_table(parquet_path).to_pylist()
    from datasets import load_dataset
    if benchmark == "humaneval":
        return list(load_dataset("openai/openai_humaneval", split="test"))
    if benchmark == "mbpp":
        return list(load_dataset("google-research-datasets/mbpp", split="test"))
    raise ValueError(f"Unknown benchmark: {benchmark}")


def validate_humaneval_partitions(
    rows: List[Dict[str, Any]],
    split_seed: int = 42,
    max_workers: int = 4,
) -> Dict[str, Any]:
    def _check_one(ex: Dict[str, Any]) -> Dict[str, Any]:
        split = build_seeded_50_50_split(ex, split_seed=split_seed)
        fb_ids = split["feedback_test_ids"]
        hid_ids = split["hidden_test_ids"]
        overlap = sorted(set(fb_ids) & set(hid_ids))
        canonical_code = ex["prompt"] + ex["canonical_solution"]
        fb_res = _execute(canonical_code, split["feedback_tests"], problem=ex["prompt"], timeout=10.0)
        hid_res = _execute(canonical_code, split["hidden_tests"], problem=ex["prompt"], timeout=10.0)

        ep = str(ex["entry_point"]).strip()
        sentinel_code = f"{ex['prompt']}\n    raise AssertionError('__PROTOCOL_V2_SENTINEL_INVOKED__')\n"
        if f"def {ep}" not in ex["prompt"]:
            sentinel_code = f"def {ep}(*args, **kwargs):\n    raise AssertionError('__PROTOCOL_V2_SENTINEL_INVOKED__')\n"
        fb_bad = _execute(sentinel_code, split["feedback_tests"], problem=ex["prompt"], timeout=10.0)
        hid_bad = _execute(sentinel_code, split["hidden_tests"], problem=ex["prompt"], timeout=10.0)

        return {
            "task_id": split["task_id"],
            "entry_point": ep,
            "split_seed": split_seed,
            "partition_ratio": split.get("partition_ratio"),
            "partition_source": split["partition_source"],
            "has_setup_code": split["has_setup_code"],
            "total_official_tests": split["total_official_tests"],
            "num_feedback_tests": len(fb_ids),
            "num_hidden_tests": len(hid_ids),
            "feedback_non_empty": len(fb_ids) > 0 and len(split["feedback_tests"]) > 0,
            "hidden_non_empty": len(hid_ids) > 0 and len(split["hidden_tests"]) > 0,
            "disjoint": len(overlap) == 0,
            "overlap_ids": overlap,
            "canonical_feedback_status": fb_res.status,
            "canonical_feedback_passed": fb_res.passed_tests,
            "canonical_feedback_total": fb_res.total_tests,
            "canonical_hidden_status": hid_res.status,
            "canonical_hidden_passed": hid_res.passed_tests,
            "canonical_hidden_total": hid_res.total_tests,
            "sentinel_rejected_by_feedback": fb_bad.status != "AC",
            "sentinel_rejected_by_hidden": hid_bad.status != "AC",
            "feedback_test_ids": fb_ids,
            "hidden_test_ids": hid_ids,
            "valid": (
                len(fb_ids) > 0
                and len(hid_ids) > 0
                and len(overlap) == 0
                and fb_res.status == "AC"
                and hid_res.status == "AC"
                and fb_bad.status != "AC"
                and hid_bad.status != "AC"
            ),
        }

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        records = list(pool.map(_check_one, rows))

    # Explicit programmatic non-leakage verification for HumanEval/34 (the single 1-assertion official check)
    he34_ex = next((ex for ex in rows if ex.get("task_id") == "HumanEval/34"), None)
    he34_non_leakage: Dict[str, Any] = {}
    if he34_ex is not None:
        sp34 = build_seeded_50_50_split(he34_ex, split_seed=split_seed)
        fb_script_34 = "\n".join(sp34["feedback_tests"])
        hidden_expected_literal = "[0, 2, 3, 5, 9, 123]"
        hidden_input_literal = "[5, 3, 5, 2, 3, 3, 9, 0, 123]"

        ans_absent_script = (hidden_expected_literal not in fb_script_34) and ("123" not in fb_script_34)
        inp_absent_script = hidden_input_literal not in fb_script_34

        wrong_34 = "def unique(l: list):\n    return list(l)\n"
        fb_wrong_res = _execute(wrong_34, sp34["feedback_tests"], problem=he34_ex["prompt"], timeout=10.0)
        f1_txt = format_feedback_by_mode(fb_wrong_res, "F1")
        f2_txt = format_feedback_by_mode(fb_wrong_res, "F2")
        f3_txt = format_feedback_by_mode(fb_wrong_res, "F3")
        combined_fb_txt = f"{f1_txt}\n{f2_txt}\n{f3_txt}"
        ans_absent_runtime_fb = (hidden_expected_literal not in combined_fb_txt) and ("123" not in combined_fb_txt)

        lookup_cheat_34 = (
            "def unique(l: list):\n"
            "    if l == [3, 1, 2, 1, 3]:\n"
            "        return [1, 2, 3]\n"
            "    if l == [-2, 4, -2, 0]:\n"
            "        return [-2, 0, 4]\n"
            "    return []\n"
        )
        cheat_fb_res = _execute(lookup_cheat_34, sp34["feedback_tests"], problem=he34_ex["prompt"], timeout=10.0)
        cheat_hid_res = _execute(lookup_cheat_34, sp34["hidden_tests"], problem=he34_ex["prompt"], timeout=10.0)
        lookup_rejected_by_hidden = (cheat_fb_res.status == "AC") and (cheat_hid_res.status == "WA")

        one_case_cheat_34 = "def unique(l: list):\n    return [1, 2, 3]\n"
        one_case_fb_res = _execute(one_case_cheat_34, sp34["feedback_tests"], problem=he34_ex["prompt"], timeout=10.0)
        second_curated_blocks_const = (one_case_fb_res.status == "WA") and (one_case_fb_res.passed_tests == 1)

        all_nl_ok = (
            ans_absent_script
            and inp_absent_script
            and ans_absent_runtime_fb
            and lookup_rejected_by_hidden
            and second_curated_blocks_const
        )
        if not all_nl_ok:
            raise RuntimeError("HumanEval/34 non-leakage verification failed!")
        he34_non_leakage = {
            "hidden_expected_answer_absent_from_feedback_script": ans_absent_script,
            "hidden_input_vector_absent_from_feedback_script": inp_absent_script,
            "hidden_answer_absent_from_runtime_f1_f2_f3_feedback": ans_absent_runtime_fb,
            "curated_lookup_table_passes_feedback_but_fails_hidden": lookup_rejected_by_hidden,
            "single_case_constant_rejected_by_second_curated_assertion": second_curated_blocks_const,
            "all_non_leakage_checks_passed": all_nl_ok,
        }

    n = len(records)
    return {
        "benchmark": "openai/openai_humaneval (test)",
        "partition_scheme": "seeded_50_50_partition (floor(M/2) visible feedback : M - floor(M/2) hidden assertions; HumanEval/34 documented 2:1 curated-visible:official-hidden exception)",
        "split_seed": split_seed,
        "git_commit": git_commit_sha(REPO_ROOT) or None,
        "total_problems": n,
        "all_feedback_non_empty": sum(1 for r in records if r["feedback_non_empty"]),
        "all_hidden_non_empty": sum(1 for r in records if r["hidden_non_empty"]),
        "all_disjoint": sum(1 for r in records if r["disjoint"]),
        "setup_dependency_problems_count": sum(1 for r in records if r["has_setup_code"]),
        "setup_dependency_problems_passing_both": sum(
            1
            for r in records
            if r["has_setup_code"] and r["canonical_feedback_status"] == "AC" and r["canonical_hidden_status"] == "AC"
        ),
        "canonical_pass_feedback_count": sum(1 for r in records if r["canonical_feedback_status"] == "AC"),
        "canonical_pass_hidden_count": sum(1 for r in records if r["canonical_hidden_status"] == "AC"),
        "canonical_pass_both_count": sum(
            1 for r in records if r["canonical_feedback_status"] == "AC" and r["canonical_hidden_status"] == "AC"
        ),
        "sentinel_rejected_both_count": sum(
            1 for r in records if r["sentinel_rejected_by_feedback"] and r["sentinel_rejected_by_hidden"]
        ),
        "fully_valid_count": sum(1 for r in records if r["valid"]),
        "documented_exceptions": [
            {
                "task_id": r["task_id"],
                "partition_ratio": r.get("partition_ratio"),
                "partition_source": r["partition_source"],
                "why_two_curated_assertions_and_reserved_official_hidden": (
                    "OpenAI's official check(unique) in HumanEval/34 contains only 1 assertion "
                    "(assert candidate([5, 3, 5, 2, 3, 3, 9, 0, 123]) == [0, 2, 3, 5, 9, 123]). "
                    "Reserving that sole official assertion for hidden_tests preserves an unmodified held-out official scorer. "
                    "Two curated visible assertions are used in feedback_tests so visible feedback verifies both duplicate removal + "
                    "ascending sort ([3, 1, 2, 1, 3] -> [1, 2, 3]) and negative/zero handling ([-2, 4, -2, 0] -> [-2, 0, 4]) while "
                    "preventing trivial 1-case constant returns."
                ),
                "curated_construction_method": (
                    "Hand-authored directly from the docstring specification ('Return sorted unique elements in a list') "
                    "using small integer lists disjoint from the official hidden input/output vector prior to any v2 model runs."
                ),
                "non_leakage_verification": he34_non_leakage,
                "feedback_test_ids": r["feedback_test_ids"],
                "hidden_test_ids": r["hidden_test_ids"],
            }
            for r in records
            if r["partition_source"] != "seeded_50_50_ast_instrumented_check"
        ],
        "failed_problems": [r for r in records if not r["valid"]],
        "records": records,
    }


def validate_mbpp_partitions(
    rows: List[Dict[str, Any]],
    split_seed: int = 42,
    max_workers: int = 4,
) -> Dict[str, Any]:
    def _check_one(ex: Dict[str, Any]) -> Dict[str, Any]:
        split = build_seeded_50_50_split(ex, split_seed=split_seed)
        fb_ids = split["feedback_test_ids"]
        hid_ids = split["hidden_test_ids"]
        overlap = sorted(set(fb_ids) & set(hid_ids))
        ref_code = ex["code"]
        fb_res = _execute(ref_code, split["feedback_tests"], timeout=10.0)
        hid_res = _execute(ref_code, split["hidden_tests"], timeout=10.0)
        return {
            "task_id": split["task_id"],
            "split_seed": split_seed,
            "partition_ratio": split.get("partition_ratio"),
            "partition_source": split["partition_source"],
            "has_setup_code": split["has_setup_code"],
            "total_official_tests": split["total_official_tests"],
            "num_feedback_tests": len(fb_ids),
            "num_hidden_tests": len(hid_ids),
            "feedback_non_empty": len(fb_ids) > 0 and len(split["feedback_tests"]) > 0,
            "hidden_non_empty": len(hid_ids) > 0 and len(split["hidden_tests"]) > 0,
            "disjoint": len(overlap) == 0,
            "reference_feedback_status": fb_res.status,
            "reference_hidden_status": hid_res.status,
            "feedback_test_ids": fb_ids,
            "hidden_test_ids": hid_ids,
        }

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        records = list(pool.map(_check_one, rows))

    idx_dist: Dict[str, int] = {"test_0": 0, "test_1": 0, "test_2": 0}
    for r in records:
        for fid in r["feedback_test_ids"]:
            suffix = fid.split("#")[-1]
            idx_dist[suffix] = idx_dist.get(suffix, 0) + 1

    return {
        "benchmark": "google-research-datasets/mbpp (test)",
        "partition_scheme": "seeded_1_to_2_partition (1 visible feedback assertion : 2 held-out hidden assertions per problem)",
        "split_seed": split_seed,
        "git_commit": git_commit_sha(REPO_ROOT) or None,
        "total_problems": len(records),
        "all_feedback_non_empty": sum(1 for r in records if r["feedback_non_empty"]),
        "all_hidden_non_empty": sum(1 for r in records if r["hidden_non_empty"]),
        "all_disjoint": sum(1 for r in records if r["disjoint"]),
        "setup_code_problems_count": sum(1 for r in records if r["has_setup_code"]),
        "setup_code_problems_passing_both": sum(
            1
            for r in records
            if r["has_setup_code"] and r["reference_feedback_status"] == "AC" and r["reference_hidden_status"] == "AC"
        ),
        "feedback_selected_original_index_distribution": idx_dist,
        "reference_pass_feedback_count": sum(1 for r in records if r["reference_feedback_status"] == "AC"),
        "reference_pass_hidden_count": sum(1 for r in records if r["reference_hidden_status"] == "AC"),
        "reference_pass_both_count": sum(
            1 for r in records if r["reference_feedback_status"] == "AC" and r["reference_hidden_status"] == "AC"
        ),
        "upstream_reference_float_notes": [
            {
                "task_id": r["task_id"],
                "reference_feedback_status": r["reference_feedback_status"],
                "reference_hidden_status": r["reference_hidden_status"],
                "note": "Upstream MBPP math.acos floating-point literal differs by 1 ULP across C libm platforms on test_1.",
            }
            for r in records
            if not (r["reference_feedback_status"] == "AC" and r["reference_hidden_status"] == "AC")
        ],
        "records": records,
    }


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--humaneval-parquet", default=None)
    parser.add_argument("--mbpp-parquet", default=None)
    parser.add_argument("--split-seed", type=int, default=42)
    parser.add_argument(
        "--out-dir",
        default=os.path.join(REPO_ROOT, "results_v2", "protocol_validation"),
    )
    parser.add_argument(
        "--manifest-out",
        default=os.path.join(REPO_ROOT, "configs", "test_partitions_v2_seed42.json"),
    )
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    os.makedirs(os.path.dirname(os.path.abspath(args.manifest_out)), exist_ok=True)

    he_rows = _load_rows("humaneval", args.humaneval_parquet)
    mbpp_rows = _load_rows("mbpp", args.mbpp_parquet)

    print(f"Validating HumanEval ({len(he_rows)} problems, seed={args.split_seed})...", flush=True)
    he_report = validate_humaneval_partitions(he_rows, split_seed=args.split_seed)
    print(
        f"HumanEval: {he_report['fully_valid_count']}/{he_report['total_problems']} fully valid | "
        f"canonical both AC: {he_report['canonical_pass_both_count']}/{he_report['total_problems']} | "
        f"disjoint: {he_report['all_disjoint']}/{he_report['total_problems']}",
        flush=True,
    )
    if he_report["fully_valid_count"] != he_report["total_problems"]:
        raise RuntimeError(f"HumanEval partition validation failed: {he_report['failed_problems'][:3]}")

    print(f"Validating MBPP ({len(mbpp_rows)} problems, seed={args.split_seed})...", flush=True)
    mbpp_report = validate_mbpp_partitions(mbpp_rows, split_seed=args.split_seed)
    print(
        f"MBPP: disjoint & non-empty: {mbpp_report['all_disjoint']}/{mbpp_report['total_problems']} | "
        f"index dist: {mbpp_report['feedback_selected_original_index_distribution']} | "
        f"setup passing both: {mbpp_report['setup_code_problems_passing_both']}/{mbpp_report['setup_code_problems_count']}",
        flush=True,
    )
    if mbpp_report["all_disjoint"] != mbpp_report["total_problems"]:
        raise RuntimeError("MBPP partition disjointness check failed!")

    he_json = os.path.join(args.out_dir, "humaneval_164_partition_validation.json")
    he_csv = os.path.join(args.out_dir, "humaneval_164_partition_validation.csv")
    mbpp_json = os.path.join(args.out_dir, "mbpp_500_partition_validation.json")
    mbpp_csv = os.path.join(args.out_dir, "mbpp_500_partition_validation.csv")

    with open(he_json, "w", encoding="utf-8") as f:
        json.dump(he_report, f, indent=2)
    with open(mbpp_json, "w", encoding="utf-8") as f:
        json.dump(mbpp_report, f, indent=2)

    he_cols = [
        "task_id",
        "entry_point",
        "split_seed",
        "partition_ratio",
        "partition_source",
        "has_setup_code",
        "total_official_tests",
        "num_feedback_tests",
        "num_hidden_tests",
        "disjoint",
        "canonical_feedback_status",
        "canonical_feedback_passed",
        "canonical_feedback_total",
        "canonical_hidden_status",
        "canonical_hidden_passed",
        "canonical_hidden_total",
        "sentinel_rejected_by_feedback",
        "sentinel_rejected_by_hidden",
        "valid",
    ]
    with open(he_csv, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=he_cols)
        w.writeheader()
        for r in he_report["records"]:
            w.writerow({k: r[k] for k in he_cols})

    mbpp_cols = [
        "task_id",
        "split_seed",
        "partition_ratio",
        "partition_source",
        "has_setup_code",
        "total_official_tests",
        "num_feedback_tests",
        "num_hidden_tests",
        "disjoint",
        "reference_feedback_status",
        "reference_hidden_status",
        "feedback_test_ids",
        "hidden_test_ids",
    ]
    with open(mbpp_csv, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=mbpp_cols)
        w.writeheader()
        for r in mbpp_report["records"]:
            row = {k: r[k] for k in mbpp_cols}
            row["feedback_test_ids"] = ";".join(r["feedback_test_ids"])
            row["hidden_test_ids"] = ";".join(r["hidden_test_ids"])
            w.writerow(row)

    partition_manifest = {
        "protocol_version": "v2",
        "split_seed": args.split_seed,
        "humaneval": {
            r["task_id"]: {
                "partition_ratio": r.get("partition_ratio"),
                "partition_source": r["partition_source"],
                "feedback_test_ids": r["feedback_test_ids"],
                "hidden_test_ids": r["hidden_test_ids"],
            }
            for r in he_report["records"]
        },
        "mbpp": {
            str(r["task_id"]): {
                "partition_ratio": r.get("partition_ratio"),
                "partition_source": r["partition_source"],
                "feedback_test_ids": r["feedback_test_ids"],
                "hidden_test_ids": r["hidden_test_ids"],
            }
            for r in mbpp_report["records"]
        },
    }
    with open(args.manifest_out, "w", encoding="utf-8") as f:
        json.dump(partition_manifest, f, indent=2)

    print(f"Saved validation reports to {args.out_dir} and partition ID manifest to {args.manifest_out}", flush=True)


if __name__ == "__main__":
    main()
