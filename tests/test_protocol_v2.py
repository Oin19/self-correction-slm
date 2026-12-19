"""Unit and protocol-verification tests for Experimental Protocol v2."""

import json
import os
import tempfile
import unittest
from unittest.mock import patch

import torch

from src.debugging.debug_loop import _execute, batch_agentic_debug_loop, format_feedback_by_mode
from src.evaluation.metrics import evaluate_v2
from src.execution.executor import PythonSandbox, run_code
from src.training.dpo import (
    classify_repair_category,
    compute_dpo_truncation_stats,
    is_severed_snippet,
    validate_and_deduplicate_dpo_pairs,
)
from src.utils.repro import (
    collect_checkpoint_lineage,
    resolve_checkpoint_path,
    resolve_strict_dpo_v2_checkpoint,
    write_runtime_manifest,
)
from src.utils.test_cases import build_seeded_50_50_split


class _MockBatchEncoding(dict):
    def to(self, _device):
        return self


class _DummyTokenizer:
    pad_token_id = 0
    eos_token_id = 2
    pad_token = "<pad>"
    eos_token = "<eos>"
    padding_side = "right"

    def get_vocab(self):
        return {"`": 99}

    def __call__(self, texts, return_tensors=None, padding=True, truncation=True, max_length=1536, add_special_tokens=True):
        if isinstance(texts, str):
            toks = [10 + (len(w) % 50) for w in texts.split()]
            return {"input_ids": toks or [10]}
        rows = [[11, 12, 13, 14] for _ in texts]
        if return_tensors == "pt":
            return _MockBatchEncoding(
                input_ids=torch.tensor(rows, dtype=torch.long),
                attention_mask=torch.ones((len(texts), 4), dtype=torch.long),
            )
        return {"input_ids": rows}

    def decode(self, token_ids, skip_special_tokens=True):
        ids = [int(x) for x in token_ids]
        # Map sentinel token 31 -> good code, 32 -> overfit feedback-only code, 33 -> wrong code
        if 31 in ids:
            return "def f(x):\n    return x * 2\n```"
        if 32 in ids:
            return "def f(x):\n    return 2 if x == 1 else -999\n```"
        return "def f(x):\n    return -1\n```"


class _DummyModel:
    def __init__(self, turn_tokens):
        self._param = torch.nn.Parameter(torch.zeros(1))
        self.turn_tokens = list(turn_tokens)
        self.calls = 0
        self.config = type("Cfg", (), {"eos_token_id": 2})()

    def parameters(self):
        return iter([self._param])

    def generate(self, input_ids, **kwargs):
        tok_val = self.turn_tokens[min(self.calls, len(self.turn_tokens) - 1)]
        self.calls += 1
        bsz = input_ids.shape[0]
        # Emit 5 generated tokens ending with EOS=2, followed by PAD=0 -> exact measured token count must be 5
        gen = torch.tensor([[tok_val, 20, 21, 99, 2, 0, 0]] * bsz, dtype=torch.long)
        return torch.cat([input_ids, gen], dim=1)


class TestProtocolV2(unittest.TestCase):
    def test_run_code_classifies_assertion_error_as_wa(self):
        wa_res = run_code("assert 1 + 1 == 3")
        self.assertEqual(wa_res["status"], "WA")
        self.assertIn("AssertionError", wa_res["traceback"])

        re_res = run_code("x = 1 / 0")
        self.assertEqual(re_res["status"], "RE")

        ce_res = run_code("def broken(:\n    pass")
        self.assertEqual(ce_res["status"], "CE")

    def test_multiline_assertion_in_python_sandbox(self):
        sb = PythonSandbox()
        res = sb.run_tests(
            "def add_node(node):\n    return node.val + 1\n",
            [{"assertion": "class Node:\n    def __init__(self, v):\n        self.val = v\nn = Node(4)\nassert add_node(n) == 5"}],
        )
        self.assertEqual(res.status, "AC")
        self.assertEqual(res.passed_tests, 1)

    def test_mbpp_seeded_50_50_split_preserves_setup_and_is_disjoint(self):
        ex = {
            "task_id": 367,
            "text": "Check balanced tree",
            "code": "def is_ok(root):\n    return root.val == 10\n",
            "test_setup_code": "class Node:\n    def __init__(self, val):\n        self.val = val\nroot = Node(10)",
            "test_list": [
                "assert is_ok(root) == True",
                "assert is_ok(Node(10)) == True",
                "assert is_ok(Node(5)) == False",
            ],
        }
        sp1 = build_seeded_50_50_split(ex, split_seed=42)
        sp2 = build_seeded_50_50_split(ex, split_seed=42)
        self.assertEqual(sp1["partition_ratio"], "1:2")
        self.assertEqual(sp1["partition_source"], "seeded_1_to_2_mbpp_test_list_with_setup")
        self.assertEqual(sp1["feedback_test_ids"], sp2["feedback_test_ids"])
        self.assertEqual(sp1["hidden_test_ids"], sp2["hidden_test_ids"])
        self.assertEqual(len(sp1["feedback_tests"]), 1)
        self.assertEqual(len(sp1["hidden_tests"]), 2)
        self.assertTrue(set(sp1["feedback_test_ids"]).isdisjoint(sp1["hidden_test_ids"]))

        fb_res = _execute(ex["code"], sp1["feedback_tests"])
        hid_res = _execute(ex["code"], sp1["hidden_tests"])
        self.assertEqual(fb_res.status, "AC")
        self.assertEqual(hid_res.status, "AC")

    def test_humaneval_seeded_50_50_split_preserves_setup_and_gates_candidate_calls(self):
        ex = {
            "task_id": "HumanEval/999",
            "entry_point": "double_val",
            "prompt": "HELPER_OFFSET = 0\ndef double_val(x):\n",
            "test": (
                "def check(candidate):\n"
                "    local_scale = 2\n"
                "    for i in range(4):\n"
                "        out = candidate(i)\n"
                "        assert out == i * local_scale + HELPER_OFFSET\n"
            ),
        }
        sp = build_seeded_50_50_split(ex, split_seed=42)
        self.assertEqual(len(sp["feedback_test_ids"]), 2)
        self.assertEqual(len(sp["hidden_test_ids"]), 2)
        self.assertTrue(set(sp["feedback_test_ids"]).isdisjoint(sp["hidden_test_ids"]))

        good_code = "HELPER_OFFSET = 0\ndef double_val(x):\n    return x * 2\n"
        fb_ok = _execute(good_code, sp["feedback_tests"], problem=ex["prompt"])
        hid_ok = _execute(good_code, sp["hidden_tests"], problem=ex["prompt"])
        self.assertEqual((fb_ok.status, fb_ok.passed_tests, fb_ok.total_tests), ("AC", 2, 2))
        self.assertEqual((hid_ok.status, hid_ok.passed_tests, hid_ok.total_tests), ("AC", 2, 2))

        # Verify candidate is NEVER invoked on hidden inputs during feedback execution
        hid_indices = {int(tid.split("_")[-1]) for tid in sp["hidden_test_ids"]}
        boobytrap_code = (
            "HELPER_OFFSET = 0\n"
            "def double_val(x):\n"
            f"    if x in {hid_indices!r}:\n"
            "        raise RuntimeError('HIDDEN_INPUT_LEAKED_INTO_FEEDBACK')\n"
            "    return x * 2\n"
        )
        fb_isolated = _execute(boobytrap_code, sp["feedback_tests"], problem=ex["prompt"])
        hid_caught = _execute(boobytrap_code, sp["hidden_tests"], problem=ex["prompt"])
        self.assertEqual(fb_isolated.status, "AC")
        self.assertEqual(hid_caught.status, "RE")

    def test_humaneval_34_single_assert_curated_supplement_and_non_leakage(self):
        ex = {
            "task_id": "HumanEval/34",
            "entry_point": "unique",
            "prompt": "def unique(l: list):\n",
            "test": "def check(candidate):\n    assert candidate([5, 3, 5, 2, 3, 3, 9, 0, 123]) == [0, 2, 3, 5, 9, 123]\n",
        }
        sp = build_seeded_50_50_split(ex, split_seed=42)
        self.assertEqual(sp["partition_ratio"], "2:1 (curated_visible:official_hidden)")
        self.assertEqual(sp["partition_source"], "curated_visible_supplement_single_official_assert")
        self.assertTrue(len(sp["feedback_test_ids"]) == 2 and len(sp["hidden_test_ids"]) == 1)
        self.assertTrue(set(sp["feedback_test_ids"]).isdisjoint(sp["hidden_test_ids"]))

        # Verify hidden expected output and hidden input vector never appear in feedback script or runtime feedback
        fb_script_text = "\n".join(sp["feedback_tests"])
        self.assertNotIn("[0, 2, 3, 5, 9, 123]", fb_script_text)
        self.assertNotIn("[5, 3, 5, 2, 3, 3, 9, 0, 123]", fb_script_text)
        self.assertNotIn("123", fb_script_text)

        wrong_res = _execute("def unique(l: list):\n    return list(l)\n", sp["feedback_tests"])
        for mode in ("F1", "F2", "F3"):
            fb_msg = format_feedback_by_mode(wrong_res, mode)
            self.assertNotIn("[0, 2, 3, 5, 9, 123]", fb_msg)
            self.assertNotIn("123", fb_msg)

        # Verify lookup-table cheat passing both curated assertions still fails hidden official scorer
        lookup_cheat = (
            "def unique(l: list):\n"
            "    if l == [3, 1, 2, 1, 3]:\n"
            "        return [1, 2, 3]\n"
            "    if l == [-2, 4, -2, 0]:\n"
            "        return [-2, 0, 4]\n"
            "    return []\n"
        )
        self.assertEqual(_execute(lookup_cheat, sp["feedback_tests"]).status, "AC")
        self.assertEqual(_execute(lookup_cheat, sp["hidden_tests"]).status, "WA")

        # Verify single-case constant fails second curated feedback assertion (1/2 passed)
        one_const = _execute("def unique(l: list):\n    return [1, 2, 3]\n", sp["feedback_tests"])
        self.assertEqual(one_const.status, "WA")
        self.assertEqual((one_const.passed_tests, one_const.total_tests), (1, 2))

        canon = "def unique(l: list):\n    return sorted(list(set(l)))\n"
        self.assertEqual(_execute(canon, sp["feedback_tests"]).status, "AC")
        self.assertEqual(_execute(canon, sp["hidden_tests"]).status, "AC")

    def test_strict_dpo_v2_checkpoint_refuses_v1_fallback(self):
        with tempfile.TemporaryDirectory() as tmp:
            # Create ONLY v1 checkpoints/dpo/final
            v1_dir = os.path.join(tmp, "checkpoints", "dpo", "final")
            os.makedirs(v1_dir, exist_ok=True)
            with open(os.path.join(v1_dir, "adapter_config.json"), "w", encoding="utf-8") as f:
                json.dump({"r": 16, "lora_alpha": 32}, f)

            # Must fail loudly with FileNotFoundError rather than falling back to v1 'dpo'
            with self.assertRaises(FileNotFoundError):
                resolve_strict_dpo_v2_checkpoint(search_roots=[tmp, os.path.join(tmp, "checkpoints")])

            # Also ensure ppo_dense query does not match ppo_binary via substring prefix
            ppo_bin_dir = os.path.join(tmp, "checkpoints", "ppo_binary", "final")
            os.makedirs(ppo_bin_dir, exist_ok=True)
            with open(os.path.join(ppo_bin_dir, "adapter_config.json"), "w", encoding="utf-8") as f:
                json.dump({"r": 16}, f)
            self.assertIsNone(resolve_checkpoint_path("ppo", search_roots=[os.path.join(tmp, "checkpoints")]))

            # Create genuine checkpoints/dpo_v2/final -> must resolve strictly to dpo_v2
            v2_dir = os.path.join(tmp, "checkpoints", "dpo_v2", "final")
            os.makedirs(v2_dir, exist_ok=True)
            with open(os.path.join(v2_dir, "adapter_config.json"), "w", encoding="utf-8") as f:
                json.dump({"r": 16, "lora_alpha": 32}, f)
            with open(os.path.join(v2_dir, "run_manifest.json"), "w", encoding="utf-8") as f:
                json.dump({"protocol_version": "v2", "stage": "dpo"}, f)

            resolved = resolve_strict_dpo_v2_checkpoint(search_roots=[tmp, os.path.join(tmp, "checkpoints")])
            self.assertEqual(os.path.normpath(resolved), os.path.normpath(v2_dir))

    def test_f0_fixed_budget_vs_visible_feedback_stopping_policies(self):
        tok = _DummyTokenizer()
        fb_tests = [[{"assertion": "assert f(1) == 2"}]]
        hid_tests = [[{"assertion": "assert f(2) == 4"}]]

        # 1. F0 must run all K=3 turns unconditionally even when Turn 1 already passes BOTH feedback and hidden tests
        m_f0 = _DummyModel([31, 31, 31])
        hist_f0 = batch_agentic_debug_loop(
            model=m_f0,
            tokenizer=tok,
            problems=["Write f(x) = 2*x"],
            feedback_tests_list=fb_tests,
            hidden_tests_list=hid_tests,
            K=3,
            feedback_mode="F0",
            f0_fixed_budget=True,
            max_gen_time=None,
        )[0]
        self.assertEqual(len(hist_f0), 3)
        self.assertEqual(m_f0.calls, 3)
        self.assertTrue(all(h["stopping_policy"] == "fixed_k_no_feedback_stopping" for h in hist_f0))
        self.assertTrue(all(h["tokens"] == 5 and h["token_count_source"] == "measured_tokenizer" for h in hist_f0))

        # 2. F2 visible-feedback stopping: when Turn 1 overfits feedback (fb=AC, hid=WA), it MUST stop at Turn 1 (zero hidden-test peek!)
        #    and score full result as WA (not solved!)
        m_overfit = _DummyModel([32, 31, 31])
        hist_f2_overfit = batch_agentic_debug_loop(
            model=m_overfit,
            tokenizer=tok,
            problems=["Write f(x) = 2*x"],
            feedback_tests_list=fb_tests,
            hidden_tests_list=hid_tests,
            K=3,
            feedback_mode="F2",
            max_gen_time=None,
        )[0]
        self.assertEqual(len(hist_f2_overfit), 1)
        self.assertEqual(m_overfit.calls, 1)
        self.assertEqual(hist_f2_overfit[0]["stopping_policy"], "visible_feedback_ac")
        self.assertEqual(hist_f2_overfit[0]["feedback_result"]["status"], "AC")
        self.assertEqual(hist_f2_overfit[0]["hidden_result"]["status"], "WA")
        self.assertEqual(hist_f2_overfit[0]["result"]["status"], "WA")

        # 3. evaluate_v2 end-to-end check with runtime manifest output
        ds = [
            {
                "task_id": 101,
                "text": "Double x",
                "code": "def f(x):\n    return x * 2\n",
                "test_list": ["assert f(1) == 2", "assert f(2) == 4", "assert f(3) == 6"],
            }
        ]
        with tempfile.TemporaryDirectory() as tmp:
            out_jsonl = os.path.join(tmp, "f2_eval.jsonl")
            out_manifest = os.path.join(tmp, "f2_manifest.json")
            m_repair = _DummyModel([33, 31, 31])  # Turn 1 WA -> Turn 2 AC
            res = evaluate_v2(
                m_repair,
                tok,
                ds,
                K=3,
                label="UnitTest F2",
                output_jsonl=out_jsonl,
                manifest_path=out_manifest,
                feedback_mode="F2",
                split_seed=42,
            )
            self.assertEqual(res["pass_at_1"], 0.0)
            self.assertEqual(res["fix_at_3"], 1.0)
            self.assertEqual(res["non_oracle_selected_at_3"], 1.0)
            self.assertEqual(res["avg_generated_tokens_per_problem"], 10.0)
            self.assertTrue(os.path.isfile(out_manifest))
            with open(out_manifest, encoding="utf-8") as mf:
                manifest = json.load(mf)
            self.assertEqual(manifest["manifest_source"], "generated_at_runtime")
            self.assertEqual(manifest["stopping_policy"], "visible_feedback_ac")
            self.assertEqual(manifest["token_count_source"], "measured_tokenizer")

    def test_dpo_v2_deduplication_severed_filtering_and_validation(self):
        self.assertTrue(is_severed_snippet("print(solve([1, 2, 3]))"))
        self.assertFalse(is_severed_snippet("def add(a, b):\n    return a + b"))

        self.assertEqual(
            classify_repair_category("import math\ndef f(x): return math.sqrt(x)", "def f(x): return math.sqrt(x)", "RE"),
            "import_or_dependency_repair",
        )
        self.assertEqual(
            classify_repair_category("def f(x):\n    return x + 1", "def f(x)\n    return x + 1", "CE"),
            "syntax_or_indentation_repair",
        )
        self.assertEqual(
            classify_repair_category("def f(x):\n    return x * 2", "def f(x):\n    return x + 2", "WA"),
            "algorithmic_logic_repair",
        )

        tests = [{"assertion": "assert add(2, 3) == 5"}, {"assertion": "assert add(-1, 1) == 0"}]
        raw_entries = [
            # 1. Valid algorithmic repair
            {
                "idx": 0,
                "test_cases": tests,
                "pair": {
                    "prompt": "Write add(a, b)",
                    "chosen": "def add(a, b):\n    return a + b\n",
                    "rejected": "def add(a, b):\n    return a - b\n",
                },
            },
            # 2. Exact duplicate -> must be dropped
            {
                "idx": 1,
                "test_cases": tests,
                "pair": {
                    "prompt": "Write add(a, b)",
                    "chosen": "def add(a, b):\n    return a + b\n",
                    "rejected": "def add(a, b):\n    return a - b\n",
                },
            },
            # 3. Severed print()-only snippet -> must be dropped
            {
                "idx": 2,
                "test_cases": tests,
                "pair": {
                    "prompt": "Write mul(a, b)",
                    "chosen": "def add(a, b):\n    return a + b\n",
                    "rejected": "print(add(2, 3))",
                },
            },
            # 4. Rejected accidentally passes tests -> must be dropped
            {
                "idx": 3,
                "test_cases": tests,
                "pair": {
                    "prompt": "Write add v2",
                    "chosen": "def add(a, b):\n    return b + a\n",
                    "rejected": "def add(a, b):\n    return a + b\n",
                },
            },
        ]
        tok = _DummyTokenizer()
        with tempfile.TemporaryDirectory() as tmp:
            rep_path = os.path.join(tmp, "dpo_val.json")
            ver_path = os.path.join(tmp, "dpo_verified.jsonl")
            valid_pairs, report = validate_and_deduplicate_dpo_pairs(
                raw_entries,
                tokenizer=tok,
                max_prompt_length=768,
                max_length=1280,
                report_out_path=rep_path,
                verified_jsonl_out_path=ver_path,
            )
            self.assertEqual(len(valid_pairs), 1)
            self.assertEqual(report["final_valid_pair_count"], 1)
            self.assertEqual(report["filtering_breakdown"]["duplicates_dropped"], 1)
            self.assertEqual(report["filtering_breakdown"]["severed_or_empty_snippet_dropped"], 1)
            self.assertEqual(report["filtering_breakdown"]["rejected_passed_reexecution_dropped"], 1)
            self.assertEqual(report["repair_categories"], {"algorithmic_logic_repair": 1})
            self.assertEqual(report["prompt_and_sequence_truncation"]["token_count_source"], "measured_tokenizer")
            self.assertTrue(os.path.isfile(rep_path) and os.path.isfile(ver_path))


if __name__ == "__main__":
    unittest.main()
