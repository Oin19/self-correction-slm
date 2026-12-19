# Experimental Protocol v2 — Feedback-Hidden Test Separation, Stopping Rules & DPO Validation

This document specifies **Experimental Protocol v2** for `deepseek-ai/deepseek-coder-1.3b-instruct`, incorporating all pre-run verification requirements while strictly preserving all `v1` outputs (`results/`, `notebooks/06_dpo_training.ipynb`, `notebooks/07_evaluation_and_ablations.ipynb`). All `v2` code outputs write exclusively to `results_v2/` and `checkpoints/dpo_v2/final/` with manifests generated at runtime.

---

## 1. `F0` Fixed-Budget Rule vs. Visible-Feedback Stopping Rule

Protocol v2 explicitly separates blind repeated sampling (`F0`) from execution-guided repair (`F1`, `F2`, `F3`, `FAKE`) in `batch_agentic_debug_loop` (`src/debugging/debug_loop.py`) and `evaluate_v2` (`src/evaluation/metrics.py`):

| Condition | Prompt Context (Turns $2\dots K$) | Stopping Policy (`stopping_policy`) | Early-Stopping Trigger | Hidden-Test Access During Loop |
| :--- | :--- | :--- | :--- | :--- |
| **`F0` (Repeated Sampling)** | Problem statement only (zero feedback, no previous code) | `fixed_k_no_feedback_stopping` | **None** — always generates all $K$ attempts unconditionally | **Zero** (evaluated strictly post-hoc) |
| **`F1` (Verdict Only)** | Problem + previous code + `Execution Status: <STATUS>` from `feedback_tests` | `visible_feedback_ac` | Stops iff `feedback_result.status == "AC"` | **Zero** |
| **`F2` (Sanitized Traceback)** | Problem + previous code + sanitized traceback ($\le 512$ chars) from `feedback_tests` | `visible_feedback_ac` | Stops iff `feedback_result.status == "AC"` | **Zero** |
| **`F3` (Structured Summary)** | Problem + previous code + status, `Passed p / m feedback checks`, and traceback from `feedback_tests` | `visible_feedback_ac` | Stops iff `feedback_result.status == "AC"` | **Zero** |
| **`FAKE` (Corrupted Control)** | Problem + previous code + mismatched synthetic error string | `visible_feedback_ac` | Stops iff `feedback_result.status == "AC"` | **Zero** |

- **No Hidden-Test Stopping Leak**: `visible_feedback_ac` never inspects `hidden_tests` to decide whether to stop or continue. If a candidate passes `feedback_tests` (`AC`) on turn $t$ but fails `hidden_tests` (`WA`), the agent stops at turn $t$ (because all visible checks passed) and is scored as **unsolved (`WA`)** on the full benchmark (`visible_feedback_overfit_count` tracks these cases explicitly).
- **Dual Candidate-Selection Reporting for `F0`**:
  1. `fix_at_k` (**Best-of-$K$ / Pass@$K$**): Standard repeated-sampling upper bound (`True` iff any of the $K$ blind samples passes `feedback_tests` $\cup$ `hidden_tests`).
  2. `non_oracle_selected_at_k` (**Oracle-Free Visible-Test Filtering**): Selects the first attempt in $1\dots k$ that passes `feedback_tests` (or attempt $k$ if none pass `feedback_tests`) and checks whether that selected candidate also passes `hidden_tests`. For `F1`–`F3`, `fix_at_k` and `non_oracle_selected_at_k` are mathematically identical because `visible_feedback_ac` halts on the first `feedback_tests == AC` turn.
- **Standalone `F2` ($K=3$) Ablation Run**: In `notebooks/07_evaluation_and_ablations_v2.ipynb`, `F2` ($K=3$) runs as its own standalone $K=3$ evaluation (`results_v2/ablation_f2_traceback_k3.jsonl`) alongside `F0`, `F1`, `F3`, and `FAKE`.

---

## 2. Deterministic Seeded Feedback-Hidden Test Partitioning (`split_seed = 42`)

Implemented in `build_seeded_50_50_split` / `build_seeded_feedback_hidden_split` (`src/utils/test_cases.py`) and recorded in `configs/test_partitions_v2_seed42.json` as well as in every JSONL evaluation row (`split_seed`, `partition_ratio`, `partition_source`, `feedback_test_ids`, `hidden_test_ids`):

### 2.1 MBPP — Deterministic Seeded `1:2` Partition (500 Test Problems)
- Every MBPP `test` problem has **3 official assertions** in `test_list` (plus `test_setup_code` where present, e.g., binary-tree node definitions in `task_id=367`, prepended automatically to every assertion).
- Because $3$ odd assertions cannot divide into equal halves, Protocol v2 uses a **deterministic seeded `1:2` partition (`partition_ratio = "1:2"`)**: indices `[0, 1, 2]` are permuted per problem using `random.Random(f"mbpp:{split_seed}:{task_id}")`, assigning **1 visible assertion (`33.3%`)** to `feedback_tests` (`partition_source = "seeded_1_to_2_mbpp_test_list"`) and the remaining **2 disjoint assertions (`66.7%`)** to `hidden_tests`, with explicit IDs `mbpp_{task_id}#test_{i}`.
- Across the 500 MBPP test problems at `split_seed = 42`, original assertion positions are uniformly represented in the visible feedback set (`test_0: 177`, `test_1: 172`, `test_2: 151`), eliminating first-assertion ordering bias across **500/500 non-empty, strictly disjoint `1:2` splits**.

### 2.2 HumanEval — Deterministic Seeded `50/50` Partition (164 Test Problems) & `HumanEval/34` Exception
- For the **163 HumanEval problems** whose `def check(candidate):` has $M \ge 2$ assertions:
  - `build_seeded_50_50_split` transforms `def check(candidate):` via Python `ast` instrumentation, preserving **100% of module preambles, helper functions, imports, local setup variables (`HumanEval/151`), and loop RNG draws** (`random.seed(split_seed)` is seeded deterministically before calling `check(entry_point)` on `HumanEval/32, 38, 44, 50, 53`).
  - Assertion indices `0..M-1` are permuted via `random.Random(f"humaneval:{split_seed}:{task_id}")` into $\lfloor M/2 \rfloor$ visible `feedback_tests` indices and $M - \lfloor M/2 \rfloor$ disjoint `hidden_tests` indices, gating `candidate(...)` execution strictly by `_he_idx in _HE_ACTIVE_SET`.
- **Explicit Documentation & Non-Leakage Verification of `HumanEval/34` (`def unique(l: list)`)**:
  - **Why Two Curated Visible Assertions + Reserved Official Hidden Assertion (`partition_ratio = "2:1 (curated_visible:official_hidden)"`)**: `HumanEval/34` is the sole problem in HumanEval whose official `check(unique)` contains only $M = 1$ assertion (`assert candidate([5, 3, 5, 2, 3, 3, 9, 0, 123]) == [0, 2, 3, 5, 9, 123]`). Placing that lone official assertion in `feedback_tests` would leave `hidden_tests` empty ($0$ tests), whereas placing it in `hidden_tests` without a visible supplement would leave `feedback_tests` empty ($0$ tests). Reserving OpenAI's official assertion (`HumanEval/34#assert_0`) exclusively for `hidden_tests` preserves an unmodified held-out official scorer, while **two** curated visible assertions are used in `feedback_tests` so visible feedback tests both core specification requirements independently and blocks trivial 1-case constant hardcoding:
    1. `HumanEval/34#curated_fb_0`: `assert candidate([3, 1, 2, 1, 3]) == [1, 2, 3]` (verifies duplicate removal and ascending sort on positive integers).
    2. `HumanEval/34#curated_fb_1`: `assert candidate([-2, 4, -2, 0]) == [-2, 0, 4]` (verifies negative integers and zero; ensures a constant `return [1, 2, 3]` fails visible feedback with `1/2` passed).
  - **How Constructed**: Hand-authored directly from the problem's natural-language specification (`"Return sorted unique elements in a list"`) using small integer vectors disjoint from the official hidden test vector (`[5, 3, 5, 2, 3, 3, 9, 0, 123]`), prior to running any v2 experiments.
  - **Programmatic Non-Leakage Verification (`scripts/validate_protocol_v2_partitions.py` & `tests/test_protocol_v2.py`)**:
    1. Neither the hidden expected answer `[0, 2, 3, 5, 9, 123]` nor the hidden input vector `[5, 3, 5, 2, 3, 3, 9, 0, 123]` (nor distinctive elements such as `123`) appears anywhere in the `HumanEval/34` feedback script.
    2. Runtime feedback generated on failing `HumanEval/34` attempts under `F1`, `F2`, and `F3` contains zero tokens/values from the hidden expected answer `[0, 2, 3, 5, 9, 123]`.
    3. A lookup-table cheat hardcoded to pass **both** curated feedback cases (`[3, 1, 2, 1, 3] -> [1, 2, 3]` and `[-2, 4, -2, 0] -> [-2, 0, 4]`, returning `[]` otherwise) passes `feedback_tests` (`AC`) and **fails `hidden_tests` (`WA`)**, confirming that passing visible feedback neither reveals nor satisfies the hidden official assertion.
- **Retained Verification Reports**:
  - `results_v2/protocol_validation/humaneval_164_partition_validation.json` (`.csv`) — **164/164** non-empty, disjoint, `164/164` canonical solutions `AC` on both partitions, and `all_non_leakage_checks_passed: true` on `HumanEval/34`.
  - `results_v2/protocol_validation/mbpp_500_partition_validation.json` (`.csv`) — **500/500** non-empty, disjoint seeded `1:2` splits.
  - `configs/test_partitions_v2_seed42.json`

---

## 3. Strict `DPO v2` Checkpoint Loading & Exact Commit Pinning

1. **Strict `checkpoints/dpo_v2/final` Resolution (Zero Fallback to `v1` DPO)**:
   - Implemented in `resolve_strict_dpo_v2_checkpoint` (`src/utils/repro.py`) and enforced in `notebooks/07_evaluation_and_ablations_v2.ipynb` for both the main 5-arm evaluation grid (Step 2) and the feedback/trajectory ablations (Step 3).
   - Matches only exact directory segment `dpo_v2` (never `dpo`), rejects any directory carrying `v1` DPO manifest/metadata signatures, and raises `FileNotFoundError` immediately if `checkpoints/dpo_v2/final` is missing rather than falling back to `checkpoints/dpo/final` or skipping the arm.
2. **Exact 40-Character Commit SHA Pinning in Both v2 Notebooks**:
   - Both `notebooks/06_dpo_training_v2.ipynb` and `notebooks/07_evaluation_and_ablations_v2.ipynb` pin `PINNED_COMMIT_SHA = "003e0040f30777ae68d25bbf487f8023f75fd19f"` (which supersedes pre-review commit `43fe5fafceaeb7d0059cc86872fcc0728cd80cda` with all 4 pre-approval corrections plus multi-GPU PEFT DPO protection), execute `git -C temp_repo checkout {PINNED_COMMIT_SHA}`, and verify `git rev-parse HEAD == PINNED_COMMIT_SHA` (raising `RuntimeError` on any mismatch) rather than floating on `Rajdeep` branch `HEAD`.

---

## 4. DPO v2 Regeneration, Deduplication & Independent Validation

Implemented in `src/training/dpo.py` (`make_preference_pairs_v2`, `validate_and_deduplicate_dpo_pairs`, `classify_repair_category`, `compute_dpo_truncation_stats`) and `notebooks/06_dpo_training_v2.ipynb`:

1. **Expanded Execution Rollouts & Fixed Extraction**: Scans `codeparrot/apps` `train[:1500]` (`K=3`, `batch_size=16`, `seed=42`) using the post-`2b696ed` `extract_code_block` parser plus `is_severed_snippet()` filtering so inline-backtick `print(...)` fragments are rejected immediately.
2. **Deduplication & Independent Sandbox Re-Execution**: Every candidate `(prompt, chosen, rejected)` pair is deduplicated and **independently re-executed** against `normalize_tests(prob)`, retaining a pair iff `chosen == AC` and `rejected != AC`.
3. **Eliminated 128-Token Prompt Truncation**: Enforces `max_prompt_length = 768`, `max_length = 1280`, and `remove_unused_columns = False` dynamically across TRL versions, recording exact tokenizer truncation statistics, repair categories, and SFT parent checkpoint SHA-256 lineage in `results_v2/dpo/dpo_pair_validation_report.json`.

---

## 5. Error Classification, Token Measurement, Timeout & Provenance Fixes

- **`AssertionError` $\rightarrow$ `WA`**: `run_code()` (`src/execution/executor.py`) classifies `AssertionError` tracebacks as `WA` rather than `RE`. Preserved `v1` HumanEval outputs are non-destructively reclassified in `results/v1_humaneval_error_breakdown_reclassified_wa.json` (`.csv`).
- **Exact Tokenizer Token Counts & Uncapped Batch Generation**: `_generate_code_batch` measures exact generated token IDs (`token_count_source = "measured_tokenizer"`), and Protocol v2 sets `max_gen_time = None`.
- **Runtime `v2` Manifests**: All `v2` runs call `write_runtime_manifest()` at execution time (`"manifest_source": "generated_at_runtime"`).
