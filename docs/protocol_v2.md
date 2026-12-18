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

- **No Hidden-Test Stopping Leak**: Unlike designs that break out of the loop when `hidden_tests` pass, `visible_feedback_ac` never inspects `hidden_tests` to decide whether to stop or continue. If a candidate passes `feedback_tests` (`AC`) on turn $t$ but fails `hidden_tests` (`WA`), the agent stops at turn $t$ (because all visible checks passed) and is scored as **unsolved (`WA`)** on the full benchmark (`visible_feedback_overfit_count` tracks these cases explicitly).
- **Dual Candidate-Selection Reporting for `F0`**:
  1. `fix_at_k` (**Best-of-$K$ / Pass@$K$**): Standard repeated-sampling upper bound (`True` iff any of the $K$ blind samples passes `feedback_tests` $\cup$ `hidden_tests`).
  2. `non_oracle_selected_at_k` (**Oracle-Free Visible-Test Filtering**): Selects the first attempt in $1\dots k$ that passes `feedback_tests` (or attempt $k$ if none pass `feedback_tests`) and checks whether that selected candidate also passes `hidden_tests`. Note that for `F1`–`F3`, `fix_at_k` and `non_oracle_selected_at_k` are mathematically identical because `visible_feedback_ac` halts on the first `feedback_tests == AC` turn.
- **Standalone `F2` ($K=3$) Ablation Run**: In `notebooks/07_evaluation_and_ablations_v2.ipynb`, `F2` ($K=3$) is executed as its own standalone $K=3$ evaluation run (`results_v2/ablation_f2_traceback_k3.jsonl`) alongside `F0`, `F1`, `F3`, and `FAKE`, eliminating cross-run $K=7$ slicing.

---

## 2. Deterministic Seeded 50/50 Test Partitioning (`split_seed = 42`)

Implemented in `build_seeded_50_50_split` (`src/utils/test_cases.py`) and recorded in `configs/test_partitions_v2_seed42.json` as well as in every JSONL evaluation row (`split_seed`, `feedback_test_ids`, `hidden_test_ids`):

### 2.1 MBPP (500 Test Problems)
- Each MBPP `test` item has 3 official assertions in `test_list` (plus `test_setup_code` where present, e.g., binary-tree node definitions in `task_id=367`, prepended automatically to every assertion).
- Rather than always assigning `test_list[0]` to feedback (which introduces assertion-ordering bias), indices `[0, 1, 2]` are permuted deterministically per problem using `random.Random(f"mbpp:{split_seed}:{task_id}")`.
- $n_{\text{fb}} = 1$ shuffled assertion is assigned to `feedback_tests` and the remaining $2$ disjoint assertions are assigned to `hidden_tests`, with explicit IDs `mbpp_{task_id}#test_{i}`.
- Across the 500 MBPP test problems at `split_seed = 42`, every assertion index (`test_0`, `test_1`, `test_2`) is balanced across feedback vs. hidden partitions, with **500/500 non-empty, strictly disjoint splits**.

### 2.2 HumanEval (164 Test Problems)
- OpenAI HumanEval defines tests inside `def check(candidate):`, including module-level helper functions (`poly`, `encode_cyclic`, `encode_shift`), local imports, pre-assertion variable definitions (`lst`, `odd_sum` in `HumanEval/151`), `solution = candidate(...)` pre-calls (`HumanEval/32`), and `for ... in range(...)` assertion loops (`HumanEval/32, 38, 44, 50, 53`).
- `build_seeded_50_50_split` transforms `def check(candidate):` via Python `ast` instrumentation:
  - Preserves **100% of module preambles, helper functions, imports, local setup variables, and loop RNG draws** (`random.seed(split_seed)` is seeded deterministically before calling `check(entry_point)` so randomized loops in `HumanEval/38, 50, 53` produce identical, disjoint test inputs across partitions and runs).
  - Counts total assertion executions $M$ and permutes `0..M-1` via `random.Random(f"humaneval:{split_seed}:{task_id}")` into $\lfloor M/2 \rfloor$ `feedback_tests` indices and $M - \lfloor M/2 \rfloor$ disjoint `hidden_tests` indices.
  - Gates `candidate(...)` execution and `assert ...` strictly by `_he_idx in _HE_ACTIVE_SET`, so `candidate` is never invoked on hidden inputs during feedback evaluation.
- **Documented Single-Assertion Exception (`HumanEval/34`, `unique`)**: `HumanEval/34` is the sole HumanEval problem whose official `check(candidate)` contains only $M = 1$ assertion. Protocol v2 reserves OpenAI's official assertion (`HumanEval/34#assert_0`) for `hidden_tests` and assigns 2 disjoint curated visible sorted-uniqueness assertions (`HumanEval/34#curated_fb_0`, `HumanEval/34#curated_fb_1`) to `feedback_tests` (`partition_source = "curated_visible_supplement_single_official_assert"`).
- **Retained 164-Problem Verification Report**: `scripts/validate_protocol_v2_partitions.py` verifies all 164 HumanEval and 500 MBPP problems and retains full per-problem reports in:
  - `results_v2/protocol_validation/humaneval_164_partition_validation.json` (`.csv`)
  - `results_v2/protocol_validation/mbpp_500_partition_validation.json` (`.csv`)
  - `configs/test_partitions_v2_seed42.json`

---

## 3. DPO v2 Regeneration, Deduplication & Independent Validation

Implemented in `src/training/dpo.py` (`make_preference_pairs_v2`, `validate_and_deduplicate_dpo_pairs`, `classify_repair_category`, `compute_dpo_truncation_stats`) and `notebooks/06_dpo_training_v2.ipynb`:

1. **Expanded Execution Rollouts & Fixed Extraction**: Scans `codeparrot/apps` `train[:1500]` (`K=3`, `batch_size=16`, `seed=42`) using the post-`2b696ed` `extract_code_block` parser plus `is_severed_snippet()` filtering so inline-backtick `print(...)` fragments are rejected immediately.
2. **Deduplication & Independent Sandbox Re-Execution**: Every candidate `(prompt, chosen, rejected)` pair is deduplicated (by exact `(prompt, chosen, rejected)` SHA-256 and `(prompt, chosen)` SHA-256) and **independently re-executed** against `normalize_tests(prob)`:
   - Retains a pair iff `chosen` achieves `AC` and `rejected` fails (`status in {"WA", "RE", "CE", "TLE", "MLE"}`).
3. **Eliminated 128-Token Prompt Truncation**: `run_dpo_training` inspects `DPOConfig` and `DPOTrainer` signatures dynamically to enforce `max_prompt_length = 768`, `max_length = 1280`, and `remove_unused_columns = False` across all TRL versions, recording exact tokenizer prompt/sequence truncation rates before training begins.
4. **Recorded Validation Artifact (`results_v2/dpo/dpo_pair_validation_report.json`)**: Records final valid pair count, filtering breakdown, deterministic repair categories (`algorithmic_logic_repair`, `syntax_or_indentation_repair`, `import_or_dependency_repair`, `signature_or_self_repair`, `io_or_entrypoint_wrapper_repair`), prompt/sequence truncation statistics, and exact SFT parent checkpoint path + `adapter_model.safetensors` SHA-256 hash.

---

## 4. Error Classification, Token Measurement, Timeout & Provenance Fixes

- **`AssertionError` $\rightarrow$ `WA`**: `run_code()` (`src/execution/executor.py`) now classifies `AssertionError` tracebacks as `WA` (Wrong Answer) rather than `RE` (Runtime Error). Preserved `v1` HumanEval outputs are non-destructively reclassified in `results/v1_humaneval_error_breakdown_reclassified_wa.json` (`.csv`).
- **Exact Tokenizer Token Counts & Uncapped Batch Generation**: `_generate_code_batch` measures exact generated token IDs (`token_count_source = "measured_tokenizer"`), replacing `v1`'s `len(code)/3.6` estimate (`"estimated_char_div_3.6"`). Protocol v2 defaults to `max_gen_time = None` (relying on `max_new_tokens = 320` + fence EOS stopping) so GPU load fluctuations never cause wall-clock mid-line truncation.
- **Corrected `v1` Manifests & Runtime `v2` Manifests**: All `v1` `run_manifest.json` files are tagged `"manifest_source": "reconstructed_from_kaggle_execution_log"` with log-verified provenance (`SFT`: `git_commit: null`, `datasetVersionId=19613568`, `kernelVersionId=349584545` producing identical final weights at `checkpoint-250` and `final`; `PPO`: `36c8055b...`, `feedback_mode: "N/A (single-turn K=1 PPO rollout)"`; `DPO v1`: `0052278a...`; `Eval v1`: `61025cc`, `max_gen_time_sec: 45.0`). All `v2` runs call `write_runtime_manifest()` at execution time (`"manifest_source": "generated_at_runtime"`).
