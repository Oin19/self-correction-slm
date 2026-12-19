"""Benchmark test-case normalization and seeded feedback-hidden partitioning (HumanEval 50/50; MBPP seeded 1:2)."""
import ast
import copy
import json
import random
from typing import Any, Dict, List, Optional, Set, Tuple


def packed_test_count(stdin_text: str) -> int:
    """Return T when stdin looks like a packed multi-test suite (first line = T)."""
    if not isinstance(stdin_text, str) or not stdin_text:
        return 1
    first = stdin_text.split("\n", 1)[0].strip()
    if not first.isdigit():
        return 1
    t = int(first)
    if 1 < t <= 1000:
        return t
    return 1


def score_io_output(actual: str, expected: str, packed_tests: int = 1) -> tuple:
    """Partial credit for I/O tests, including packed APPS multi-test stdin.

    Returns (passed, total):
    - Full match (string or token): (max(t,1), max(t,1))
    - Expected non-empty lines == T: score line i as test i
    - Blank-line blocks == T: score block i as test i
    - Else multi-line expected: line-level partial (total = # non-empty lines)
    - Single-line mismatch: (0, max(t, 1))
    """
    exp = (expected or "").strip()
    act = (actual or "").strip()
    t = max(int(packed_tests or 1), 1)

    if not exp:
        return (0, t)
    if act == exp or (act.split() and act.split() == exp.split()):
        return (t, t)

    exp_lines = [ln.strip() for ln in exp.splitlines() if ln.strip()]
    act_lines = [ln.strip() for ln in act.splitlines() if ln.strip()]
    exp_blocks = [b.strip() for b in exp.split("\n\n") if b.strip()]
    act_blocks = [b.strip() for b in act.split("\n\n") if b.strip()]

    if t > 1 and len(exp_lines) == t:
        passed = sum(
            1 for i in range(t) if i < len(act_lines) and act_lines[i] == exp_lines[i]
        )
        return (passed, t)

    if t > 1 and len(exp_blocks) == t:
        passed = sum(
            1 for i in range(t) if i < len(act_blocks) and act_blocks[i] == exp_blocks[i]
        )
        return (passed, t)

    if len(exp_lines) > 1:
        n = len(exp_lines)
        m = len(act_lines)
        passed = sum(1 for i in range(min(n, m)) if act_lines[i] == exp_lines[i])
        return (passed, n)

    return (0, t)


def _cases_from_input_output(raw) -> list:
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except Exception:
            return []
    if isinstance(raw, list):
        return raw
    if not isinstance(raw, dict):
        return []
    ins, outs, fn = raw.get("inputs", []), raw.get("outputs", []), raw.get("fn_name")
    cases = []
    for inp, out in zip(ins, outs):
        if fn:
            if isinstance(inp, list):
                args = ", ".join(repr(x) for x in inp)
            elif isinstance(inp, dict):
                args = ", ".join(f"{k}={v!r}" for k, v in inp.items())
            else:
                args = repr(inp)
            cases.append({"assertion": f"assert {fn}({args}) == {out!r}"})
        else:
            inp_s = "\n".join(inp) if isinstance(inp, list) else str(inp)
            out_s = "\n".join(out) if isinstance(out, list) else str(out)
            case = {"input": inp_s, "output": out_s}
            t = packed_test_count(inp_s)
            if t > 1:
                case["packed_tests"] = t
            cases.append(case)
    return cases


def normalize_tests(ex: dict) -> list:
    """Normalize APPS/HumanEval/MBPP test fields into executor-ready cases.

    Prefers multi-case sources (input_output / test_list) over a monolithic
    ``test`` script so passed/total can be > 1 and partial reward works.
    Packed APPS stdin suites keep ``packed_tests=T`` so the executor can
    award segment/line partial credit instead of a single 0/1.
    Never duplicates cases to pad the count.
    """
    sources = []

    raw = ex.get("input_output", ex.get("test_cases", []))
    io_cases = _cases_from_input_output(raw)
    if io_cases:
        sources.append(io_cases)

    if isinstance(ex.get("test_list"), list) and ex["test_list"]:
        setup = (ex.get("test_setup_code") or "").strip() if isinstance(ex.get("test_setup_code"), str) else ""
        tl = [
            {"assertion": f"{setup}\n{x}" if setup else x}
            for x in ex["test_list"]
            if isinstance(x, str) and x.strip()
        ]
        if tl:
            sources.append(tl)

    if isinstance(ex.get("test"), str) and ex["test"].strip():
        test_str = ex["test"].strip()
        entry_point = ex.get("entry_point")
        if isinstance(entry_point, str) and entry_point.strip():
            check_call = f"check({entry_point.strip()})"
            if "def check(" in test_str and check_call not in test_str:
                test_str = f"{test_str}\n\n{check_call}\n"
        sources.append([test_str])

    if not sources:
        return []
    # Most cases first so partial credit has room; ties keep preference order above.
    return max(sources, key=len)


def _node_references_candidate(node: ast.AST) -> bool:
    return any(isinstance(n, ast.Name) and n.id == "candidate" for n in ast.walk(node))


def _static_range_len(iter_node: ast.AST) -> Optional[int]:
    if not isinstance(iter_node, ast.Call):
        return None
    if not (isinstance(iter_node.func, ast.Name) and iter_node.func.id == "range"):
        return None
    vals: List[int] = []
    for arg in iter_node.args:
        if isinstance(arg, ast.Constant) and isinstance(arg.value, int):
            vals.append(arg.value)
        elif (
            isinstance(arg, ast.UnaryOp)
            and isinstance(arg.op, ast.USub)
            and isinstance(arg.operand, ast.Constant)
            and isinstance(arg.operand.value, int)
        ):
            vals.append(-arg.operand.value)
        else:
            return None
    if len(vals) == 1:
        return len(range(vals[0]))
    if len(vals) == 2:
        return len(range(vals[0], vals[1]))
    if len(vals) == 3 and vals[2] != 0:
        return len(range(vals[0], vals[1], vals[2]))
    return None


def _count_assertions_in_block(stmts: List[ast.stmt]) -> int:
    total = 0
    for stmt in stmts:
        if isinstance(stmt, ast.Assert):
            total += 1
        elif isinstance(stmt, ast.For):
            if not any(isinstance(x, ast.Assert) for x in ast.walk(stmt)):
                continue
            inner = _count_assertions_in_block(stmt.body)
            if inner == 0:
                continue
            trip = _static_range_len(stmt.iter)
            if trip is None:
                raise ValueError(f"Unsupported non-static For loop in check(): {ast.unparse(stmt)}")
            total += trip * inner
    return total


def _instrument_check_block(stmts: List[ast.stmt]) -> List[ast.stmt]:
    """Gate every Assert (plus any immediately preceding candidate() setup call) by _he_idx in _HE_ACTIVE_SET."""
    out: List[ast.stmt] = []
    i = 0
    while i < len(stmts):
        stmt = stmts[i]
        # Pair e.g. `solution = candidate(...)` immediately followed by `assert ...` (HumanEval/32)
        if (
            not isinstance(stmt, (ast.Assert, ast.For))
            and _node_references_candidate(stmt)
            and i + 1 < len(stmts)
            and isinstance(stmts[i + 1], ast.Assert)
        ):
            gated_body_src = f"{ast.unparse(stmt)}\n{ast.unparse(stmts[i + 1])}"
            i += 2
        elif isinstance(stmt, ast.Assert):
            gated_body_src = ast.unparse(stmt)
            i += 1
        elif isinstance(stmt, ast.For):
            new_for = copy.deepcopy(stmt)
            new_for.body = _instrument_check_block(new_for.body)
            out.append(new_for)
            i += 1
            continue
        else:
            out.append(copy.deepcopy(stmt))
            i += 1
            continue

        indented_body = "\n".join("        " + ln for ln in gated_body_src.splitlines())
        wrapper_src = (
            "_he_idx += 1\n"
            "if _he_idx in _HE_ACTIVE_SET:\n"
            "    _he_total += 1\n"
            "    try:\n"
            f"{indented_body}\n"
            "        _he_passed += 1\n"
            "    except AssertionError:\n"
            "        if _he_status == 'AC':\n"
            "            _he_status = 'WA'\n"
            "        if _he_first_tb is None:\n"
            "            _he_first_tb = _he_tb_mod.format_exc()\n"
            "    except MemoryError:\n"
            "        _he_status = 'MLE'\n"
            "        if _he_first_tb is None:\n"
            "            _he_first_tb = _he_tb_mod.format_exc()\n"
            "    except Exception:\n"
            "        if _he_status != 'MLE':\n"
            "            _he_status = 'RE'\n"
            "        if _he_first_tb is None:\n"
            "            _he_first_tb = _he_tb_mod.format_exc()\n"
        )
        out.extend(ast.parse(wrapper_src).body)
    return out


def _build_instrumented_humaneval_script(
    test_str: str,
    entry_point: str,
    active_indices: Set[int],
    split_seed: int,
) -> str:
    """Produce a standalone HumanEval test script activating only ``active_indices`` inside ``check(candidate)``."""
    tree = ast.parse(test_str)
    new_body: List[ast.stmt] = []
    found_check = False
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == "check":
            found_check = True
            new_fn = copy.deepcopy(node)
            init_stmts = ast.parse(
                "import sys as _he_sys, traceback as _he_tb_mod\n"
                f"_HE_ACTIVE_SET = {sorted(active_indices)!r}\n"
                "_he_idx = -1\n"
                "_he_total = 0\n"
                "_he_passed = 0\n"
                "_he_status = 'AC'\n"
                "_he_first_tb = None\n"
            ).body
            tail_stmts = ast.parse(
                "if _he_total == 0:\n"
                "    _he_status = 'WA'\n"
                "    _he_first_tb = 'AssertionError: No active assertions executed.\\n'\n"
                "if _he_passed == _he_total and _he_total > 0:\n"
                "    _he_sys.stdout.write(f'###HE_RES###{_he_passed}|{_he_total}|AC\\n')\n"
                "else:\n"
                "    if _he_status == 'AC':\n"
                "        _he_status = 'WA'\n"
                "    _he_sys.stderr.write(f'###HE_RES###{_he_passed}|{_he_total}|{_he_status}\\n' + (_he_first_tb or ''))\n"
                "    _he_sys.exit(1)\n"
            ).body
            new_fn.body = init_stmts + _instrument_check_block(new_fn.body) + tail_stmts
            new_body.append(new_fn)
        else:
            # Drop any top-level check(...) call if already present so we invoke it once with deterministic RNG seed.
            if (
                isinstance(node, ast.Expr)
                and isinstance(node.value, ast.Call)
                and isinstance(node.value.func, ast.Name)
                and node.value.func.id == "check"
            ):
                continue
            new_body.append(copy.deepcopy(node))

    if not found_check:
        raise ValueError("HumanEval test script does not define def check(candidate).")

    mod = ast.Module(body=new_body, type_ignores=[])
    ast.fix_missing_locations(mod)
    unparsed = ast.unparse(mod)
    return (
        f"{unparsed}\n\n"
        f"import random as _he_global_rnd\n"
        f"_he_global_rnd.seed({int(split_seed)})\n"
        f"check({entry_point.strip()})\n"
    )


def _build_curated_humaneval_34_feedback_script(entry_point: str) -> str:
    """Curated visible feedback assertions for HumanEval/34 (the single 1-assert problem in HumanEval).

    Rationale & non-leakage design:
      - OpenAI's official ``check(unique)`` contains only 1 assertion:
        ``assert candidate([5, 3, 5, 2, 3, 3, 9, 0, 123]) == [0, 2, 3, 5, 9, 123]``.
      - That official assertion is reserved exclusively for ``hidden_tests`` so final scoring remains held-out.
      - Two curated visible assertions are constructed directly from the natural-language specification
        ("Return sorted unique elements in a list") using small integer inputs disjoint from the hidden test:
          1. ``[3, 1, 2, 1, 3] -> [1, 2, 3]`` (verifies duplicate removal and ascending sort on positive ints)
          2. ``[-2, 4, -2, 0] -> [-2, 0, 4]`` (verifies negative integers and zero; prevents 1-case constant return)
      - Neither the hidden input vector nor the hidden expected answer ``[0, 2, 3, 5, 9, 123]`` appears in this script.
    """
    curated_src = (
        "METADATA = {'source': 'curated_visible_supplement_single_official_assert'}\n\n"
        "def check(candidate):\n"
        "    assert candidate([3, 1, 2, 1, 3]) == [1, 2, 3]\n"
        "    assert candidate([-2, 4, -2, 0]) == [-2, 0, 4]\n"
    )
    return _build_instrumented_humaneval_script(curated_src, entry_point, {0, 1}, split_seed=42)


def build_seeded_50_50_split(ex: Dict[str, Any], split_seed: int = 42) -> Dict[str, Any]:
    """Build a deterministic, disjoint feedback vs. hidden test partition (HumanEval 50/50; MBPP seeded 1:2).

    Partition ratios:
      - **HumanEval** (163 problems with M >= 2 assertions): ``floor(M/2)`` visible feedback assertions and
        ``M - floor(M/2)`` disjoint hidden scoring assertions (50/50 split; ``HumanEval/34`` uses 2 curated visible
        feedback assertions + 1 reserved official hidden assertion).
      - **MBPP** (500 problems with 3 ``test_list`` assertions each): deterministic seeded ``1:2`` partition
        (1 visible feedback assertion and 2 disjoint hidden scoring assertions per problem, eliminating assertion-order bias).

    Returns a dictionary containing:
      - ``task_id``: problem identifier
      - ``benchmark``: ``"humaneval"`` | ``"mbpp"`` | ``"io"``
      - ``split_seed``: integer seed used for deterministic partitioning
      - ``partition_ratio``: ``"<n_feedback>:<n_hidden>"`` (e.g. ``"1:2"`` for MBPP)
      - ``partition_source``: provenance string describing the split method
      - ``total_official_tests``: total assertion/case count before splitting
      - ``feedback_tests``: executor-ready visible feedback test list (non-empty)
      - ``hidden_tests``: executor-ready held-out scoring test list (non-empty, disjoint from feedback_tests)
      - ``all_tests``: full official test list
      - ``feedback_test_ids``: ordered identifiers for visible feedback checks
      - ``hidden_test_ids``: ordered identifiers for hidden scoring checks
    """
    task_id = str(
        ex.get("task_id")
        if ex.get("task_id") is not None
        else ex.get("problem_id", ex.get("id", "unknown"))
    )

    # 1. MBPP benchmark (`test_list` + optional `test_setup_code`)
    if isinstance(ex.get("test_list"), list) and ex["test_list"]:
        setup = (ex.get("test_setup_code") or "").strip() if isinstance(ex.get("test_setup_code"), str) else ""
        raw_assertions = [x.strip() for x in ex["test_list"] if isinstance(x, str) and x.strip()]
        cases = [{"assertion": f"{setup}\n{a}" if setup else a} for a in raw_assertions]
        n = len(cases)
        if n < 2:
            raise ValueError(f"MBPP item {task_id} has fewer than 2 assertions ({n}); cannot partition feedback vs hidden.")
        indices = list(range(n))
        rng = random.Random(f"mbpp:{int(split_seed)}:{task_id}")
        rng.shuffle(indices)
        n_fb = max(1, n // 2)
        fb_idx = sorted(indices[:n_fb])
        hid_idx = sorted(indices[n_fb:])
        ratio_tag = f"{len(fb_idx)}_to_{len(hid_idx)}"
        return {
            "task_id": task_id,
            "benchmark": "mbpp",
            "split_seed": int(split_seed),
            "partition_ratio": f"{len(fb_idx)}:{len(hid_idx)}",
            "partition_source": (
                f"seeded_{ratio_tag}_mbpp_test_list_with_setup"
                if setup
                else f"seeded_{ratio_tag}_mbpp_test_list"
            ),
            "has_setup_code": bool(setup),
            "total_official_tests": n,
            "feedback_tests": [cases[i] for i in fb_idx],
            "hidden_tests": [cases[i] for i in hid_idx],
            "all_tests": cases,
            "feedback_test_ids": [f"mbpp_{task_id}#test_{i}" for i in fb_idx],
            "hidden_test_ids": [f"mbpp_{task_id}#test_{i}" for i in hid_idx],
        }

    # 2. HumanEval benchmark (`test` script with `def check(candidate):` + `entry_point`)
    if isinstance(ex.get("test"), str) and ex["test"].strip() and ex.get("entry_point"):
        test_str = ex["test"].strip()
        entry_point = str(ex["entry_point"]).strip()
        tree = ast.parse(test_str)
        check_fn = next(
            (n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "check"),
            None,
        )
        if check_fn is None:
            raise ValueError(f"HumanEval item {task_id} missing def check(candidate).")
        m_total = _count_assertions_in_block(check_fn.body)
        if m_total == 1:
            if task_id != "HumanEval/34" and entry_point != "unique":
                raise ValueError(
                    f"Unexpected single-assertion HumanEval problem {task_id} ({entry_point}); manual review required."
                )
            fb_script = _build_curated_humaneval_34_feedback_script(entry_point)
            hid_script = _build_instrumented_humaneval_script(test_str, entry_point, {0}, split_seed=int(split_seed))
            all_script = hid_script
            return {
                "task_id": task_id,
                "benchmark": "humaneval",
                "split_seed": int(split_seed),
                "partition_ratio": "2:1 (curated_visible:official_hidden)",
                "partition_source": "curated_visible_supplement_single_official_assert",
                "has_setup_code": False,
                "total_official_tests": 1,
                "feedback_tests": [fb_script],
                "hidden_tests": [hid_script],
                "all_tests": [fb_script, hid_script],
                "feedback_test_ids": [f"{task_id}#curated_fb_0", f"{task_id}#curated_fb_1"],
                "hidden_test_ids": [f"{task_id}#assert_0"],
            }

        indices = list(range(m_total))
        rng = random.Random(f"humaneval:{int(split_seed)}:{task_id}")
        rng.shuffle(indices)
        n_fb = max(1, m_total // 2)
        fb_idx = sorted(indices[:n_fb])
        hid_idx = sorted(indices[n_fb:])
        fb_script = _build_instrumented_humaneval_script(
            test_str, entry_point, set(fb_idx), split_seed=int(split_seed)
        )
        hid_script = _build_instrumented_humaneval_script(
            test_str, entry_point, set(hid_idx), split_seed=int(split_seed)
        )
        all_script = _build_instrumented_humaneval_script(
            test_str, entry_point, set(range(m_total)), split_seed=int(split_seed)
        )
        has_non_assert_setup = any(not isinstance(s, ast.Assert) for s in check_fn.body)
        return {
            "task_id": task_id,
            "benchmark": "humaneval",
            "split_seed": int(split_seed),
            "partition_ratio": f"{len(fb_idx)}:{len(hid_idx)}",
            "partition_source": "seeded_50_50_ast_instrumented_check",
            "has_setup_code": has_non_assert_setup,
            "total_official_tests": m_total,
            "feedback_tests": [fb_script],
            "hidden_tests": [hid_script],
            "all_tests": [all_script],
            "feedback_test_ids": [f"{task_id}#assert_{i}" for i in fb_idx],
            "hidden_test_ids": [f"{task_id}#assert_{i}" for i in hid_idx],
        }

    # 3. Generic multi-case I/O or assertion suite (APPS)
    cases = normalize_tests(ex)
    n = len(cases)
    if n < 2:
        raise ValueError(f"Item {task_id} has fewer than 2 normalized cases ({n}); cannot partition feedback vs hidden.")
    indices = list(range(n))
    rng = random.Random(f"io:{int(split_seed)}:{task_id}")
    rng.shuffle(indices)
    n_fb = max(1, n // 2)
    fb_idx = sorted(indices[:n_fb])
    hid_idx = sorted(indices[n_fb:])
    return {
        "task_id": task_id,
        "benchmark": "io",
        "split_seed": int(split_seed),
        "partition_ratio": f"{len(fb_idx)}:{len(hid_idx)}",
        "partition_source": "seeded_50_50_io_cases",
        "has_setup_code": False,
        "total_official_tests": n,
        "feedback_tests": [cases[i] for i in fb_idx],
        "hidden_tests": [cases[i] for i in hid_idx],
        "all_tests": cases,
        "feedback_test_ids": [f"{task_id}#case_{i}" for i in fb_idx],
        "hidden_test_ids": [f"{task_id}#case_{i}" for i in hid_idx],
    }


build_seeded_feedback_hidden_split = build_seeded_50_50_split
