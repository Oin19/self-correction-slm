"""Non-destructively reclassify HumanEval AssertionError tracebacks from RE -> WA across preserved v1 JSONL outputs."""

import csv
import glob
import json
import os
from typing import Any, Dict, List

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def reclassify_turn_status(status: str, traceback_text: str) -> str:
    if status == "RE" and "AssertionError" in (traceback_text or ""):
        return "WA"
    return status


def analyze_v1_humaneval_file(path: str) -> Dict[str, Any]:
    raw_turn_counts: Dict[str, int] = {"AC": 0, "WA": 0, "RE": 0, "CE": 0, "TLE": 0, "MLE": 0}
    reclass_turn_counts: Dict[str, int] = {"AC": 0, "WA": 0, "RE": 0, "CE": 0, "TLE": 0, "MLE": 0}
    raw_final_counts: Dict[str, int] = {"AC": 0, "WA": 0, "RE": 0, "CE": 0, "TLE": 0, "MLE": 0}
    reclass_final_counts: Dict[str, int] = {"AC": 0, "WA": 0, "RE": 0, "CE": 0, "TLE": 0, "MLE": 0}
    reclassified_turns = 0
    total_turns = 0
    total_problems = 0

    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            total_problems += 1
            turns = rec.get("turn_history") or []
            if not turns and rec.get("history"):
                turns = [
                    {
                        "status": h["result"]["status"],
                        "traceback": h["result"].get("traceback", ""),
                    }
                    for h in rec["history"]
                ]

            last_raw = rec.get("final_status", "CE")
            last_new = last_raw
            for t in turns:
                total_turns += 1
                st_raw = t.get("status", "CE")
                tb = t.get("traceback", "")
                st_new = reclassify_turn_status(st_raw, tb)
                if st_new != st_raw:
                    reclassified_turns += 1
                raw_turn_counts[st_raw] = raw_turn_counts.get(st_raw, 0) + 1
                reclass_turn_counts[st_new] = reclass_turn_counts.get(st_new, 0) + 1
                last_raw = st_raw
                last_new = st_new

            raw_final_counts[last_raw] = raw_final_counts.get(last_raw, 0) + 1
            reclass_final_counts[last_new] = reclass_final_counts.get(last_new, 0) + 1

    return {
        "file": os.path.basename(path),
        "total_problems": total_problems,
        "total_turns": total_turns,
        "turns_reclassified_RE_to_WA": reclassified_turns,
        "raw_v1_turn_counts": raw_turn_counts,
        "corrected_turn_counts": reclass_turn_counts,
        "raw_v1_final_status_counts": raw_final_counts,
        "corrected_final_status_counts": reclass_final_counts,
    }


def main() -> None:
    results_dir = os.path.join(REPO_ROOT, "results")
    candidates = sorted(
        p
        for p in glob.glob(os.path.join(results_dir, "*.jsonl"))
        if ("humaneval" in os.path.basename(p) or os.path.basename(p).startswith("ablation_"))
    )
    summaries: List[Dict[str, Any]] = [analyze_v1_humaneval_file(p) for p in candidates]

    out_json = os.path.join(results_dir, "v1_humaneval_error_breakdown_reclassified_wa.json")
    out_csv = os.path.join(results_dir, "v1_humaneval_error_breakdown_reclassified_wa.csv")

    payload = {
        "note": "Non-destructive reclassification of preserved v1 HumanEval & HumanEval-ablation JSONL files where run_code() mapped AssertionError -> RE instead of WA. Original v1 JSONL/CSV files remain untouched.",
        "files_analyzed": len(summaries),
        "summaries": summaries,
    }
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    fieldnames = [
        "file",
        "total_problems",
        "total_turns",
        "turns_reclassified_RE_to_WA",
        "raw_turn_WA",
        "raw_turn_RE",
        "corrected_turn_WA",
        "corrected_turn_RE",
        "corrected_turn_CE",
        "corrected_turn_TLE",
        "corrected_turn_AC",
        "raw_final_WA",
        "raw_final_RE",
        "corrected_final_WA",
        "corrected_final_RE",
        "corrected_final_CE",
        "corrected_final_TLE",
        "corrected_final_AC",
    ]
    with open(out_csv, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for s in summaries:
            rt = s["raw_v1_turn_counts"]
            ct = s["corrected_turn_counts"]
            rf = s["raw_v1_final_status_counts"]
            cf = s["corrected_final_status_counts"]
            w.writerow(
                {
                    "file": s["file"],
                    "total_problems": s["total_problems"],
                    "total_turns": s["total_turns"],
                    "turns_reclassified_RE_to_WA": s["turns_reclassified_RE_to_WA"],
                    "raw_turn_WA": rt.get("WA", 0),
                    "raw_turn_RE": rt.get("RE", 0),
                    "corrected_turn_WA": ct.get("WA", 0),
                    "corrected_turn_RE": ct.get("RE", 0),
                    "corrected_turn_CE": ct.get("CE", 0),
                    "corrected_turn_TLE": ct.get("TLE", 0),
                    "corrected_turn_AC": ct.get("AC", 0),
                    "raw_final_WA": rf.get("WA", 0),
                    "raw_final_RE": rf.get("RE", 0),
                    "corrected_final_WA": cf.get("WA", 0),
                    "corrected_final_RE": cf.get("RE", 0),
                    "corrected_final_CE": cf.get("CE", 0),
                    "corrected_final_TLE": cf.get("TLE", 0),
                    "corrected_final_AC": cf.get("AC", 0),
                }
            )
    print(f"Wrote {out_json} and {out_csv} across {len(summaries)} v1 HumanEval JSONL files.")


if __name__ == "__main__":
    main()
