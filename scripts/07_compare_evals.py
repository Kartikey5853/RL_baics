"""Step 5: Compare before-RL vs after-RL EvalPlus reports (gains, regressions, taxonomy)."""

import argparse
import json
import os
from collections import Counter

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _load_report(path: str) -> dict[str, dict]:
    with open(path, encoding="utf-8") as fh:
        rows = [json.loads(line) for line in fh if line.strip()]
    return {row["task_id"]: row for row in rows}


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare baseline vs post-RL EvalPlus reports.")
    parser.add_argument(
        "--before",
        default=os.path.join(ROOT_DIR, "outputs", "baseline_humaneval_report.jsonl"),
    )
    parser.add_argument(
        "--after",
        default=os.path.join(ROOT_DIR, "outputs", "grpo_shaped_humaneval_report.jsonl"),
    )
    args = parser.parse_args()

    before = _load_report(args.before)
    after = _load_report(args.after)
    shared_ids = [tid for tid in before if tid in after]
    n = len(shared_ids)
    if n == 0:
        raise SystemExit("No overlapping task_ids between before and after reports.")

    b_base = sum(1 for tid in shared_ids if before[tid]["base_passed"])
    a_base = sum(1 for tid in shared_ids if after[tid]["base_passed"])
    b_plus = sum(1 for tid in shared_ids if before[tid]["plus_passed"])
    a_plus = sum(1 for tid in shared_ids if after[tid]["plus_passed"])

    b_tok = sum(before[tid]["gen_tokens"] for tid in shared_ids) / n
    a_tok = sum(after[tid]["gen_tokens"] for tid in shared_ids) / n

    gained = []
    regressed = []
    for tid in shared_ids:
        bp = before[tid]["plus_passed"]
        ap = after[tid]["plus_passed"]
        if not bp and ap:
            gained.append((tid, before[tid]["entry_point"], before[tid]["category"]))
        elif bp and not ap:
            regressed.append((tid, after[tid]["entry_point"], after[tid]["category"]))

    print("=== Before vs After RL Comparison ===")
    print(f"Tasks compared: {n}")
    print(f"Base pass@1   : {b_base}/{n} ({100*b_base/n:.1f}%) -> {a_base}/{n} ({100*a_base/n:.1f}%)  [delta: {a_base - b_base:+d}]")
    print(f"Plus pass@1   : {b_plus}/{n} ({100*b_plus/n:.1f}%) -> {a_plus}/{n} ({100*a_plus/n:.1f}%)  [delta: {a_plus - b_plus:+d}]")
    print(f"Avg gen tokens: {b_tok:.1f} -> {a_tok:.1f}")

    print(f"\nFlips (Plus): +{len(gained)} gained (FAIL->PASS), -{len(regressed)} regressed (PASS->FAIL)")
    if gained:
        print("  Gained:")
        for tid, ep, old_cat in gained:
            print(f"    + {tid} ({ep}) [was: {old_cat}]")
    if regressed:
        print("  Regressed:")
        for tid, ep, new_cat in regressed:
            print(f"    - {tid} ({ep}) [now: {new_cat}]")

    b_cats = Counter(before[tid]["category"] for tid in shared_ids)
    a_cats = Counter(after[tid]["category"] for tid in shared_ids)
    all_cats = sorted(set(b_cats) | set(a_cats))
    print("\nFailure Taxonomy Shift:")
    for cat in all_cats:
        print(f"  {cat:<34} {b_cats[cat]:>3} -> {a_cats[cat]:>3} ({a_cats[cat] - b_cats[cat]:+d})")


if __name__ == "__main__":
    main()
