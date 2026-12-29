"""Step 10: Disk-safe local Docker grader for SWE-bench predictions (`Markus`).

Wraps `python -m swebench.harness.run_evaluation` in small batches using
`--cache_level none --clean True --max_workers 1` (or `--modal` if requested),
monitors free root disk space before every batch so `/` never fills up, and writes
a clean consolidated resolution + failure summary report.
"""

from __future__ import annotations

import argparse
import glob
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import time
from collections import Counter
from typing import Any

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_PREDS = os.path.join(ROOT_DIR, "outputs", "swebench_7b_predictions.jsonl")
DEFAULT_DATASET = "princeton-nlp/SWE-bench_Verified"
DEFAULT_REPORT_DIR = os.path.join(ROOT_DIR, "outputs", "swebench_eval_reports")


def free_gb(path: str = "/") -> float:
    return shutil.disk_usage(path).free / (1024**3)


def prune_docker() -> None:
    subprocess.run(["docker", "container", "prune", "-f"], capture_output=True, check=False)
    subprocess.run(["docker", "image", "prune", "-af"], capture_output=True, check=False)


def load_predictions(path: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def find_batch_report(report_dir: str, run_id: str, model_name: str) -> dict[str, Any] | None:
    """Locate the JSON summary emitted by `swebench.harness.run_evaluation`."""
    candidates = glob.glob(os.path.join(report_dir, f"*{run_id}*.json"))
    if not candidates:
        candidates = glob.glob(os.path.join(ROOT_DIR, f"{model_name}.{run_id}.json"))
    if not candidates:
        candidates = glob.glob(os.path.join(ROOT_DIR, f"*{run_id}*.json"))
    if not candidates:
        return None
    candidates.sort(key=os.path.getmtime, reverse=True)
    with open(candidates[0], "r", encoding="utf-8") as fh:
        return json.load(fh)


def main() -> None:
    parser = argparse.ArgumentParser(description="Disk-safe batched SWE-bench Docker evaluator.")
    parser.add_argument("--predictions", default=DEFAULT_PREDS)
    parser.add_argument("--dataset", default=DEFAULT_DATASET)
    parser.add_argument("--split", default="test")
    parser.add_argument("--report-dir", default=DEFAULT_REPORT_DIR)
    parser.add_argument("--run-id", default="qwen7b_swe_local")
    parser.add_argument("--batch-size", type=int, default=5, help="Instances per batch before pruning")
    parser.add_argument("--max-workers", type=int, default=1)
    parser.add_argument("--cache-level", choices=["none", "base", "env", "instance"], default="none")
    parser.add_argument("--min-free-gb", type=float, default=14.0, help="Abort safely if disk free drops below this")
    parser.add_argument("--limit", type=int, default=0, help="Evaluate only first N predictions (0 = all)")
    parser.add_argument("--smoke", action="store_true", help="Shortcut for --limit 5")
    parser.add_argument("--no-prune", action="store_true", help="Skip automatic `docker image prune -af`")
    parser.add_argument("--modal", action="store_true", help="Run grading remotely on Modal instead of local Docker")
    args = parser.parse_args()

    if args.smoke:
        args.limit = 5

    if importlib.util.find_spec("swebench") is None:
        raise ModuleNotFoundError("`swebench` is not installed in this environment. Run: pip install swebench")

    if not os.path.exists(args.predictions):
        raise FileNotFoundError(f"Predictions file not found: {args.predictions}")

    preds = load_predictions(args.predictions)
    if args.limit > 0:
        preds = preds[: args.limit]
    if not preds:
        raise ValueError("Predictions file is empty.")

    os.makedirs(args.report_dir, exist_ok=True)
    non_empty = [p for p in preds if (p.get("model_patch") or "").strip()]
    empty_ids = [p["instance_id"] for p in preds if not (p.get("model_patch") or "").strip()]
    print(f"Loaded {len(preds)} predictions ({len(non_empty)} non-empty patches, {len(empty_ids)} empty patches).")
    print(f"Initial free disk on /: {free_gb('/'):.1f} GiB")

    resolved_ids: list[str] = []
    completed_ids: list[str] = []
    unresolved_ids: list[str] = []
    error_ids: list[str] = []

    if not non_empty:
        print("All patches are empty — nothing to run inside Docker.")
        return

    model_name = non_empty[0].get("model_name_or_path", "model")
    batches = [non_empty[i : i + args.batch_size] for i in range(0, len(non_empty), args.batch_size)]
    t0 = time.time()

    for b_idx, batch in enumerate(batches, start=1):
        avail = free_gb("/")
        if not args.modal and avail < args.min_free_gb:
            print(f"[Guardrail] Free disk {avail:.1f} GiB < {args.min_free_gb:.1f} GiB — pruning Docker...")
            prune_docker()
            avail = free_gb("/")
            if avail < args.min_free_gb:
                raise RuntimeError(
                    f"Aborted safely before batch {b_idx}: only {avail:.1f} GiB free on / "
                    f"(min required {args.min_free_gb:.1f} GiB)."
                )

        batch_ids = [p["instance_id"] for p in batch]
        batch_run_id = f"{args.run_id}_b{b_idx}"
        print(f"\n=== Batch {b_idx}/{len(batches)} ({len(batch_ids)} instances) | free={avail:.1f} GiB ===")

        cmd = [
            sys.executable,
            "-m",
            "swebench.harness.run_evaluation",
            "--dataset_name", args.dataset,
            "--split", args.split,
            "--predictions_path", os.path.abspath(args.predictions),
            "--instance_ids", *batch_ids,
            "--max_workers", str(args.max_workers),
            "--run_id", batch_run_id,
            "--report_dir", os.path.abspath(args.report_dir),
        ]
        if args.modal:
            cmd.extend(["--modal", "true"])
        else:
            cmd.extend(["--cache_level", args.cache_level, "--clean", "True"])

        proc = subprocess.run(cmd, cwd=ROOT_DIR, check=False)
        report = find_batch_report(args.report_dir, batch_run_id, model_name)
        if report:
            resolved_ids.extend(report.get("resolved_ids", []))
            completed_ids.extend(report.get("completed_ids", []))
            unresolved_ids.extend(report.get("unresolved_ids", []))
            error_ids.extend(report.get("error_ids", []))
            print(
                f"Batch {b_idx} summary: resolved={len(report.get('resolved_ids', []))}/{len(batch_ids)} | "
                f"unresolved={len(report.get('unresolved_ids', []))} | errors={len(report.get('error_ids', []))}"
            )
        elif proc.returncode != 0:
            print(f"[Warn] Batch {b_idx} exited with code {proc.returncode} and no report JSON found.")
            error_ids.extend(batch_ids)

        if not args.modal and not args.no_prune:
            prune_docker()
            print(f"Post-batch free disk on /: {free_gb('/'):.1f} GiB")

    total = len(preds)
    resolved_set = sorted(set(resolved_ids))
    summary = {
        "dataset": args.dataset,
        "predictions_path": args.predictions,
        "total_evaluated": total,
        "non_empty_patches": len(non_empty),
        "empty_patches": len(empty_ids),
        "resolved_count": len(resolved_set),
        "resolve_rate_pct": round(100.0 * len(resolved_set) / max(1, total), 2),
        "resolved_ids": resolved_set,
        "unresolved_ids": sorted(set(unresolved_ids)),
        "error_ids": sorted(set(error_ids)),
        "empty_patch_ids": empty_ids,
        "elapsed_s": round(time.time() - t0, 1),
    }

    summary_path = os.path.join(args.report_dir, f"{args.run_id}_summary.json")
    with open(summary_path, "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)

    print("\n=== Final SWE-bench Evaluation Summary ===")
    print(f"Evaluated : {total} tasks ({len(non_empty)} patched, {len(empty_ids)} empty)")
    print(f"Resolved  : {len(resolved_set)}/{total} ({summary['resolve_rate_pct']}%)")
    if resolved_set:
        print(f"Passed IDs: {resolved_set}")
    print(f"Elapsed   : {summary['elapsed_s']}s | Free disk: {free_gb('/'):.1f} GiB")
    print(f"Summary   : {summary_path}")


if __name__ == "__main__":
    main()
