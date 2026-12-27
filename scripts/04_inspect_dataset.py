"""Inspect KodCode/KodCode-Light-RL-10K schema, summary stats, head rows, and HumanEval+ overlap."""

import json
import os
from collections import Counter

from datasets import load_dataset
from evalplus.data import get_human_eval_plus

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASET_ID = "KodCode/KodCode-Light-RL-10K"


def _extract_func_names(row: dict) -> list[str]:
    info = row.get("test_info")
    if isinstance(info, str):
        try:
            info = json.loads(info)
        except json.JSONDecodeError:
            return []
    if isinstance(info, dict):
        info = [info]
    if isinstance(info, list):
        return [str(item.get("function_name", "")).strip() for item in info if isinstance(item, dict)]
    return []


def main() -> None:
    print(f"Loading {DATASET_ID}...")
    ds = load_dataset(DATASET_ID, split="train")

    print("\n=== Dataset Info ===")
    print(f"Rows: {len(ds)}")
    print("Columns & types:")
    for col, feat in ds.features.items():
        print(f"  - {col:<24} {feat}")

    print("\n=== Categorical Summary ===")
    for candidate in ("subset", "style", "g_difficulty", "difficulty", "source"):
        if candidate in ds.column_names:
            counts = Counter(str(x) for x in ds[candidate])
            print(f"\n[{candidate}] (unique={len(counts)}):")
            for val, cnt in counts.most_common(15):
                print(f"  {val:<32} {cnt:>5} ({100.0 * cnt / len(ds):.1f}%)")

    # Quick decontamination preview against HumanEval+ entry_point names.
    he_problems = get_human_eval_plus()
    he_entry_points = {p["entry_point"] for p in he_problems.values()}
    overlap_count = 0
    for row in ds:
        names = set(_extract_func_names(row))
        if names & he_entry_points:
            overlap_count += 1
    print(f"\n=== Preliminary Overlap Check ===")
    print(f"Rows sharing an entry_point name with HumanEval+: {overlap_count}/{len(ds)}")

    print("\n=== Head (First 2 Rows) ===")
    preview_lines = ["# KodCode-Light-RL-10K Preview", "", f"Total rows: **{len(ds)}**", ""]
    for idx in range(min(2, len(ds))):
        row = ds[idx]
        print(f"\n--- Row {idx} ---")
        preview_lines.append(f"## Row {idx}")
        for key, val in row.items():
            text = json.dumps(val, indent=2, ensure_ascii=False) if isinstance(val, (dict, list)) else str(val)
            short = text if len(text) <= 500 else text[:500] + "\n... [truncated]"
            print(f"{key}:\n{short}\n")
            preview_lines.extend([f"### `{key}`", "```text", text[:2000], "```", ""])

    os.makedirs(os.path.join(ROOT_DIR, "outputs"), exist_ok=True)
    preview_path = os.path.join(ROOT_DIR, "outputs", "kodcode_sample_preview.md")
    with open(preview_path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(preview_lines))
    print(f"Saved full 2-row preview to: {preview_path}")


if __name__ == "__main__":
    main()
