"""Step 3a: Inspect KodCode/KodCode-Light-RL-10K schema, metadata, and test format."""

from collections import Counter
from datasets import load_dataset


def main() -> None:
    ds = load_dataset("KodCode/KodCode-Light-RL-10K", split="train")
    print(f"Total rows: {len(ds)}")
    print(f"Columns: {ds.column_names}")
    print(f"Features: {ds.features}\n")

    for col in ds.column_names:
        sample_vals = ds[:200][col]
        if all(isinstance(v, str) and len(v) < 60 for v in sample_vals if v is not None):
            counts = Counter(ds[col])
            print(f"Column '{col}' top values: {counts.most_common(12)}")

    for i in range(3):
        print(f"\n{'=' * 60}\nROW {i}\n{'=' * 60}")
        for col, val in ds[i].items():
            text = str(val)
            preview = text if len(text) <= 600 else text[:600] + "\n... [truncated]"
            print(f"[{col}] ({type(val).__name__}, len={len(text)}):\n{preview}\n")


if __name__ == "__main__":
    main()
