"""Generate a 3-panel Matplotlib summary chart from baseline, post-RL, and GRPO logs."""

import argparse
import json
import os
from collections import Counter

import matplotlib.pyplot as plt

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _load_jsonl(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def _rolling_mean(vals: list[float], window: int = 7) -> list[float]:
    out = []
    for i in range(len(vals)):
        lo = max(0, i - window + 1)
        chunk = vals[lo : i + 1]
        out.append(sum(chunk) / len(chunk))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot HumanEval+ before/after RL and GRPO curve.")
    parser.add_argument(
        "--before",
        default=os.path.join(ROOT_DIR, "outputs", "baseline_humaneval_report.jsonl"),
    )
    parser.add_argument(
        "--after",
        default=os.path.join(ROOT_DIR, "outputs", "grpo_shaped_humaneval_report.jsonl"),
    )
    parser.add_argument(
        "--metrics",
        default=os.path.join(ROOT_DIR, "outputs", "grpo_shaped_metrics.jsonl"),
    )
    parser.add_argument(
        "--out",
        default=os.path.join(ROOT_DIR, "outputs", "grpo_eval_summary.png"),
    )
    parser.add_argument("--after-label", default="After GRPO (shaped)")
    args = parser.parse_args()

    before_rows = _load_jsonl(args.before)
    after_rows = _load_jsonl(args.after)
    metric_rows = [r for r in _load_jsonl(args.metrics) if "reward" in r]

    n = len(before_rows)
    b_base = sum(1 for r in before_rows if r["base_passed"])
    b_plus = sum(1 for r in before_rows if r["plus_passed"])
    a_base = sum(1 for r in after_rows if r["base_passed"])
    a_plus = sum(1 for r in after_rows if r["plus_passed"])

    b_base_pct, b_plus_pct = 100.0 * b_base / n, 100.0 * b_plus / n
    a_base_pct, a_plus_pct = 100.0 * a_base / n, 100.0 * a_plus / n

    plt.style.use("seaborn-v0_8-whitegrid")
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.2), dpi=200)
    fig.suptitle(
        "Qwen2.5-Coder-1.5B-Instruct (4-bit QLoRA GRPO) — HumanEval+ Evaluation Summary\n"
        f"Current pass@1: Base {a_base}/{n} ({a_base_pct:.1f}%)  |  Plus {a_plus}/{n} ({a_plus_pct:.1f}%)  |  "
        "Train: 89 Goldilocks KodCode tasks (88 steps, RTX 3050 6GB)",
        fontsize=12,
        fontweight="bold",
        y=1.02,
    )

    # Panel 1: Grouped pass@1 comparison
    ax1 = axes[0]
    labels = ["Base pass@1", "Plus pass@1"]
    before_vals = [b_base_pct, b_plus_pct]
    after_vals = [a_base_pct, a_plus_pct]
    before_counts = [b_base, b_plus]
    after_counts = [a_base, a_plus]
    x = [0, 1]
    width = 0.34

    bars_b = ax1.bar([i - width / 2 for i in x], before_vals, width, label="Before RL", color="#94a3b8")
    bars_a = ax1.bar([i + width / 2 for i in x], after_vals, width, label=args.after_label, color="#10b981")

    for bar, pct, cnt in zip(bars_b, before_vals, before_counts):
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 1.5,
            f"{pct:.1f}%\n({cnt}/{n})",
            ha="center",
            va="bottom",
            fontsize=9,
        )
    for bar, pct, cnt, b_pct in zip(bars_a, after_vals, after_counts, before_vals):
        delta = pct - b_pct
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 1.5,
            f"{pct:.1f}%\n({cnt}/{n}, {delta:+.1f}%)",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
            color="#047857",
        )

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=10, fontweight="bold")
    ax1.set_ylim(0, 88)
    ax1.set_ylabel("pass@1 (%)", fontsize=10)
    ax1.set_title("HumanEval+ Benchmark Shift", fontsize=11, fontweight="bold")
    ax1.legend(loc="lower right", frameon=True)

    # Panel 2: Failure taxonomy shift
    ax2 = axes[1]
    b_cats = Counter(r["category"] for r in before_rows)
    a_cats = Counter(r["category"] for r in after_rows)
    cat_keys = [
        ("passed_plus", "Passed Plus"),
        ("failed_base (fail)", "Failed Base"),
        ("failed_plus_edge_case (fail)", "Failed Plus Edge"),
        ("syntax_error", "Syntax Error"),
        ("truncated_at_max_tokens", "Truncated"),
    ]
    y_pos = list(range(len(cat_keys)))
    h = 0.36
    b_cat_vals = [b_cats[k] for k, _ in cat_keys]
    a_cat_vals = [a_cats[k] for k, _ in cat_keys]

    ax2.barh([y + h / 2 for y in y_pos], b_cat_vals, h, label="Before RL", color="#94a3b8")
    ax2.barh([y - h / 2 for y in y_pos], a_cat_vals, h, label=args.after_label, color="#0ea5e9")
    for y, bv, av in zip(y_pos, b_cat_vals, a_cat_vals):
        ax2.text(bv + 1.5, y + h / 2, str(bv), va="center", fontsize=9)
        ax2.text(av + 1.5, y - h / 2, f"{av} ({av - bv:+d})", va="center", fontsize=9, fontweight="bold")

    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([lbl for _, lbl in cat_keys], fontsize=9)
    ax2.invert_yaxis()
    ax2.set_xlim(0, max(b_cat_vals + a_cat_vals) + 22)
    ax2.set_xlabel("Number of Tasks", fontsize=10)
    ax2.set_title("Failure Taxonomy Shift", fontsize=11, fontweight="bold")
    ax2.legend(loc="lower right", frameon=True)

    # Panel 3: GRPO training reward & exact pass rate curve
    ax3 = axes[2]
    steps = [r["step"] for r in metric_rows]
    rewards = [r["reward"] for r in metric_rows]
    pass_rates = [r["gym/exact_pass_rate"] for r in metric_rows]

    ax3.plot(steps, rewards, alpha=0.25, color="#6366f1", linewidth=1)
    ax3.plot(steps, _rolling_mean(rewards, 7), color="#4f46e5", linewidth=2, label="Shaped Reward (MA-7)")
    ax3.plot(steps, pass_rates, alpha=0.25, color="#10b981", linewidth=1)
    ax3.plot(steps, _rolling_mean(pass_rates, 7), color="#059669", linewidth=2, label="Exact Pass Rate (MA-7)")

    ax3.set_ylim(0, 1.08)
    ax3.set_xlabel("GRPO Optimizer Step", fontsize=10)
    ax3.set_ylabel("Score / Rate", fontsize=10)
    ax3.set_title("On-Policy Training Dynamics", fontsize=11, fontweight="bold")
    ax3.legend(loc="lower right", frameon=True, fontsize=8.5)

    plt.tight_layout()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    plt.savefig(args.out, dpi=200, bbox_inches="tight")
    print(f"Saved Matplotlib summary chart to: {args.out}")


if __name__ == "__main__":
    main()
