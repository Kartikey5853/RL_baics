"""Format failing baseline predictions into readable Markdown and indented JSON."""

import argparse
import json
import os
from collections import defaultdict

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main() -> None:
    parser = argparse.ArgumentParser(description="Format failing EvalPlus report rows for inspection.")
    parser.add_argument(
        "--input",
        default=os.path.join(ROOT_DIR, "outputs", "baseline_humaneval_report.jsonl"),
    )
    args = parser.parse_args()

    with open(args.input, encoding="utf-8") as fh:
        rows = [json.loads(line) for line in fh if line.strip()]

    failures = [r for r in rows if not r["plus_passed"]]
    stem = os.path.splitext(args.input)[0]
    pretty_json_path = f"{stem}_failures_pretty.json"
    markdown_path = f"{stem}_failures.md"

    with open(pretty_json_path, "w", encoding="utf-8") as fh:
        json.dump(failures, fh, indent=2, ensure_ascii=False)

    grouped: dict[str, list[dict]] = defaultdict(list)
    for row in failures:
        grouped[row["category"]].append(row)

    md_lines = [
        "# Baseline Failure Inspection Report",
        "",
        f"- Total tasks: **{len(rows)}**",
        f"- Passed Plus: **{len(rows) - len(failures)}** ({100 * (len(rows) - len(failures)) / max(1, len(rows)):.1f}%)",
        f"- Failed tasks shown below: **{len(failures)}**",
        "",
    ]

    for category, items in sorted(grouped.items(), key=lambda kv: -len(kv[1])):
        md_lines.append(f"## {category} ({len(items)})")
        md_lines.append("")
        for item in items:
            md_lines.extend(
                [
                    f"### {item['task_id']} — `{item['entry_point']}`",
                    (
                        f"- Base: `{item['base_status']}` | Plus: `{item['plus_status']}` | "
                        f"Prep: `{item['prep_status']}` | Tokens: `{item['gen_tokens']}` "
                        f"(truncated={item['hit_token_limit']})"
                    ),
                    "",
                    "**Extracted Solution:**",
                    "```python",
                    item["solution"].rstrip(),
                    "```",
                    "",
                ]
            )
            if item["raw_completion"].strip() != f"```python\n{item['solution'].strip()}\n```":
                md_lines.extend(
                    [
                        "<details><summary>Raw Model Completion</summary>",
                        "",
                        "```text",
                        item["raw_completion"].rstrip(),
                        "```",
                        "",
                        "</details>",
                        "",
                    ]
                )

    with open(markdown_path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(md_lines))

    print(f"Found {len(failures)}/{len(rows)} failing tasks:")
    for category, items in sorted(grouped.items(), key=lambda kv: -len(kv[1])):
        ids = ", ".join(x["task_id"].replace("HumanEval/", "#") for x in items[:10])
        suffix = "..." if len(items) > 10 else ""
        print(f"  {category:<34} {len(items):>2}  [{ids}{suffix}]")
    print(f"\nReadable Markdown report : {markdown_path}")
    print(f"Indented JSON failures   : {pretty_json_path}")


if __name__ == "__main__":
    main()
