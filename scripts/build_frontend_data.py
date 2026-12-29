"""Build and verify `frontend/generated/curriculum.js` from real repo files and specs.

Ensures 100% verbatim alignment with the actual Python harness scripts in this repo
and enforces full line-by-line annotation coverage across every non-blank line.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from typing import Any

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SPECS_DIR = os.path.join(ROOT_DIR, "frontend", "specs")
OUT_PATH = os.path.join(ROOT_DIR, "frontend", "generated", "curriculum.js")


def load_source_lines(rel_path: str) -> list[str]:
    abs_path = os.path.join(ROOT_DIR, rel_path)
    if not os.path.isfile(abs_path):
        raise FileNotFoundError(f"Spec references missing source file: {rel_path}")
    with open(abs_path, "r", encoding="utf-8") as fh:
        return fh.read().splitlines()


def pick_narrowest_annotation(
    annotations: list[dict[str, Any]],
    file_path: str,
    line_no: int,
) -> tuple[int, dict[str, Any]] | None:
    matches: list[tuple[int, int, dict[str, Any]]] = []
    for idx, ann in enumerate(annotations):
        if ann["filePath"] != file_path:
            continue
        if ann["startLine"] <= line_no <= ann["endLine"]:
            span = ann["endLine"] - ann["startLine"] + 1
            matches.append((span, idx, ann))
    if not matches:
        return None
    matches.sort(key=lambda item: (item[0], item[1]))
    _, idx, ann = matches[0]
    return idx, ann


def build_curriculum() -> dict[str, Any]:
    spec_paths = sorted(glob.glob(os.path.join(SPECS_DIR, "*.json")))
    if not spec_paths:
        raise FileNotFoundError(f"No spec JSON files found in {SPECS_DIR}")

    file_cache: dict[str, list[str]] = {}
    lessons_out: list[dict[str, Any]] = []
    uncovered_errors: list[str] = []
    annotation_count = 0
    line_count = 0

    for spec_path in spec_paths:
        with open(spec_path, "r", encoding="utf-8") as fh:
            spec = json.load(fh)
        for lesson in spec.get("lessons", []):
            anns = lesson["annotations"]
            ann_map: dict[str, dict[str, Any]] = {}
            for idx, ann in enumerate(anns):
                key = f"{lesson['id']}__ann_{idx}"
                ann_map[key] = {
                    "id": key,
                    "filePath": ann["filePath"],
                    "startLine": ann["startLine"],
                    "endLine": ann["endLine"],
                    "title": ann["title"],
                    "category": ann["category"],
                    "importance": ann["importance"],
                    "inlineHint": ann["inlineHint"],
                    "what": ann["what"],
                    "why": ann["why"],
                    "breaksIf": ann["breaksIf"],
                    "interviewTip": ann.get("interviewTip"),
                    "nextFocus": ann.get("nextFocus"),
                }
                annotation_count += 1

            sections_out: list[dict[str, Any]] = []
            for sec in lesson["sections"]:
                fpath = sec["filePath"]
                if fpath not in file_cache:
                    file_cache[fpath] = load_source_lines(fpath)
                src_lines = file_cache[fpath]
                s_line = sec["startLine"]
                e_line = sec["endLine"]
                if s_line < 1 or e_line > len(src_lines) or s_line > e_line:
                    raise ValueError(
                        f"Invalid line range {s_line}..{e_line} for {fpath} "
                        f"(file has {len(src_lines)} lines)"
                    )

                code_lines: list[dict[str, Any]] = []
                last_ann_key: str | None = None
                for ln in range(s_line, e_line + 1):
                    text = src_lines[ln - 1]
                    hit = pick_narrowest_annotation(anns, fpath, ln)
                    if hit is not None:
                        ann_idx, _ = hit
                        ann_key = f"{lesson['id']}__ann_{ann_idx}"
                        last_ann_key = ann_key
                    elif not text.strip() and last_ann_key is not None:
                        # Blank separator lines inside a covered section stay navigable
                        # without forcing noise annotations on empty whitespace.
                        ann_key = last_ann_key
                    else:
                        ann_key = ""
                        uncovered_errors.append(
                            f"{lesson['id']} -> {fpath}:{ln} ({text.strip()[:50]})"
                        )
                    code_lines.append(
                        {
                            "lineNo": ln,
                            "text": text,
                            "annotationKey": ann_key,
                        }
                    )
                    line_count += 1

                sections_out.append(
                    {
                        "id": sec["id"],
                        "title": sec["title"],
                        "filePath": fpath,
                        "startLine": s_line,
                        "endLine": e_line,
                        "lines": code_lines,
                    }
                )

            lessons_out.append(
                {
                    "id": lesson["id"],
                    "stage": lesson["stage"],
                    "stageLabel": lesson["stageLabel"],
                    "flowArtifactOut": lesson["flowArtifactOut"],
                    "title": lesson["title"],
                    "subtitle": lesson["subtitle"],
                    "primaryFile": lesson["primaryFile"],
                    "whyItMatters": lesson["whyItMatters"],
                    "flowIn": lesson["flowIn"],
                    "flowOut": lesson["flowOut"],
                    "sections": sections_out,
                    "walkOrder": lesson.get("walkOrder", []),
                    "annotations": ann_map,
                }
            )

    if uncovered_errors:
        sample = "\n  ".join(uncovered_errors[:20])
        raise ValueError(
            f"Found {len(uncovered_errors)} uncovered code lines:\n  {sample}"
        )

    lessons_out.sort(key=lambda item: (item["stage"], item["id"]))
    return {
        "meta": {
            "repo": "Kartikey5853/RL_baics",
            "lessonCount": len(lessons_out),
            "annotationCount": annotation_count,
            "lineCount": line_count,
        },
        "lessons": lessons_out,
    }


def render_js(payload: dict[str, Any]) -> str:
    body = json.dumps(payload, indent=2, ensure_ascii=False)
    return (
        "// Auto-generated by scripts/build_frontend_data.py from real repo Python files.\n"
        "// Do not hand-edit; run `python scripts/build_frontend_data.py` after spec or Python updates.\n"
        f"window.RL_CURRICULUM = {body};\n"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Build or verify frontend curriculum JS.")
    parser.add_argument("--check", action="store_true", help="Verify generated output matches disk without writing.")
    args = parser.parse_args()

    payload = build_curriculum()
    rendered = render_js(payload)

    if args.check:
        if not os.path.exists(OUT_PATH):
            raise SystemExit(f"Missing generated file: {OUT_PATH}")
        with open(OUT_PATH, "r", encoding="utf-8") as fh:
            current = fh.read()
        if current != rendered:
            raise SystemExit("frontend/generated/curriculum.js is out of sync. Run scripts/build_frontend_data.py.")
        print(
            f"Curriculum verified: {payload['meta']['lessonCount']} lessons, "
            f"{payload['meta']['annotationCount']} annotations, {payload['meta']['lineCount']} lines."
        )
        return

    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    with open(OUT_PATH, "w", encoding="utf-8") as fh:
        fh.write(rendered)
    print(
        f"Generated {OUT_PATH}: {payload['meta']['lessonCount']} lessons, "
        f"{payload['meta']['annotationCount']} annotations, {payload['meta']['lineCount']} lines."
    )


if __name__ == "__main__":
    main()
