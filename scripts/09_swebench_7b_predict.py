"""Step 9: Non-oracle Qwen 7B SWE-bench prediction generator (BM25 + 2-turn SEARCH/REPLACE).

Runs entirely without Docker by checking out each SWE-bench task repo at `base_commit`,
localizing candidate files via pure-Python BM25 + Turn 1 model selection, generating exact
SEARCH/REPLACE edits in Turn 2 (with 1 automatic syntax/match self-repair turn), and
capturing a guaranteed-valid `git diff` into `predictions.jsonl`.

Strictly non-oracle: `patch`, `test_patch`, `FAIL_TO_PASS`, and `hints_text` are never read.
"""

from __future__ import annotations

import argparse
import ast
import json
import math
import os
import re
import subprocess
import sys
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Any

import torch
from datasets import load_dataset
from peft import PeftModel
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_MODEL = "Qwen/Qwen2.5-Coder-7B-Instruct"
DEFAULT_DATASET = "princeton-nlp/SWE-bench_Verified"
DEFAULT_OUTPUT = os.path.join(ROOT_DIR, "outputs", "swebench_7b_predictions.jsonl")

SKIP_DIRS = {
    ".git",
    "__pycache__",
    ".pytest_cache",
    ".tox",
    ".venv",
    "venv",
    "node_modules",
    "build",
    "dist",
    ".eggs",
    "docs",
    "doc",
}
STOPWORDS = {
    "the", "and", "for", "that", "this", "with", "from", "are", "was", "were",
    "have", "has", "had", "not", "but", "when", "what", "which", "will", "would",
    "should", "could", "there", "their", "into", "about", "after", "before",
    "using", "used", "use", "can", "also", "does", "did", "error", "issue",
    "bug", "none", "true", "false", "self", "return", "def", "class", "import",
}

FILE_HINT_RE = re.compile(
    r"^(?:#{1,4}\s*)?(?:\*\*)?(?:FILE\s*:)\s*`?([A-Za-z0-9_./-]+\.[A-Za-z0-9_]+)`?(?:\*\*)?\s*$"
)
INLINE_PATH_RE = re.compile(r"^`?([A-Za-z0-9_.-]+(?:/[A-Za-z0-9_.-]+)+\.py)`?:?\s*$")


@dataclass
class EditBlock:
    file_path: str
    search: str
    replace: str


def tokenize_code(text: str) -> list[str]:
    """Tokenize identifiers, CamelCase subwords, and paths for lightweight BM25."""
    raw = re.findall(r"[A-Za-z_][A-Za-z0-9_]{1,}", text)
    tokens: list[str] = []
    for tok in raw:
        low = tok.lower()
        if low not in STOPWORDS and len(low) >= 2:
            tokens.append(low)
        parts = re.findall(r"[A-Z]?[a-z]+|[A-Z]+(?=[A-Z]|$)|[0-9]+", tok)
        if len(parts) > 1:
            for p in parts:
                pl = p.lower()
                if pl not in STOPWORDS and len(pl) >= 2:
                    tokens.append(pl)
    return tokens


def extract_query_hints(problem_statement: str) -> tuple[list[str], set[str], list[str]]:
    """Extract query tokens, explicit `.py`/module hints, and symbol names from issue text."""
    py_paths = re.findall(r"[\w./-]+\.py", problem_statement)
    dotted = re.findall(r"[A-Za-z_][\w]*(?:\.[A-Za-z_][\w]*)+", problem_statement)
    explicit_hints = {p.strip("./") for p in py_paths}
    for mod in dotted:
        explicit_hints.add(mod.replace(".", "/") + ".py")
        explicit_hints.add(mod.split(".")[-1])

    symbols = []
    seen_sym: set[str] = set()
    for m in re.findall(r"`([A-Za-z_][A-Za-z0-9_.]*)`|\b([A-Z][a-zA-Z0-9]{2,}|[a-z]+_[a-z0-9_]+)\b", problem_statement):
        sym = (m[0] or m[1]).split(".")[-1]
        if sym and sym.lower() not in STOPWORDS and sym not in seen_sym:
            seen_sym.add(sym)
            symbols.append(sym)

    query_tokens = tokenize_code(problem_statement)
    return query_tokens, explicit_hints, symbols[:25]


def list_repo_python_files(repo_dir: str, max_bytes: int = 250_000) -> list[str]:
    """List non-ignored Python files inside a checked-out repo."""
    files: list[str] = []
    for root, dirs, filenames in os.walk(repo_dir):
        dirs[:] = [d for d in sorted(dirs) if d not in SKIP_DIRS and not d.startswith(".")]
        for fname in sorted(filenames):
            if not fname.endswith(".py"):
                continue
            full = os.path.join(root, fname)
            try:
                if os.path.getsize(full) > max_bytes:
                    continue
            except OSError:
                continue
            rel = os.path.relpath(full, repo_dir).replace("\\", "/")
            files.append(rel)
    return files


def rank_files_bm25(
    repo_dir: str,
    problem_statement: str,
    top_k: int = 12,
    k1: float = 1.5,
    b: float = 0.75,
) -> tuple[list[tuple[str, float]], list[str]]:
    """Rank repository `.py` files by pure-Python BM25 + path/symbol match bonus."""
    rel_files = list_repo_python_files(repo_dir)
    if not rel_files:
        return [], []

    query_tokens, explicit_hints, symbols = extract_query_hints(problem_statement)
    q_counts = Counter(query_tokens)

    docs_tf: list[Counter[str]] = []
    docs_len: list[int] = []
    df: defaultdict[str, int] = defaultdict(int)
    valid_files: list[str] = []

    for rel in rel_files:
        full = os.path.join(repo_dir, rel)
        try:
            with open(full, "r", encoding="utf-8", errors="replace") as fh:
                content = fh.read()
        except OSError:
            continue
        # Weight path terms slightly by repeating path 3x.
        doc_tokens = tokenize_code(rel) * 3 + tokenize_code(content)
        if not doc_tokens:
            continue
        tf = Counter(doc_tokens)
        valid_files.append(rel)
        docs_tf.append(tf)
        docs_len.append(len(doc_tokens))
        for tok in tf:
            if tok in q_counts:
                df[tok] += 1

    n_docs = len(valid_files)
    if n_docs == 0:
        return [], symbols
    avgdl = sum(docs_len) / n_docs

    scored: list[tuple[str, float]] = []
    for rel, tf, dl in zip(valid_files, docs_tf, docs_len):
        score = 0.0
        norm = k1 * (1.0 - b + b * (dl / avgdl))
        for term, qf in q_counts.items():
            freq = tf.get(term, 0)
            if freq == 0:
                continue
            idf = math.log((n_docs - df[term] + 0.5) / (df[term] + 0.5) + 1.0)
            score += idf * ((freq * (k1 + 1.0)) / (freq + norm)) * min(qf, 3)

        # Path / traceback filename boosts.
        rel_low = rel.lower()
        for hint in explicit_hints:
            h_low = hint.lower()
            if h_low in rel_low:
                score += 6.0
        # Penalize test files so core implementation ranks ahead of tests.
        parts = set(rel_low.split("/"))
        if "tests" in parts or "test" in parts or os.path.basename(rel_low).startswith("test_"):
            score *= 0.25
        scored.append((rel, score))

    scored.sort(key=lambda x: x[1], reverse=True)
    return scored[:top_k], symbols


def extract_relevant_windows(
    text: str,
    symbols: list[str],
    max_lines: int = 240,
    context_radius: int = 45,
) -> str:
    """Return full file if short, else imports + context windows around matched symbols."""
    lines = text.splitlines()
    if len(lines) <= max_lines:
        return text

    # Keep top imports / header lines (up to line 30) plus lines matching symbols.
    keep: set[int] = set(range(min(30, len(lines))))
    sym_lows = [s.lower() for s in symbols if len(s) >= 3]

    hit_indices: list[int] = []
    for idx, line in enumerate(lines):
        low = line.lower()
        if any(s in low for s in sym_lows):
            hit_indices.append(idx)

    if not hit_indices:
        # Fallback: include top definitions and head of file.
        for idx, line in enumerate(lines):
            if line.startswith(("def ", "class ")):
                hit_indices.append(idx)
            if len(hit_indices) >= 6:
                break

    for h in hit_indices[:10]:
        start = max(0, h - context_radius)
        end = min(len(lines), h + context_radius)
        keep.update(range(start, end))
        if len(keep) >= max_lines:
            break

    ordered = sorted(keep)[:max_lines]
    out: list[str] = []
    prev = -1
    for idx in ordered:
        if prev != -1 and idx > prev + 1:
            out.append(f"# ... ({idx - prev - 1} lines omitted) ...")
        out.append(lines[idx])
        prev = idx
    if ordered and ordered[-1] < len(lines) - 1:
        out.append(f"# ... ({len(lines) - 1 - ordered[-1]} trailing lines omitted) ...")
    return "\n".join(out)


def parse_search_replace_blocks(response: str, default_files: list[str]) -> list[EditBlock]:
    """Parse `FILE: ...` + `<<<<<<< SEARCH ... ======= ... >>>>>>> REPLACE` blocks cleanly."""
    blocks: list[EditBlock] = []
    lines = response.splitlines()
    current_file = default_files[0] if len(default_files) == 1 else ""
    i = 0
    while i < len(lines):
        stripped = lines[i].strip()
        m_hint = FILE_HINT_RE.match(stripped)
        if m_hint:
            current_file = m_hint.group(1).strip().lstrip("./")
            i += 1
            continue
        m_path = INLINE_PATH_RE.match(stripped)
        if m_path:
            current_file = m_path.group(1).strip().lstrip("./")
            i += 1
            continue

        if stripped.startswith("<<<<<<< SEARCH"):
            search_lines: list[str] = []
            replace_lines: list[str] = []
            i += 1
            while i < len(lines) and lines[i].strip() != "=======":
                search_lines.append(lines[i])
                i += 1
            if i >= len(lines):
                break
            i += 1  # skip =======
            while i < len(lines) and not lines[i].strip().startswith(">>>>>>> REPLACE"):
                replace_lines.append(lines[i])
                i += 1
            if i < len(lines) and current_file:
                blocks.append(
                    EditBlock(
                        file_path=current_file,
                        search="\n".join(search_lines),
                        replace="\n".join(replace_lines),
                    )
                )
        i += 1
    return blocks


def apply_edit_block(content: str, block: EditBlock) -> tuple[str | None, str | None]:
    """Apply one SEARCH/REPLACE block with exact match, then trailing-whitespace fallback."""
    if not block.search.strip():
        return None, f"Empty SEARCH block for {block.file_path}."
    cnt = content.count(block.search)
    if cnt == 1:
        return content.replace(block.search, block.replace, 1), None
    if cnt > 1:
        return None, f"Ambiguous SEARCH block in {block.file_path} ({cnt} matches); include more surrounding context."

    # Line-end whitespace stripped fallback (must still be a unique match).
    src_lines = content.splitlines()
    srch_lines = [ln.rstrip() for ln in block.search.splitlines()]
    if not srch_lines:
        return None, f"Empty SEARCH block for {block.file_path}."
    matches = []
    n = len(srch_lines)
    for i in range(0, len(src_lines) - n + 1):
        window = [src_lines[j].rstrip() for j in range(i, i + n)]
        if window == srch_lines:
            matches.append(i)
    if len(matches) == 1:
        idx = matches[0]
        new_lines = src_lines[:idx] + block.replace.splitlines() + src_lines[idx + n :]
        suffix = "\n" if content.endswith("\n") else ""
        return "\n".join(new_lines) + suffix, None

    return None, (
        f"SEARCH block did not match verbatim in {block.file_path}. "
        f"Ensure exact indentation and lines from the provided source."
    )


def apply_edits_in_repo(repo_dir: str, blocks: list[EditBlock]) -> tuple[bool, str]:
    """Apply parsed SEARCH/REPLACE blocks in-place and validate Python syntax via `ast.parse`."""
    if not blocks:
        return False, "No valid FILE + SEARCH/REPLACE blocks found in output."

    modified: dict[str, str] = {}
    for blk in blocks:
        rel = blk.file_path.strip().lstrip("./")
        full = os.path.join(repo_dir, rel)
        if not os.path.isfile(full):
            return False, f"File does not exist in repo at base_commit: {rel}"
        current = modified.get(rel)
        if current is None:
            with open(full, "r", encoding="utf-8", errors="replace") as fh:
                current = fh.read()
        updated, err = apply_edit_block(current, blk)
        if updated is None:
            return False, err or f"Failed to apply block to {rel}"
        modified[rel] = updated

    for rel, code in modified.items():
        if rel.endswith(".py"):
            try:
                ast.parse(code)
            except SyntaxError as exc:
                return False, f"SyntaxError in {rel} at line {exc.lineno}: {exc.msg}"

    for rel, code in modified.items():
        with open(os.path.join(repo_dir, rel), "w", encoding="utf-8") as fh:
            fh.write(code)
    return True, "ok"


def run_git(repo_dir: str, args: list[str], check: bool = True) -> str:
    res = subprocess.run(
        ["git", "-C", repo_dir, *args],
        capture_output=True,
        text=True,
        check=check,
    )
    return res.stdout


def ensure_repo_checkout(repo: str, base_commit: str, repos_cache_dir: str) -> str:
    """Clone `owner/repo` once if needed, then reset cleanly to `base_commit`."""
    slug = repo.replace("/", "__")
    repo_dir = os.path.join(repos_cache_dir, slug)
    if not os.path.isdir(os.path.join(repo_dir, ".git")):
        os.makedirs(repos_cache_dir, exist_ok=True)
        url = f"https://github.com/{repo}.git"
        subprocess.run(["git", "clone", "--quiet", url, repo_dir], check=True)
    run_git(repo_dir, ["reset", "--hard", "HEAD"])
    run_git(repo_dir, ["clean", "-fdq"])
    run_git(repo_dir, ["checkout", "--quiet", "--force", base_commit])
    return repo_dir


def reset_repo_clean(repo_dir: str) -> None:
    run_git(repo_dir, ["reset", "--hard", "HEAD"], check=False)
    run_git(repo_dir, ["clean", "-fdq"], check=False)


def build_localization_prompt(problem: str, candidates: list[tuple[str, float]], repo_dir: str, symbols: list[str]) -> str:
    lines = [
        "You are an expert Python software engineer solving a GitHub issue.",
        "First, select up to 3 files from the candidate list below that you need to inspect to fix the bug.",
        'Respond ONLY with JSON: {"files": ["path/to/file.py", ...], "symbols": ["optional_symbol"]}',
        "",
        "### GitHub Issue",
        problem[:4000],
        "",
        "### Top Candidate Repository Files (BM25 Ranked)",
    ]
    sym_lows = [s.lower() for s in symbols[:10]]
    for rel, _ in candidates:
        preview = ""
        try:
            with open(os.path.join(repo_dir, rel), "r", encoding="utf-8", errors="replace") as fh:
                for ln_no, ln in enumerate(fh, start=1):
                    if any(s in ln.lower() for s in sym_lows):
                        preview = f"  [line {ln_no}: {ln.strip()[:90]}]"
                        break
        except OSError:
            pass
        lines.append(f"- {rel}{preview}")
    return "\n".join(lines)


def parse_selected_files(raw: str, candidates: list[tuple[str, float]], repo_dir: str, max_files: int = 3) -> tuple[list[str], list[str], bool]:
    """Parse Turn 1 JSON file list, falling back cleanly to top BM25 paths."""
    chosen: list[str] = []
    extra_syms: list[str] = []
    used_fallback = False

    m = re.search(r"\{.*\}", raw, re.DOTALL)
    if m:
        try:
            obj = json.loads(m.group(0))
            for f in obj.get("files", []):
                if isinstance(f, str):
                    rel = f.strip().lstrip("./")
                    if os.path.isfile(os.path.join(repo_dir, rel)) and rel not in chosen:
                        chosen.append(rel)
            for s in obj.get("symbols", []):
                if isinstance(s, str) and s.strip():
                    extra_syms.append(s.strip())
        except json.JSONDecodeError:
            pass

    if not chosen:
        used_fallback = True
    for rel, _ in candidates:
        if len(chosen) >= max_files:
            break
        if rel not in chosen and os.path.isfile(os.path.join(repo_dir, rel)):
            chosen.append(rel)
    return chosen[:max_files], extra_syms, used_fallback


def build_patch_prompt(problem: str, file_contexts: dict[str, str]) -> str:
    sections = [
        "Fix the GitHub issue below by editing the provided Python file(s).",
        "Output ONLY one or more exact edit blocks using this strict format:",
        "FILE: path/to/file.py",
        "```python",
        "<<<<<<< SEARCH",
        "exact lines copied verbatim from the file below",
        "=======",
        "your replacement lines",
        ">>>>>>> REPLACE",
        "```",
        "",
        "Rules:",
        "- Keep edits minimal and preserve indentation.",
        "- The SEARCH block must match verbatim from the source shown below.",
        "- Never put '# ... (... lines omitted) ...' markers inside SEARCH blocks.",
        "",
        "### GitHub Issue",
        problem[:4000],
        "",
        "### Repository Files",
    ]
    for rel, snippet in file_contexts.items():
        sections.append(f"#### FILE: {rel}\n```python\n{snippet}\n```")
    return "\n\n".join(sections)


def generate_chat(model, tokenizer, messages: list[dict[str, str]], max_new_tokens: int) -> str:
    prompt_text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(prompt_text, return_tensors="pt", truncation=True, max_length=7168).to(model.device)
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )
    gen_ids = out[0][inputs["input_ids"].shape[1] :]
    return tokenizer.decode(gen_ids, skip_special_tokens=True)


def load_model(model_dir: str, use_4bit: bool, lora_dir: str | None = None):
    compute_dtype = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    if use_4bit:
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=compute_dtype,
        )
        model = AutoModelForCausalLM.from_pretrained(
            model_dir, quantization_config=bnb_config, device_map="auto", low_cpu_mem_usage=True
        )
    else:
        model = AutoModelForCausalLM.from_pretrained(
            model_dir, torch_dtype=compute_dtype, device_map="auto", low_cpu_mem_usage=True
        )
    if lora_dir:
        model = PeftModel.from_pretrained(model, lora_dir)
    model.eval()
    return model, tokenizer


def select_tasks(rows: list[dict[str, Any]], repos: list[str] | None, limit: int) -> list[dict[str, Any]]:
    if repos:
        allowed = {r.lower() for r in repos}
        filtered = [r for r in rows if r["repo"].lower() in allowed]
        # Interleave evenly across requested repos so small limits stay multi-repo balanced.
        by_repo: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in filtered:
            by_repo[row["repo"]].append(row)
        ordered: list[dict[str, Any]] = []
        keys = sorted(by_repo.keys())
        idx = 0
        while True:
            added = False
            for k in keys:
                if idx < len(by_repo[k]):
                    ordered.append(by_repo[k][idx])
                    added = True
            if not added:
                break
            idx += 1
        rows = ordered

    if limit > 0:
        rows = rows[:limit]
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Run non-oracle Qwen 7B SWE-bench prediction pipeline.")
    parser.add_argument("--dataset", default=DEFAULT_DATASET)
    parser.add_argument("--split", default="test")
    parser.add_argument("--model-dir", default=DEFAULT_MODEL)
    parser.add_argument("--lora-dir", default=None)
    parser.add_argument("--no-4bit", action="store_true")
    parser.add_argument("--repos", nargs="*", default=None, help="Filter repos (e.g. django/django sympy/sympy)")
    parser.add_argument("--limit", type=int, default=20, help="Max instances (0 = full dataset)")
    parser.add_argument("--smoke", action="store_true", help="Shortcut for --limit 3")
    parser.add_argument("--repos-cache-dir", default="/tmp/swe_repos")
    parser.add_argument("--output", default=DEFAULT_OUTPUT)
    parser.add_argument("--model-name", default="qwen2.5-coder-7b-bm25-sr")
    parser.add_argument("--resume", action="store_true", help="Skip instance_ids already in --output")
    args = parser.parse_args()

    if args.smoke:
        args.limit = 3

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    trace_path = args.output.replace(".jsonl", "_trace.jsonl")

    print(f"Loading {args.dataset} ({args.split})...")
    ds = list(load_dataset(args.dataset, split=args.split))
    tasks = select_tasks(ds, args.repos, args.limit)
    print(f"Selected {len(tasks)} SWE-bench tasks across repos: {Counter(t['repo'] for t in tasks)}")

    done_ids: set[str] = set()
    if args.resume and os.path.exists(args.output):
        with open(args.output, "r", encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    done_ids.add(json.loads(line)["instance_id"])
        print(f"Resuming: skipping {len(done_ids)} already predicted tasks.")

    print(f"Loading model {args.model_dir} (4-bit={not args.no_4bit}, lora={args.lora_dir})...")
    model, tokenizer = load_model(args.model_dir, use_4bit=not args.no_4bit, lora_dir=args.lora_dir)

    mode = "a" if args.resume else "w"
    stats = Counter()
    start_t = time.time()

    with open(args.output, mode, encoding="utf-8") as out_fh, open(trace_path, mode, encoding="utf-8") as tr_fh:
        for row in tqdm(tasks, desc="SWE-bench predict"):
            iid = row["instance_id"]
            if iid in done_ids:
                continue
            t0 = time.time()
            repo_dir = ensure_repo_checkout(row["repo"], row["base_commit"], args.repos_cache_dir)
            try:
                candidates, symbols = rank_files_bm25(repo_dir, row["problem_statement"], top_k=12)
                loc_prompt = build_localization_prompt(row["problem_statement"], candidates, repo_dir, symbols)
                loc_resp = generate_chat(model, tokenizer, [{"role": "user", "content": loc_prompt}], max_new_tokens=160)
                selected_files, extra_syms, loc_fallback = parse_selected_files(loc_resp, candidates, repo_dir, max_files=3)

                all_syms = extra_syms + symbols
                file_contexts: dict[str, str] = {}
                char_budget = 16000
                per_file_lines = 220 if len(selected_files) <= 2 else 150
                for rel in selected_files:
                    with open(os.path.join(repo_dir, rel), "r", encoding="utf-8", errors="replace") as fh:
                        raw_src = fh.read()
                    snippet = extract_relevant_windows(raw_src, all_syms, max_lines=per_file_lines)
                    if sum(len(v) for v in file_contexts.values()) + len(snippet) > char_budget and file_contexts:
                        continue
                    file_contexts[rel] = snippet

                patch_prompt = build_patch_prompt(row["problem_statement"], file_contexts)
                messages = [{"role": "user", "content": patch_prompt}]
                edit_resp = generate_chat(model, tokenizer, messages, max_new_tokens=768)

                blocks = parse_search_replace_blocks(edit_resp, selected_files)
                ok, msg = apply_edits_in_repo(repo_dir, blocks)
                repaired = False

                if not ok:
                    reset_repo_clean(repo_dir)
                    repair_msg = (
                        f"Your previous edit failed with: {msg}\n"
                        "Retry cleanly using verbatim lines from the source above and output valid "
                        "FILE + <<<<<<< SEARCH / ======= / >>>>>>> REPLACE blocks."
                    )
                    messages.append({"role": "assistant", "content": edit_resp})
                    messages.append({"role": "user", "content": repair_msg})
                    edit_resp_2 = generate_chat(model, tokenizer, messages, max_new_tokens=768)
                    blocks = parse_search_replace_blocks(edit_resp_2, selected_files)
                    ok, msg = apply_edits_in_repo(repo_dir, blocks)
                    repaired = True

                diff = run_git(repo_dir, ["diff"]) if ok else ""
                if ok and not diff.strip():
                    ok, msg = False, "empty_diff_after_apply"
            finally:
                reset_repo_clean(repo_dir)

            status = "patch_ready" if ok else f"edit_failed"
            stats[status] += 1
            if loc_fallback:
                stats["loc_bm25_fallback"] += 1
            if repaired:
                stats["triggered_repair"] += 1

            pred_row = {
                "instance_id": iid,
                "model_name_or_path": args.model_name,
                "model_patch": diff,
            }
            trace_row = {
                "instance_id": iid,
                "repo": row["repo"],
                "status": status,
                "error_msg": None if ok else msg,
                "selected_files": selected_files,
                "top_bm25": [c[0] for c in candidates[:5]],
                "loc_fallback": loc_fallback,
                "repaired": repaired,
                "diff_chars": len(diff),
                "elapsed_s": round(time.time() - t0, 2),
            }
            out_fh.write(json.dumps(pred_row) + "\n")
            out_fh.flush()
            tr_fh.write(json.dumps(trace_row) + "\n")
            tr_fh.flush()

    elapsed = time.time() - start_t
    print(f"\nFinished {len(tasks)} SWE-bench predictions in {elapsed:.1f}s")
    print(f"Summary stats: {dict(stats)}")
    print(f"Predictions  : {args.output}")
    print(f"Trace log    : {trace_path}")


if __name__ == "__main__":
    main()
