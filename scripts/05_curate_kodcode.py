"""Step 3c: Data Lab curation pipeline for KodCode-Light-RL-10K.

Implements the 4 Data Lab quality gates before any RL training:
  Gate 1: Static hygiene (stdlib-only imports, valid `def test_*()` AST, safe code)
  Gate 2: Strict decontamination against HumanEval+ and MBPP+
  Gate 3: Canonical execution validation (reference solution must pass 100% in sandbox)
  Gate 4: Goldilocks pass@4 filtering (keep 1/4..3/4 pass tasks where GRPO has gradient)
"""

import argparse
import ast
import json
import os
import random
import re
import sys
import time
from collections import Counter

import torch
from datasets import load_dataset
from evalplus.data import get_human_eval_plus, get_mbpp_plus
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from gym_env import check_code_safety, compute_reward, extract_test_function_names, run_python_test_suite

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_MODEL_DIR = os.path.join(ROOT_DIR, "models", "qwen2.5-coder-1.5b")
DATA_DIR = os.path.join(ROOT_DIR, "data")
DATASET_ID = "KodCode/KodCode-Light-RL-10K"

_ALLOWED_IMPORTS = frozenset(sys.stdlib_module_names) | {"solution"}
_DISALLOWED_TEST_MODS = frozenset({"pytest", "unittest", "mock"})
_TOKEN_RE = re.compile(r"[a-z0-9_]+")


def build_kodcode_prompt(question: str, function_declaration: str) -> str:
    """Build a prompt aligned with `02_eval_baseline.py` instruction formatting."""
    return (
        "Complete the following Python problem. Return a self-contained Python "
        "implementation inside a ```python ... ``` code block, preserving the exact "
        "function signature.\n\n"
        f"Problem:\n{question.strip()}\n\n"
        f"```python\n{function_declaration.strip()}\n```"
    )


def _parse_test_info(raw_info: object) -> dict | None:
    if isinstance(raw_info, str):
        try:
            raw_info = json.loads(raw_info)
        except json.JSONDecodeError:
            return None
    if isinstance(raw_info, list) and raw_info:
        raw_info = raw_info[0]
    if not isinstance(raw_info, dict):
        return None
    name = str(raw_info.get("function_name", "")).strip()
    decl = str(raw_info.get("function_declaration", "")).strip()
    if not name or not decl:
        return None
    return {"function_name": name, "function_declaration": decl}


def _imports_are_stdlib_only(code: str, allow_test_mods: bool = False) -> bool:
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return False

    for node in ast.walk(tree):
        mods: list[str] = []
        if isinstance(node, ast.Import):
            mods = [alias.name.split(".")[0] for alias in node.names]
        elif isinstance(node, ast.ImportFrom) and node.module:
            mods = [node.module.split(".")[0]]
        for mod in mods:
            if not allow_test_mods and mod in _DISALLOWED_TEST_MODS:
                return False
            if mod not in _ALLOWED_IMPORTS:
                return False
    return True


def _normalize_tokens(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


def _build_eval_fingerprints() -> tuple[set[str], list[set[str]], set[tuple[str, ...]]]:
    """Build entry-point names, token sets, and 7-grams from HumanEval+ and MBPP+."""
    eval_eps: set[str] = set()
    eval_token_sets: list[set[str]] = []
    eval_7grams: set[tuple[str, ...]] = set()

    for pool in (get_human_eval_plus(), get_mbpp_plus()):
        for prob in pool.values():
            ep = str(prob.get("entry_point", "")).strip()
            if ep:
                eval_eps.add(ep)
            toks = _normalize_tokens(prob.get("prompt", ""))
            if toks:
                eval_token_sets.append(set(toks))
                if len(toks) >= 7:
                    for i in range(len(toks) - 6):
                        eval_7grams.add(tuple(toks[i : i + 7]))
    return eval_eps, eval_token_sets, eval_7grams


def _is_contaminated(
    question: str,
    func_name: str,
    eval_eps: set[str],
    eval_token_sets: list[set[str]],
    eval_7grams: set[tuple[str, ...]],
) -> str | None:
    if func_name in eval_eps:
        return "entry_point_match"
    toks = _normalize_tokens(question)
    if len(toks) >= 7:
        for i in range(len(toks) - 6):
            if tuple(toks[i : i + 7]) in eval_7grams:
                return "7gram_match"
    q_set = set(toks)
    if len(q_set) >= 12:
        for e_set in eval_token_sets:
            inter = len(q_set & e_set)
            if inter / max(1, len(q_set | e_set)) >= 0.50:
                return "jaccard_match"
    return None


def _stratified_sample(rows: list[dict], target_n: int, seed: int = 42) -> list[dict]:
    """Mix medium/easy/hard tasks so Goldilocks filtering hits balanced difficulty."""
    rng = random.Random(seed)
    by_diff = {"medium": [], "easy": [], "hard": [], "other": []}
    for r in rows:
        diff = r.get("difficulty", "other")
        by_diff.get(diff if diff in by_diff else "other").append(r)
    for bucket in by_diff.values():
        rng.shuffle(bucket)

    quotas = {
        "medium": int(target_n * 0.50),
        "easy": int(target_n * 0.35),
        "hard": target_n - int(target_n * 0.50) - int(target_n * 0.35),
    }
    chosen: list[dict] = []
    leftovers: list[dict] = []
    for diff, bucket in by_diff.items():
        q = quotas.get(diff, 0)
        chosen.extend(bucket[:q])
        leftovers.extend(bucket[q:])
    if len(chosen) < target_n:
        rng.shuffle(leftovers)
        chosen.extend(leftovers[: target_n - len(chosen)])
    rng.shuffle(chosen)
    return chosen[:target_n]


def run_gates_1_to_3(
    canonical_pool_size: int,
    seed: int,
    allowed_difficulties: set[str] | None = None,
    tag: str = "",
) -> list[dict]:
    """Filter KodCode down to clean, decontaminated, canonical-passing tasks."""
    print(f"Loading {DATASET_ID}...")
    ds = load_dataset(DATASET_ID, split="train")
    eval_eps, eval_token_sets, eval_7grams = _build_eval_fingerprints()

    gate_counts = Counter()
    clean_candidates: list[dict] = []

    for idx, row in enumerate(ds):
        diff = str(row.get("gpt_difficulty") or "unknown")
        if allowed_difficulties and diff not in allowed_difficulties:
            gate_counts["drop_difficulty_filter"] += 1
            continue

        info = _parse_test_info(row.get("test_info"))
        question = str(row.get("question") or "").strip()
        solution = str(row.get("solution") or "").strip()
        test_suite = str(row.get("test") or "").strip()
        if not info or not question or not solution or not test_suite:
            gate_counts["drop_missing_fields"] += 1
            continue

        if not _imports_are_stdlib_only(test_suite, allow_test_mods=False):
            gate_counts["drop_non_stdlib_test"] += 1
            continue

        try:
            test_names = extract_test_function_names(test_suite)
        except SyntaxError:
            gate_counts["drop_test_syntax"] += 1
            continue
        if not test_names:
            gate_counts["drop_no_test_funcs"] += 1
            continue

        if not _imports_are_stdlib_only(solution) or check_code_safety(solution) is not None:
            gate_counts["drop_unsafe_or_nonstdlib_solution"] += 1
            continue

        contam_reason = _is_contaminated(
            question,
            info["function_name"],
            eval_eps,
            eval_token_sets,
            eval_7grams,
        )
        if contam_reason is not None:
            gate_counts[f"drop_contaminated_{contam_reason}"] += 1
            continue

        gate_counts["pass_static_and_decontam"] += 1
        task_id = str(row.get("question_id") or row.get("conversation_id") or f"kodcode/{idx}")
        clean_candidates.append(
            {
                "task_id": task_id,
                "entry_point": info["function_name"],
                "function_declaration": info["function_declaration"],
                "question": question,
                "prompt": build_kodcode_prompt(question, info["function_declaration"]),
                "test_suite": test_suite,
                "num_tests": len(test_names),
                "difficulty": str(row.get("gpt_difficulty") or "unknown"),
                "subset": str(row.get("subset") or "unknown"),
                "canonical_solution": solution,
            }
        )

    print("\n=== Gates 1 & 2 (Static Hygiene + Decontamination) ===")
    for k, v in gate_counts.most_common():
        print(f"  {k:<38} {v:>6}")

    sampled = _stratified_sample(clean_candidates, canonical_pool_size, seed=seed)
    print(f"\n=== Gate 3 (Canonical Execution on {len(sampled)} sampled tasks) ===")

    verified_pool: list[dict] = []
    canon_stats = Counter()
    for item in tqdm(sampled, desc="Canonical check"):
        res = run_python_test_suite(item["canonical_solution"], item["test_suite"], timeout_s=2.5)
        canon_stats[res.status] += 1
        if res.status == "passed":
            verified_pool.append(item)

    for k, v in canon_stats.most_common():
        print(f"  canonical_{k:<28} {v:>5}")

    os.makedirs(DATA_DIR, exist_ok=True)
    prefix = f"kodcode_{tag}_" if tag else "kodcode_"
    clean_path = os.path.join(DATA_DIR, f"{prefix}clean_pool.jsonl")
    with open(clean_path, "w", encoding="utf-8") as fh:
        for item in verified_pool:
            fh.write(json.dumps(item) + "\n")
    print(f"Saved {len(verified_pool)} canonical-verified tasks to {clean_path}")
    return verified_pool


def _load_model(model_dir: str, use_4bit: bool = True):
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
            model_dir,
            quantization_config=bnb_config,
            device_map="auto",
            low_cpu_mem_usage=True,
        )
    else:
        model = AutoModelForCausalLM.from_pretrained(
            model_dir,
            torch_dtype=compute_dtype,
            device_map="auto",
            low_cpu_mem_usage=True,
        )
    model.eval()
    return model, tokenizer


def run_gate_4_goldilocks(
    verified_pool: list[dict],
    model_dir: str,
    rollouts_per_prompt: int,
    max_new_tokens: int,
    target_goldilocks: int,
    max_candidates: int,
    tag: str = "",
    use_4bit: bool = True,
) -> None:
    """Sample k rollouts per task with the base model and keep 1..k-1 pass tasks."""
    prefix = f"kodcode_{tag}_" if tag else "kodcode_"
    cal_path = os.path.join(DATA_DIR, f"{prefix}calibration_log.jsonl")
    gold_path = os.path.join(DATA_DIR, f"{prefix}goldilocks_train.jsonl")

    seen: dict[str, dict] = {}
    if os.path.exists(cal_path):
        with open(cal_path, encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    rec = json.loads(line)
                    seen[rec["task_id"]] = rec
        print(f"Resuming calibration: {len(seen)} tasks already scored in {cal_path}")

    gold_count = sum(1 for r in seen.values() if r["bucket"] == "goldilocks")
    if gold_count >= target_goldilocks:
        print(f"Already have {gold_count} Goldilocks tasks (target={target_goldilocks}).")
    else:
        print(f"\n=== Gate 4 (Goldilocks pass@{rollouts_per_prompt} Filter, 4-bit={use_4bit}) ===")
        model, tokenizer = _load_model(model_dir, use_4bit=use_4bit)
        to_process = [item for item in verified_pool[:max_candidates] if item["task_id"] not in seen]

        t0 = time.monotonic()
        with open(cal_path, "a", encoding="utf-8") as log_f:
            for item in tqdm(to_process, desc="Pass@k calibration"):
                if gold_count >= target_goldilocks:
                    break

                messages = [{"role": "user", "content": item["prompt"]}]
                prompt_str = tokenizer.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True
                )
                inputs = tokenizer(prompt_str, return_tensors="pt").to(model.device)
                prompt_len = inputs["input_ids"].shape[1]

                with torch.no_grad():
                    outputs = model.generate(
                        **inputs,
                        max_new_tokens=max_new_tokens,
                        do_sample=True,
                        temperature=0.8,
                        top_p=0.95,
                        num_return_sequences=rollouts_per_prompt,
                        pad_token_id=tokenizer.pad_token_id,
                        eos_token_id=tokenizer.eos_token_id,
                    )

                passes = 0
                statuses: list[str] = []
                for row_out in outputs:
                    completion = tokenizer.decode(row_out[prompt_len:], skip_special_tokens=True)
                    res = compute_reward(
                        completion,
                        test_suite=item["test_suite"],
                        entry_point=item["entry_point"],
                        mode="binary",
                        timeout_s=2.0,
                    )
                    statuses.append(res.status)
                    if res.status == "passed":
                        passes += 1

                if passes == 0:
                    bucket = "too_hard"
                elif passes == rollouts_per_prompt:
                    bucket = "too_easy"
                else:
                    bucket = "goldilocks"
                    gold_count += 1

                record = {
                    **item,
                    "pass_count": passes,
                    "rollouts": rollouts_per_prompt,
                    "bucket": bucket,
                    "statuses": statuses,
                }
                seen[item["task_id"]] = record
                log_f.write(json.dumps(record) + "\n")
                log_f.flush()

        print(f"Calibration finished in {time.monotonic() - t0:.1f}s")

    buckets = Counter(r["bucket"] for r in seen.values())
    print("\n=== Difficulty Calibration Summary ===")
    for b in ("goldilocks", "too_easy", "too_hard"):
        print(f"  {b:<16} {buckets[b]:>4}")

    gold_rows = [r for r in seen.values() if r["bucket"] == "goldilocks"]
    with open(gold_path, "w", encoding="utf-8") as fh:
        for row in gold_rows:
            # Keep only fields needed for GRPOTrainer + diagnostics.
            train_row = {
                "task_id": row["task_id"],
                "prompt": [{"role": "user", "content": row["prompt"]}],
                "entry_point": row["entry_point"],
                "test_suite": row["test_suite"],
                "num_tests": row["num_tests"],
                "difficulty": row["difficulty"],
                "subset": row["subset"],
                "baseline_pass_rate": row["pass_count"] / row["rollouts"],
            }
            fh.write(json.dumps(train_row) + "\n")
    print(f"Saved {len(gold_rows)} Goldilocks training tasks to {gold_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Curate clean Goldilocks KodCode RL dataset.")
    parser.add_argument("--canonical-pool", type=int, default=400, help="Tasks to verify in Gate 3")
    parser.add_argument("--max-candidates", type=int, default=250, help="Max tasks to probe on GPU")
    parser.add_argument("--target-goldilocks", type=int, default=120, help="Stop once N Goldilocks tasks found")
    parser.add_argument("--rollouts", type=int, default=4, help="Rollouts per task for pass@k filter")
    parser.add_argument("--max-new-tokens", type=int, default=448)
    parser.add_argument("--model-dir", default=DEFAULT_MODEL_DIR)
    parser.add_argument("--difficulties", nargs="*", default=None, help="Optional filter e.g. medium hard")
    parser.add_argument("--tag", default="", help="Optional prefix for output files (e.g. 7b)")
    parser.add_argument("--no-4bit", action="store_true", help="Load fp16/bf16 instead of 4-bit (faster on T4 for 1.5B)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--skip-goldilocks", action="store_true", help="Only run CPU Gates 1-3")
    args = parser.parse_args()

    prefix = f"kodcode_{args.tag}_" if args.tag else "kodcode_"
    clean_path = os.path.join(DATA_DIR, f"{prefix}clean_pool.jsonl")
    if os.path.exists(clean_path):
        print(f"Loading existing canonical pool from {clean_path}...")
        with open(clean_path, encoding="utf-8") as fh:
            verified_pool = [json.loads(line) for line in fh if line.strip()]
        print(f"Loaded {len(verified_pool)} canonical-verified tasks.")
    else:
        verified_pool = run_gates_1_to_3(
            canonical_pool_size=args.canonical_pool,
            seed=args.seed,
            allowed_difficulties=set(args.difficulties) if args.difficulties else None,
            tag=args.tag,
        )

    if not args.skip_goldilocks:
        run_gate_4_goldilocks(
            verified_pool=verified_pool,
            model_dir=args.model_dir,
            rollouts_per_prompt=args.rollouts,
            max_new_tokens=args.max_new_tokens,
            target_goldilocks=args.target_goldilocks,
            max_candidates=args.max_candidates,
            tag=args.tag,
            use_4bit=not args.no_4bit,
        )


if __name__ == "__main__":
    main()
