"""Data Lab curation & 2-GPU parallel pass@4 calibration for custom BigCodeBench-style tasks.

Runs 3 quality gates on `data/custom_bcb_raw.json`:
  Gate 1: Boilerplate-stripped decontamination against BigCodeBench (v0.1.4) + EvalPlus
  Gate 2: Canonical execution pass + dummy `return None` mutation-kill check
  Gate 3: Qwen2.5-Coder-1.5B `pass@4` Goldilocks filtering (1/4..3/4 pass rate)

Supports `--precache`, `--shard <i> --num-shards <N>` (for Kaggle 2x T4 parallel runs),
and `--merge` to combine shards into `data/custom_bcb_goldilocks_train.jsonl`.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from gym_env.unittest_sandbox import (
    build_instruct_chat_prompt,
    build_prompt_fingerprints,
    is_prompt_contaminated,
    prepare_unittest_solution,
    run_unittest_suite,
    verify_task_quality,
)

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_INPUT = os.path.join(ROOT_DIR, "data", "custom_bcb_raw.json")
DEFAULT_OUT_DIR = os.path.join(ROOT_DIR, "data")
DEFAULT_MODEL = "Qwen/Qwen2.5-Coder-1.5B-Instruct"


def strip_prompt_boilerplate(prompt: str) -> str:
    """Remove trailing starter-code boilerplate so 7-gram decontamination checks real content."""
    marker = "You should write self-contained code"
    if marker in prompt:
        prompt = prompt.split(marker, 1)[0]
    if "```" in prompt:
        prompt = prompt.split("```", 1)[0]
    return prompt.strip()


def load_multi_json(path: str) -> list[dict]:
    """Load single JSON list, concatenated JSON lists, or JSONL; deduplicate by prompt."""
    with open(path, "r", encoding="utf-8") as fh:
        text = fh.read()
    dec = json.JSONDecoder()
    idx = 0
    raw_items: list[dict] = []
    n = len(text)
    while idx < n:
        while idx < n and text[idx].isspace():
            idx += 1
        if idx >= n:
            break
        obj, idx = dec.raw_decode(text, idx)
        if isinstance(obj, list):
            raw_items.extend(obj)
        elif isinstance(obj, dict):
            raw_items.append(obj)

    seen_prompts: set[str] = set()
    cleaned: list[dict] = []
    for item in raw_items:
        prompt_text = str(item.get("instruct_prompt", "")).strip()
        if not prompt_text or prompt_text in seen_prompts:
            continue
        seen_prompts.add(prompt_text)
        row = dict(item)
        row.setdefault("entry_point", "task_func")
        if row["entry_point"] not in row["instruct_prompt"] and row.get("code_prompt"):
            row["instruct_prompt"] = (
                f"{prompt_text}\nYou should write self-contained code starting with:\n"
                f"```python\n{row['code_prompt'].strip()}\n```"
            )
        cleaned.append(row)
    return cleaned


def load_eval_fingerprints() -> tuple[list[set[str]], set[tuple[str, ...]]]:
    """Build boilerplate-free fingerprints from BigCodeBench (v0.1.4) + EvalPlus if installed."""
    texts: list[str] = []
    bcb = load_dataset("bigcode/bigcodebench", split="v0.1.4")
    for row in bcb:
        texts.append(strip_prompt_boilerplate(row.get("instruct_prompt", "")))

    try:
        from evalplus.data import get_human_eval_plus, get_mbpp_plus

        for pool in (get_human_eval_plus(), get_mbpp_plus()):
            for prob in pool.values():
                texts.append(strip_prompt_boilerplate(prob.get("prompt", "")))
    except ImportError:
        pass

    return build_prompt_fingerprints(texts)


def precache_assets(model_dir: str) -> None:
    """Download dataset and model weights once before spawning parallel GPU workers."""
    print(f"Pre-caching BigCodeBench v0.1.4 and {model_dir}...")
    load_dataset("bigcode/bigcodebench", split="v0.1.4")
    AutoTokenizer.from_pretrained(model_dir)
    AutoModelForCausalLM.from_pretrained(model_dir, torch_dtype=torch.float16, low_cpu_mem_usage=True)
    print("Pre-cache complete.")


def load_model(model_dir: str, use_4bit: bool):
    compute_dtype = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    if use_4bit:
        bnb_cfg = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=compute_dtype,
        )
        model = AutoModelForCausalLM.from_pretrained(
            model_dir, quantization_config=bnb_cfg, device_map="auto", low_cpu_mem_usage=True
        )
    else:
        model = AutoModelForCausalLM.from_pretrained(
            model_dir, torch_dtype=compute_dtype, device_map="auto", low_cpu_mem_usage=True
        )
    model.eval()
    return model, tokenizer


def shard_paths(out_dir: str, tag: str, shard: int) -> tuple[str, str]:
    verified_p = os.path.join(out_dir, f"{tag}_shard_{shard}_verified.jsonl")
    calib_p = os.path.join(out_dir, f"{tag}_shard_{shard}_calib.jsonl")
    return verified_p, calib_p


def merge_shards(out_dir: str, tag: str, num_shards: int) -> None:
    verified_all: list[dict] = []
    calib_all: list[dict] = []
    for s in range(num_shards):
        vp, cp = shard_paths(out_dir, tag, s)
        if os.path.exists(vp):
            with open(vp, "r", encoding="utf-8") as fh:
                verified_all.extend(json.loads(ln) for ln in fh if ln.strip())
        if os.path.exists(cp):
            with open(cp, "r", encoding="utf-8") as fh:
                calib_all.extend(json.loads(ln) for ln in fh if ln.strip())

    goldilocks = [r for r in verified_all if r.get("bucket") == "goldilocks"]
    pool_path = os.path.join(out_dir, f"{tag}_verified_pool.jsonl")
    gold_path = os.path.join(out_dir, f"{tag}_goldilocks_train.jsonl")
    calib_path = os.path.join(out_dir, f"{tag}_calibration_log.jsonl")

    for path, rows in ((pool_path, verified_all), (gold_path, goldilocks), (calib_path, calib_all)):
        with open(path, "w", encoding="utf-8") as fh:
            for row in rows:
                fh.write(json.dumps(row) + "\n")

    buckets = Counter(r.get("status", r.get("bucket")) for r in calib_all)
    pass_dist = Counter(f"{r['passes']}/{r['k']}" for r in verified_all)
    print(f"\n=== Merged {num_shards} Shards ({tag}) ===")
    print(f"Total processed : {len(calib_all)}")
    print(f"Outcomes        : {dict(buckets)}")
    print(f"Pass@k buckets  : {dict(sorted(pass_dist.items()))}")
    print(f"Goldilocks train: {len(goldilocks)} -> {gold_path}")
    print(f"Verified pool   : {len(verified_all)} -> {pool_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Curate & calibrate custom BigCodeBench-style RL tasks.")
    parser.add_argument("--input", default=DEFAULT_INPUT)
    parser.add_argument("--out-dir", default=DEFAULT_OUT_DIR)
    parser.add_argument("--tag", default="custom_bcb")
    parser.add_argument("--model-dir", default=DEFAULT_MODEL)
    parser.add_argument("--use-4bit", action="store_true", help="Use 4-bit NF4 instead of fp16")
    parser.add_argument("--k", type=int, default=4, help="Rollouts per task for Goldilocks calibration")
    parser.add_argument("--eval-workers", type=int, default=2, help="Parallel subprocesses per shard for k rollouts")
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--timeout", type=float, default=12.0)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--precache", action="store_true", help="Pre-download dataset/model before parallel shards")
    parser.add_argument("--merge", action="store_true", help="Merge shard outputs into final Goldilocks JSONL")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    if args.precache:
        precache_assets(args.model_dir)
        return
    if args.merge:
        merge_shards(args.out_dir, args.tag, args.num_shards)
        return

    tasks = load_multi_json(args.input)
    my_tasks = [t for idx, t in enumerate(tasks) if idx % args.num_shards == args.shard]
    print(f"[Shard {args.shard}/{args.num_shards}] Running {len(my_tasks)}/{len(tasks)} tasks from {args.input}")

    eval_sets, eval_grams = load_eval_fingerprints()
    model, tokenizer = load_model(args.model_dir, use_4bit=args.use_4bit)
    print(f"[Shard {args.shard}] Ready — evaluating {len(my_tasks)} tasks...", flush=True)

    vp, cp = shard_paths(args.out_dir, args.tag, args.shard)
    stats = Counter()
    t0 = time.monotonic()

    with open(vp, "w", encoding="utf-8") as v_fh, open(cp, "w", encoding="utf-8") as c_fh:
        for task_idx, task in enumerate(my_tasks, start=1):
            tid = task["task_id"]
            stripped = strip_prompt_boilerplate(task["instruct_prompt"])
            contam = is_prompt_contaminated(stripped, eval_sets, eval_grams)
            if contam:
                stats[f"dropped_{contam}"] += 1
                c_fh.write(json.dumps({"task_id": tid, "status": f"dropped_{contam}"}) + "\n")
                c_fh.flush()
                print(f"[Shard {args.shard}] {task_idx}/{len(my_tasks)} ({tid}) -> dropped_{contam}", flush=True)
                continue

            q = verify_task_quality(
                code_prompt=task["code_prompt"],
                canonical_solution=task["canonical_solution"],
                test_code=task["test"],
                entry_point=task["entry_point"],
                timeout_s=args.timeout,
                min_tests=2,
            )
            if not q.ok:
                stats[f"dropped_{q.reason}"] += 1
                c_fh.write(json.dumps({"task_id": tid, "status": f"dropped_{q.reason}", "error": q.error_msg}) + "\n")
                c_fh.flush()
                print(f"[Shard {args.shard}] {task_idx}/{len(my_tasks)} ({tid}) -> dropped_{q.reason}", flush=True)
                continue

            msgs = [{"role": "user", "content": build_instruct_chat_prompt(task["instruct_prompt"])}]
            prompt_str = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            inputs = tokenizer(prompt_str, return_tensors="pt").to(model.device)
            prompt_len = inputs["input_ids"].shape[1]

            with torch.no_grad():
                outs = model.generate(
                    **inputs,
                    max_new_tokens=args.max_new_tokens,
                    do_sample=True,
                    temperature=0.8,
                    top_p=0.95,
                    num_return_sequences=args.k,
                    pad_token_id=tokenizer.pad_token_id,
                    eos_token_id=tokenizer.eos_token_id,
                )

            def _grade_seq(seq) -> str:
                comp = tokenizer.decode(seq[prompt_len:], skip_special_tokens=True)
                sol, prep, _ = prepare_unittest_solution(comp, task["code_prompt"], task["entry_point"])
                if prep in ("syntax_error", "missing_entry_point"):
                    return prep
                return run_unittest_suite(sol, task["test"], timeout_s=args.timeout).status

            if args.eval_workers > 1 and len(outs) > 1:
                with ThreadPoolExecutor(max_workers=min(args.eval_workers, len(outs))) as pool:
                    rollout_statuses = list(pool.map(_grade_seq, outs))
            else:
                rollout_statuses = [_grade_seq(seq) for seq in outs]
            passes = sum(1 for st in rollout_statuses if st == "passed")

            bucket = "too_hard" if passes == 0 else ("too_easy" if passes == args.k else "goldilocks")
            stats[bucket] += 1
            out_row = {
                **task,
                "prompt": msgs,
                "passes": passes,
                "k": args.k,
                "baseline_pass_rate": round(passes / args.k, 4),
                "bucket": bucket,
                "rollout_statuses": rollout_statuses,
            }
            v_fh.write(json.dumps(out_row) + "\n")
            c_fh.write(json.dumps({"task_id": tid, "status": bucket, "passes": passes, "k": args.k}) + "\n")
            v_fh.flush()
            c_fh.flush()
            print(
                f"[Shard {args.shard}] {task_idx}/{len(my_tasks)} ({tid}) -> {bucket} ({passes}/{args.k}) | {time.monotonic() - t0:.0f}s",
                flush=True,
            )

    print(f"[Shard {args.shard}] Done in {time.monotonic() - t0:.1f}s | stats={dict(stats)}", flush=True)
    if args.num_shards == 1:
        merge_shards(args.out_dir, args.tag, 1)


if __name__ == "__main__":
    main()
