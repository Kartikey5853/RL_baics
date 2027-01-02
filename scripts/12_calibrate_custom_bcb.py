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
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor

import torch
from datasets import load_dataset
from huggingface_hub import snapshot_download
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


def load_multi_json(paths: str | list[str]) -> list[dict]:
    """Load one or more JSON lists / JSONL files and deduplicate by task_id + prompt."""
    path_list = [paths] if isinstance(paths, str) else list(paths)
    dec = json.JSONDecoder()
    raw_items: list[dict] = []
    for path in path_list:
        with open(path, "r", encoding="utf-8") as fh:
            text = fh.read()
        idx = 0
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
    seen_ids: set[str] = set()
    cleaned: list[dict] = []
    for item in raw_items:
        tid = str(item.get("task_id", "")).strip()
        prompt_text = str(item.get("instruct_prompt", "")).strip()
        if not prompt_text or prompt_text in seen_prompts or (tid and tid in seen_ids):
            continue
        seen_prompts.add(prompt_text)
        if tid:
            seen_ids.add(tid)
        row = dict(item)
        row.setdefault("entry_point", "task_func")
        if row["entry_point"] not in row["instruct_prompt"] and row.get("code_prompt"):
            row["instruct_prompt"] = (
                f"{prompt_text}\nYou should write self-contained code starting with:\n"
                f"```python\n{row['code_prompt'].strip()}\n```"
            )
        cleaned.append(row)
    return cleaned


def load_excluded_task_ids(paths: list[str] | None) -> set[str]:
    """Collect task_id values from JSON/JSONL files to skip already-calibrated tasks."""
    excluded: set[str] = set()
    for path in paths or []:
        if not os.path.isfile(path):
            continue
        with open(path, "r", encoding="utf-8") as fh:
            text = fh.read().strip()
        if not text:
            continue
        if text.startswith("["):
            for item in json.loads(text):
                if isinstance(item, dict) and item.get("task_id"):
                    excluded.add(str(item["task_id"]))
        else:
            for line in text.splitlines():
                if line.strip():
                    item = json.loads(line)
                    if isinstance(item, dict) and item.get("task_id"):
                        excluded.add(str(item["task_id"]))
    return excluded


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
    """Download dataset and model files once before spawning parallel GPU workers."""
    print(f"Pre-caching BigCodeBench v0.1.4 and {model_dir}...", flush=True)
    load_dataset("bigcode/bigcodebench", split="v0.1.4")
    if not os.path.isdir(model_dir):
        snapshot_download(repo_id=model_dir)
    AutoTokenizer.from_pretrained(model_dir)
    print("Pre-cache complete.", flush=True)


def load_model(model_dir: str, use_4bit: bool, lora_dir: str | None = None):
    if not torch.cuda.is_available():
        raise SystemExit(
            f"CUDA GPU not visible inside process (CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')}). "
            "Make sure Kaggle Accelerator is set to GPU T4 x2."
        )
    torch.cuda.set_device(0)
    compute_dtype = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
    tokenizer = AutoTokenizer.from_pretrained(model_dir, padding_side="left")
    if tokenizer.padding_side != "left":
        tokenizer.padding_side = "left"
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
            model_dir, quantization_config=bnb_cfg, device_map={"": 0}, low_cpu_mem_usage=True
        )
    else:
        model = AutoModelForCausalLM.from_pretrained(
            model_dir, torch_dtype=compute_dtype, device_map={"": 0}, low_cpu_mem_usage=True
        )
    if lora_dir:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, lora_dir)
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


def _grade_completion(comp: str, code_prompt: str, entry_point: str, test_code: str, timeout_s: float) -> str:
    sol, prep, _ = prepare_unittest_solution(comp, code_prompt, entry_point)
    if prep in ("syntax_error", "missing_entry_point"):
        return prep
    return run_unittest_suite(sol, test_code, timeout_s=timeout_s).status


def main() -> None:
    parser = argparse.ArgumentParser(description="Curate & calibrate custom BigCodeBench-style RL tasks.")
    parser.add_argument("--input", nargs="+", default=[DEFAULT_INPUT])
    parser.add_argument("--exclude-jsonl", nargs="*", default=[], help="Skip task_ids present in these JSON/JSONL files")
    parser.add_argument("--out-dir", default=DEFAULT_OUT_DIR)
    parser.add_argument("--tag", default="custom_bcb")
    parser.add_argument("--model-dir", default=DEFAULT_MODEL)
    parser.add_argument("--lora-dir", default=None, help="Optional LoRA adapter directory for Stage-2 calibration")
    parser.add_argument("--use-4bit", action="store_true", help="Use 4-bit NF4 instead of fp16")
    parser.add_argument("--k", type=int, default=4, help="Rollouts per task for Goldilocks calibration")
    parser.add_argument("--gen-batch-size", type=int, default=2, help="Prompts to generate in parallel per GPU step")
    parser.add_argument("--eval-workers", type=int, default=2, help="Parallel CPU subprocesses overlapping GPU gen")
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
    excluded_ids = load_excluded_task_ids(args.exclude_jsonl)
    if excluded_ids:
        tasks = [t for t in tasks if str(t.get("task_id", "")) not in excluded_ids]
    my_tasks = [t for idx, t in enumerate(tasks) if idx % args.num_shards == args.shard]
    print(
        f"[Shard {args.shard}/{args.num_shards}] Running {len(my_tasks)}/{len(tasks)} tasks "
        f"(excluded={len(excluded_ids)}) from {args.input}",
        flush=True,
    )

    eval_sets, eval_grams = load_eval_fingerprints()
    model, tokenizer = load_model(args.model_dir, use_4bit=args.use_4bit, lora_dir=args.lora_dir)
    gpu_name = torch.cuda.get_device_name(0)
    print(
        f"[Shard {args.shard}] CUDA GPU ready: {gpu_name} (CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')}) "
        f"| batch={args.gen_batch_size} | k={args.k} | lora={args.lora_dir}",
        flush=True,
    )

    vp, cp = shard_paths(args.out_dir, args.tag, args.shard)
    stats = Counter()
    t0 = time.monotonic()
    gen_bs = max(1, args.gen_batch_size)
    max_pending = max(2, gen_bs * 2)

    with (
        open(vp, "w", encoding="utf-8") as v_fh,
        open(cp, "w", encoding="utf-8") as c_fh,
        ThreadPoolExecutor(max_workers=max(1, args.eval_workers)) as pool,
    ):
        pending: deque[tuple[int, dict, list[dict], list]] = deque()
        ready_for_gpu: list[tuple[int, dict, list[dict], str]] = []

        def _flush_one(wait: bool) -> bool:
            if not pending:
                return False
            task_idx, task, msgs, futs = pending[0]
            if not wait and not all(f.done() for f in futs):
                return False
            pending.popleft()
            tid = task["task_id"]
            rollout_statuses = [f.result() for f in futs]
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
            return True

        def _run_gpu_batch(batch_items: list[tuple[int, dict, list[dict], str]]) -> None:
            while len(pending) >= max_pending:
                _flush_one(wait=True)
            prompt_strs = [item[3] for item in batch_items]
            inputs = tokenizer(prompt_strs, return_tensors="pt", padding=True).to(model.device)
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
            for b_idx, (task_idx, task, msgs, _) in enumerate(batch_items):
                start = b_idx * args.k
                seqs = outs[start : start + args.k]
                comps = [tokenizer.decode(seq[prompt_len:], skip_special_tokens=True) for seq in seqs]
                futs = [
                    pool.submit(
                        _grade_completion,
                        comp,
                        task["code_prompt"],
                        task["entry_point"],
                        task["test"],
                        args.timeout,
                    )
                    for comp in comps
                ]
                pending.append((task_idx, task, msgs, futs))
            while _flush_one(wait=False):
                pass

        for task_idx, task in enumerate(my_tasks, start=1):
            while _flush_one(wait=False):
                pass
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
            ready_for_gpu.append((task_idx, task, msgs, prompt_str))
            if len(ready_for_gpu) >= gen_bs:
                _run_gpu_batch(ready_for_gpu)
                ready_for_gpu = []

        if ready_for_gpu:
            _run_gpu_batch(ready_for_gpu)
        while pending:
            _flush_one(wait=True)

    print(f"[Shard {args.shard}] Done in {time.monotonic() - t0:.1f}s | stats={dict(stats)}", flush=True)
    if args.num_shards == 1:
        merge_shards(args.out_dir, args.tag, 1)


if __name__ == "__main__":
    main()
