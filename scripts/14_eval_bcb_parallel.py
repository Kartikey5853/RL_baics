"""Fast 2-GPU parallel BigCodeBench-Instruct evaluator with per-library breakdown & diffs.

Usage on Kaggle T4 x2:
  1) python scripts/14_eval_bcb_parallel.py --prepare --limit 150
  2) CUDA_VISIBLE_DEVICES=0 python scripts/14_eval_bcb_parallel.py --shard 0 --num-shards 2 --tag baseline_1.5b &
     CUDA_VISIBLE_DEVICES=1 python scripts/14_eval_bcb_parallel.py --shard 1 --num-shards 2 --tag baseline_1.5b &
     wait
  3) python scripts/14_eval_bcb_parallel.py --merge --num-shards 2 --tag baseline_1.5b
"""

from __future__ import annotations

import argparse
import ast
import json
import os
import sys
import time
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import torch
from datasets import load_dataset
from huggingface_hub import snapshot_download
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from gym_env.unittest_sandbox import (
    build_canonical_code,
    build_instruct_chat_prompt,
    prepare_unittest_solution,
    run_unittest_suite,
)

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_MODEL = "Qwen/Qwen2.5-Coder-1.5B-Instruct"
DEFAULT_OUT_DIR = os.path.join(ROOT_DIR, "outputs")
DEFAULT_IDS_FILE = os.path.join(DEFAULT_OUT_DIR, "bcb_verified_task_ids.json")


def parse_libs(val: object) -> list[str]:
    if isinstance(val, list):
        return [str(x) for x in val]
    if isinstance(val, str):
        try:
            parsed = ast.literal_eval(val)
            if isinstance(parsed, list):
                return [str(x) for x in parsed]
        except (SyntaxError, ValueError):
            pass
    return [str(val)]


def prepare_verified_ids(
    model_dir: str,
    ids_file: str,
    limit: int = 150,
    seed: int = 42,
    timeout_s: float = 12.0,
) -> None:
    """Pre-download dataset/model and collect `limit` canonical-verified BigCodeBench task IDs."""
    os.makedirs(os.path.dirname(os.path.abspath(ids_file)), exist_ok=True)
    raw_ds = load_dataset("bigcode/bigcodebench", split="v0.1.4")
    if os.path.exists(ids_file):
        existing = json.load(open(ids_file, "r", encoding="utf-8"))
        print(f"Using cached {len(existing)} verified task IDs -> {ids_file}")
    else:
        shuffled = raw_ds.shuffle(seed=seed) if seed >= 0 else raw_ds
        rows = list(shuffled)
        verified_ids: list[str] = []
        skipped = Counter()
        t0 = time.monotonic()

        def _check_one(row: dict) -> tuple[str, str]:
            canon = build_canonical_code(row["code_prompt"], row["canonical_solution"])
            return row["task_id"], run_unittest_suite(canon, row["test"], timeout_s=timeout_s).status

        batch_size = 16
        with ThreadPoolExecutor(max_workers=4) as pool:
            for start in range(0, len(rows), batch_size):
                chunk = rows[start : start + batch_size]
                for tid, st in pool.map(_check_one, chunk):
                    if st == "passed":
                        verified_ids.append(tid)
                        if limit > 0 and len(verified_ids) >= limit:
                            break
                    else:
                        skipped[st] += 1
                if limit > 0 and len(verified_ids) >= limit:
                    break

        with open(ids_file, "w", encoding="utf-8") as fh:
            json.dump(verified_ids, fh, indent=2)
        print(f"Verified {len(verified_ids)} tasks in {time.monotonic()-t0:.1f}s | skipped={dict(skipped)}")

    if not os.path.isdir(model_dir):
        snapshot_download(repo_id=model_dir)
    AutoTokenizer.from_pretrained(model_dir)
    print(f"Pre-cached {model_dir}", flush=True)


def shard_path(out_dir: str, tag: str, shard: int) -> str:
    return os.path.join(out_dir, f"{tag}_bcb_shard_{shard}.jsonl")


def summarize_and_merge(
    out_dir: str,
    tag: str,
    num_shards: int,
    ids_file: str,
    before_path: str | None = None,
    max_new_tokens: int = 512,
) -> None:
    wanted = json.load(open(ids_file, "r", encoding="utf-8"))
    by_tid: dict[str, dict] = {}
    for s in range(num_shards):
        sp = shard_path(out_dir, tag, s)
        if os.path.exists(sp):
            with open(sp, "r", encoding="utf-8") as fh:
                for line in fh:
                    if line.strip():
                        row = json.loads(line)
                        by_tid[row["task_id"]] = row

    rows = [by_tid[tid] for tid in wanted if tid in by_tid]
    report_path = os.path.join(out_dir, f"{tag}_bigcodebench_report.jsonl")
    with open(report_path, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")

    n = len(rows)
    passed = sum(1 for r in rows if r["passed"])
    cats = Counter(r["status"] for r in rows)
    avg_tok = sum(r["gen_tokens"] for r in rows) / max(1, n)
    trunc = sum(1 for r in rows if r["hit_token_limit"])
    eval_k = max((int(r.get("k", 1)) for r in rows), default=1)
    has_two_turn = any("turn1_passed" in r for r in rows)
    t1_passed = sum(1 for r in rows if r.get("turn1_passed", r["passed"]))

    print(f"\n=== BigCodeBench-Instruct Summary ({tag}) ===")
    if has_two_turn:
        print(f"Turn-1 Pass@1: {t1_passed}/{n} ({100.0 * t1_passed / max(1, n):.1f}%)")
        print(f"2-Turn Pass@1: {passed}/{n} ({100.0 * passed / max(1, n):.1f}%) [+{passed - t1_passed} repaired]")
    else:
        print(f"Pass@{eval_k}    : {passed}/{n} ({100.0 * passed / max(1, n):.1f}%)")
    print(f"Avg tokens: {avg_tok:.1f} | Truncated@{max_new_tokens}: {trunc}/{n}")
    for k, v in cats.most_common():
        print(f"  {k:<26} {v:>4} ({100.0 * v / max(1, n):.1f}%)")

    before_map: dict[str, dict] = {}
    if before_path and os.path.exists(before_path):
        with open(before_path, "r", encoding="utf-8") as fh:
            before_map = {r["task_id"]: r for r in (json.loads(l) for l in fh if l.strip())}

    lib_n, lib_after, lib_before = Counter(), Counter(), Counter()
    for r in rows:
        for lib in parse_libs(r["libs"]):
            lib_n[lib] += 1
            lib_after[lib] += int(r["passed"])
            if r["task_id"] in before_map:
                lib_before[lib] += int(before_map[r["task_id"]]["passed"])

    print("\nTop Libraries:")
    for lib, cnt in lib_n.most_common(12):
        if before_map:
            print(
                f"  {lib:<14} {lib_before[lib]:>2}/{cnt:<3} ({100*lib_before[lib]/cnt:4.1f}%) -> "
                f"{lib_after[lib]:>2}/{cnt:<3} ({100*lib_after[lib]/cnt:4.1f}%) [{lib_after[lib]-lib_before[lib]:+d}]"
            )
        else:
            print(f"  {lib:<14} {lib_after[lib]:>2}/{cnt:<3} ({100*lib_after[lib]/cnt:4.1f}%)")

    rt = [r for r in rows if r["status"] == "runtime_error"]
    if rt:
        exc = Counter((r.get("error") or "unknown").strip().splitlines()[-1].split(":")[0][:35] for r in rt)
        print("Top runtime exceptions:", exc.most_common(8))

    if before_map:
        shared = [tid for tid in before_map if tid in by_tid]
        bp = sum(int(before_map[k]["passed"]) for k in shared)
        ap = sum(int(by_tid[k]["passed"]) for k in shared)
        gained = [k for k in shared if not before_map[k]["passed"] and by_tid[k]["passed"]]
        lost = [k for k in shared if before_map[k]["passed"] and not by_tid[k]["passed"]]
        print(f"\nBefore vs After ({len(shared)} shared):")
        if has_two_turn:
            t1s = sum(int(by_tid[k].get("turn1_passed", by_tid[k]["passed"])) for k in shared)
            print(f"  Turn-1: {bp}/{len(shared)} ({100*bp/len(shared):.1f}%) -> {t1s}/{len(shared)} ({100*t1s/len(shared):.1f}%) [{t1s-bp:+d}]")
            print(f"  2-Turn: {bp}/{len(shared)} ({100*bp/len(shared):.1f}%) -> {ap}/{len(shared)} ({100*ap/len(shared):.1f}%) [{ap-bp:+d}]")
        else:
            print(f"  Pass@{eval_k}: {bp}/{len(shared)} ({100*bp/len(shared):.1f}%) -> {ap}/{len(shared)} ({100*ap/len(shared):.1f}%) [{ap-bp:+d}]")
        print(f"  Flips : +{len(gained)} gained / -{len(lost)} regressed")
    print(f"Saved report -> {report_path}")


def _extract_gen_stats(gen_ids: torch.Tensor, tokenizer: Any, max_new_tokens: int) -> tuple[str, int, bool]:
    eos_id = tokenizer.eos_token_id
    pad_id = tokenizer.pad_token_id
    eos_hits = (gen_ids == eos_id).nonzero(as_tuple=True)[0]
    if len(eos_hits) > 0:
        n_tok = int(eos_hits[0].item()) + 1
    elif pad_id is not None:
        n_tok = int((gen_ids != pad_id).sum().item())
    else:
        n_tok = int(len(gen_ids))
    hit_limit = len(eos_hits) == 0 and n_tok >= max_new_tokens
    comp = tokenizer.decode(gen_ids, skip_special_tokens=True)
    return comp, n_tok, hit_limit


def build_repair_feedback_prompt(
    status: str,
    error_msg: str,
    repair_mode: str = "blind_assertions",
) -> str:
    """Format Docker-free subprocess execution feedback for Turn-2 self-repair."""
    if repair_mode == "blind_assertions" and status == "assertion_error":
        return (
            "Your previous solution failed hidden unit test assertions (`status=assertion_error`). "
            "Re-read the prompt carefully: check exact return types/tuple structure, sorting, "
            "edge-case validation / ValueError exceptions, DataFrame columns/index rules, and plot labels. "
            "Output ONLY the complete corrected Python implementation inside one ```python code block."
        )
    tail = (error_msg or status or "Execution failed").strip()[-600:]
    return (
        f"Your previous solution failed execution in Python (`status={status}`).\n"
        f"Execution error:\n```\n{tail}\n```\n"
        "Fix the root cause (including any missing imports or invalid edge cases) and output ONLY the "
        "complete corrected Python implementation inside one ```python code block."
    )


def _grade_multi_rollouts(
    comps: list[str],
    hits: list[bool],
    toks: list[int],
    task: dict,
    timeout_s: float,
) -> dict:
    statuses: list[str] = []
    preps: list[str] = []
    errs: list[str] = []
    sols: list[str] = []
    for comp, hit, n_tok in zip(comps, hits, toks):
        row = _grade_eval_completion(comp, task, hit, n_tok, timeout_s)
        statuses.append(row["status"])
        preps.append(row["prep_status"])
        errs.append(row["error"])
        sols.append(row["solution"])
    passes = sum(1 for st in statuses if st == "passed")
    first_pass_idx = next((i for i, st in enumerate(statuses) if st == "passed"), 0)
    return {
        "task_id": task["task_id"],
        "libs": task["libs"],
        "passed": passes > 0,
        "passes": passes,
        "k": len(comps),
        "status": "passed" if passes > 0 else statuses[0],
        "prep_status": preps[first_pass_idx],
        "hit_token_limit": any(hits),
        "gen_tokens": round(sum(toks) / max(1, len(toks)), 1),
        "rollout_statuses": statuses,
        "error": "" if passes > 0 else errs[0],
        "solution": sols[first_pass_idx],
    }


def _grade_eval_completion(
    comp: str,
    task: dict,
    hit_limit: bool,
    n_tok: int,
    timeout_s: float,
) -> dict:
    sol, prep, _ = prepare_unittest_solution(comp, task["code_prompt"], task["entry_point"])
    if prep in ("syntax_error", "missing_entry_point"):
        status, err = ("truncated_at_max_tokens" if hit_limit else prep), prep
    else:
        res = run_unittest_suite(sol, task["test"], timeout_s=timeout_s)
        status, err = res.status, (res.error_msg or "")
    ok = status == "passed"
    return {
        "task_id": task["task_id"],
        "libs": task["libs"],
        "passed": ok,
        "status": status,
        "prep_status": prep,
        "hit_token_limit": hit_limit,
        "gen_tokens": n_tok,
        "error": err,
        "solution": sol,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="2-GPU parallel BigCodeBench-Instruct evaluator.")
    parser.add_argument("--model-dir", default=DEFAULT_MODEL)
    parser.add_argument("--lora-dir", default=None)
    parser.add_argument("--out-dir", default=DEFAULT_OUT_DIR)
    parser.add_argument("--ids-file", default=DEFAULT_IDS_FILE)
    parser.add_argument("--tag", default="baseline_1.5b")
    parser.add_argument("--limit", type=int, default=150)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=4, help="Prompts to generate in parallel per GPU step")
    parser.add_argument("--eval-workers", type=int, default=2, help="Parallel CPU subprocesses overlapping GPU gen")
    parser.add_argument("--k", type=int, default=1, help="Rollouts per task (1=greedy Pass@1; >1=sampling Pass@k)")
    parser.add_argument("--max-turns", type=int, default=1, help="1=single-shot; 2=Docker-free sandbox self-repair")
    parser.add_argument(
        "--repair-mode",
        choices=["blind_assertions", "full_traceback"],
        default="blind_assertions",
        help="Feedback policy for Turn-2 self-repair",
    )
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--timeout", type=float, default=12.0)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--merge", action="store_true")
    parser.add_argument("--before", default=None, help="Optional baseline JSONL for before-vs-after diff on --merge")
    args = parser.parse_args()

    if args.k > 1 and args.max_turns > 1:
        raise SystemExit("Use either --k > 1 (Pass@k) or --max-turns 2 (2-turn repair), not both together.")

    os.makedirs(args.out_dir, exist_ok=True)
    if args.prepare:
        prepare_verified_ids(args.model_dir, args.ids_file, limit=args.limit, seed=args.seed, timeout_s=args.timeout)
        return
    if args.merge:
        summarize_and_merge(
            args.out_dir, args.tag, args.num_shards, args.ids_file,
            before_path=args.before, max_new_tokens=args.max_new_tokens,
        )
        return

    if not torch.cuda.is_available():
        raise SystemExit(
            f"CUDA GPU not visible inside eval process (CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')}). "
            "Make sure Kaggle Accelerator is set to GPU T4 x2."
        )
    torch.cuda.set_device(0)

    wanted = json.load(open(args.ids_file, "r", encoding="utf-8"))
    my_ids = wanted[args.shard :: args.num_shards]
    by_id = {r["task_id"]: r for r in load_dataset("bigcode/bigcodebench", split="v0.1.4")}
    tasks = [by_id[tid] for tid in my_ids if tid in by_id]

    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, padding_side="left")
    if tokenizer.padding_side != "left":
        tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    dtype = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
    model = AutoModelForCausalLM.from_pretrained(
        args.model_dir, torch_dtype=dtype, device_map={"": 0}, low_cpu_mem_usage=True
    )
    if args.lora_dir:
        model = PeftModel.from_pretrained(model, args.lora_dir)
    model.eval()
    print(
        f"[Shard {args.shard}/{args.num_shards}] CUDA GPU ready: {torch.cuda.get_device_name(0)} "
        f"(CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')}) | evaluating {len(tasks)} tasks "
        f"(batch={args.batch_size}, lora={args.lora_dir})",
        flush=True,
    )

    sp = shard_path(args.out_dir, args.tag, args.shard)
    bs = max(1, args.batch_size)
    max_pending = max(4, bs * 2)
    t0 = time.monotonic()

    if args.max_turns == 1:
        passed, done = 0, 0
        with open(sp, "w", encoding="utf-8") as fh, ThreadPoolExecutor(max_workers=max(1, args.eval_workers)) as pool:
            pending: deque = deque()

            def _drain_one(wait: bool) -> bool:
                nonlocal passed, done
                if not pending:
                    return False
                if not wait and not pending[0].done():
                    return False
                row = pending.popleft().result()
                done += 1
                if row["passed"]:
                    passed += 1
                fh.write(json.dumps(row) + "\n")
                fh.flush()
                if done % 10 == 0 or done == len(tasks):
                    print(
                        f"[Shard {args.shard}] {done}/{len(tasks)} | passed={passed}/{done} | {time.monotonic()-t0:.0f}s",
                        flush=True,
                    )
                return True

            for start in range(0, len(tasks), bs):
                while len(pending) >= max_pending:
                    _drain_one(wait=True)
                chunk = tasks[start : start + bs]
                prompt_strs = [
                    tokenizer.apply_chat_template(
                        [{"role": "user", "content": build_instruct_chat_prompt(t["instruct_prompt"])}],
                        tokenize=False,
                        add_generation_prompt=True,
                    )
                    for t in chunk
                ]
                inputs = tokenizer(prompt_strs, return_tensors="pt", padding=True).to(model.device)
                p_len = inputs["input_ids"].shape[1]

                gen_kwargs = {
                    **inputs,
                    "max_new_tokens": args.max_new_tokens,
                    "pad_token_id": tokenizer.pad_token_id,
                    "eos_token_id": tokenizer.eos_token_id,
                }
                if args.k > 1:
                    gen_kwargs.update({"do_sample": True, "temperature": 0.8, "top_p": 0.95, "num_return_sequences": args.k})
                else:
                    gen_kwargs["do_sample"] = False

                with torch.no_grad():
                    outs = model.generate(**gen_kwargs)

                for row_idx, task in enumerate(chunk):
                    if args.k > 1:
                        seqs = outs[row_idx * args.k : (row_idx + 1) * args.k]
                        parsed = [_extract_gen_stats(seq[p_len:], tokenizer, args.max_new_tokens) for seq in seqs]
                        comps = [x[0] for x in parsed]
                        toks = [x[1] for x in parsed]
                        hits = [x[2] for x in parsed]
                        pending.append(pool.submit(_grade_multi_rollouts, comps, hits, toks, task, args.timeout))
                    else:
                        comp, n_tok, hit_limit = _extract_gen_stats(outs[row_idx][p_len:], tokenizer, args.max_new_tokens)
                        pending.append(pool.submit(_grade_eval_completion, comp, task, hit_limit, n_tok, args.timeout))

                while _drain_one(wait=False):
                    pass

            while pending:
                _drain_one(wait=True)
    else:
        # 2-Turn Docker-free execution self-repair
        turn1_records: list[dict] = []
        with ThreadPoolExecutor(max_workers=max(1, args.eval_workers)) as pool:
            for start in range(0, len(tasks), bs):
                chunk = tasks[start : start + bs]
                prompt_strs = [
                    tokenizer.apply_chat_template(
                        [{"role": "user", "content": build_instruct_chat_prompt(t["instruct_prompt"])}],
                        tokenize=False,
                        add_generation_prompt=True,
                    )
                    for t in chunk
                ]
                inputs = tokenizer(prompt_strs, return_tensors="pt", padding=True).to(model.device)
                p_len = inputs["input_ids"].shape[1]
                with torch.no_grad():
                    outs = model.generate(
                        **inputs,
                        max_new_tokens=args.max_new_tokens,
                        do_sample=False,
                        pad_token_id=tokenizer.pad_token_id,
                        eos_token_id=tokenizer.eos_token_id,
                    )
                futs = []
                comps_t1 = []
                for row_idx, task in enumerate(chunk):
                    comp, n_tok, hit_limit = _extract_gen_stats(outs[row_idx][p_len:], tokenizer, args.max_new_tokens)
                    comps_t1.append(comp)
                    futs.append(pool.submit(_grade_eval_completion, comp, task, hit_limit, n_tok, args.timeout))
                for task, comp1, fut in zip(chunk, comps_t1, futs):
                    row1 = fut.result()
                    turn1_records.append({"task": task, "comp1": comp1, "row": row1})

            t1_ok = sum(1 for rec in turn1_records if rec["row"]["passed"])
            print(f"[Shard {args.shard}] Turn-1 done: {t1_ok}/{len(turn1_records)} | {time.monotonic()-t0:.0f}s", flush=True)

            fail_indices = [i for i, rec in enumerate(turn1_records) if not rec["row"]["passed"]]
            for start in range(0, len(fail_indices), bs):
                batch_idx = fail_indices[start : start + bs]
                t2_prompts = []
                for idx in batch_idx:
                    rec = turn1_records[idx]
                    r1 = rec["row"]
                    msgs = [
                        {"role": "user", "content": build_instruct_chat_prompt(rec["task"]["instruct_prompt"])},
                        {"role": "assistant", "content": rec["comp1"]},
                        {"role": "user", "content": build_repair_feedback_prompt(r1["status"], r1["error"], args.repair_mode)},
                    ]
                    t2_prompts.append(tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))
                inputs = tokenizer(t2_prompts, return_tensors="pt", padding=True).to(model.device)
                p_len = inputs["input_ids"].shape[1]
                with torch.no_grad():
                    outs = model.generate(
                        **inputs,
                        max_new_tokens=args.max_new_tokens,
                        do_sample=False,
                        pad_token_id=tokenizer.pad_token_id,
                        eos_token_id=tokenizer.eos_token_id,
                    )
                futs = []
                for row_idx, idx in enumerate(batch_idx):
                    comp2, n_tok2, hit2 = _extract_gen_stats(outs[row_idx][p_len:], tokenizer, args.max_new_tokens)
                    futs.append((idx, pool.submit(_grade_eval_completion, comp2, turn1_records[idx]["task"], hit2, n_tok2, args.timeout)))
                for idx, fut in futs:
                    r1 = turn1_records[idx]["row"]
                    r2 = fut.result()
                    turn1_records[idx]["row"] = {
                        **r2,
                        "turn1_passed": False,
                        "turn1_status": r1["status"],
                        "turn1_gen_tokens": r1["gen_tokens"],
                        "turns_used": 2,
                    }

        with open(sp, "w", encoding="utf-8") as fh:
            for rec in turn1_records:
                row = rec["row"]
                if "turn1_passed" not in row:
                    row = {**row, "turn1_passed": True, "turn1_status": "passed", "turn1_gen_tokens": row["gen_tokens"], "turns_used": 1}
                fh.write(json.dumps(row) + "\n")
        t2_ok = sum(1 for rec in turn1_records if rec["row"]["passed"])
        print(f"[Shard {args.shard}] Turn-2 done: {t2_ok}/{len(turn1_records)} | {time.monotonic()-t0:.0f}s", flush=True)

    if args.num_shards == 1:
        summarize_and_merge(
            args.out_dir, args.tag, 1, args.ids_file,
            before_path=args.before, max_new_tokens=args.max_new_tokens,
        )


if __name__ == "__main__":
    main()
