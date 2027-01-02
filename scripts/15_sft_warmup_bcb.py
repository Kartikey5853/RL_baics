"""Fast 2-GPU RFT/SFT warmup on verified custom BCB tasks before Stage-2 Dr. GRPO."""

from __future__ import annotations

import argparse
import gc
import importlib.util
import json
import os
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any

import torch
from peft import LoraConfig, get_peft_model
from torch.utils.data import Dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    Trainer,
    TrainingArguments,
)

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT_DIR)

from gym_env.unittest_sandbox import (
    build_instruct_chat_prompt,
    is_prompt_contaminated,
    verify_task_quality,
)


def _load_script_module(mod_name: str, filename: str):
    path = os.path.join(ROOT_DIR, "scripts", filename)
    spec = importlib.util.spec_from_file_location(mod_name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


calib_mod = _load_script_module("calib_custom_bcb_sft", "12_calibrate_custom_bcb.py")
grpo_mod = _load_script_module("train_grpo_bcb_sft", "13_train_grpo_bcb.py")


def build_clean_sft_examples(
    inputs: list[str],
    cache_path: str,
    exclude_paths: list[str] | None = None,
    replay_path: str | None = None,
    max_replay: int = 60,
    timeout_s: float = 12.0,
    workers: int = 4,
    skip_verify: bool = False,
) -> list[dict]:
    """Load, decontaminate, verify canonical solutions, mix replay, and cache cleanly."""
    done_flag = f"{cache_path}.done"
    if os.path.isfile(done_flag) and os.path.isfile(cache_path):
        with open(cache_path, "r", encoding="utf-8") as fh:
            return [json.loads(ln) for ln in fh if ln.strip()]

    candidates = calib_mod.load_multi_json(inputs)
    excluded = calib_mod.load_excluded_task_ids(exclude_paths)
    if excluded:
        candidates = [t for t in candidates if str(t.get("task_id", "")) not in excluded]

    replay_tasks: list[dict] = []
    if replay_path and os.path.isfile(replay_path) and max_replay > 0:
        pool = calib_mod.load_multi_json(replay_path)
        rng = random.Random(42)
        chosen = rng.sample(pool, min(max_replay, len(pool)))
        replay_tasks.extend(chosen)

    seen_ids = set()
    merged: list[dict] = []
    for row in candidates + replay_tasks:
        tid = str(row.get("task_id", ""))
        if not row.get("canonical_solution") or (tid and tid in seen_ids):
            continue
        if tid:
            seen_ids.add(tid)
        merged.append(row)

    if skip_verify:
        verified = merged
    else:
        eval_sets, eval_grams = calib_mod.load_eval_fingerprints()
        decontam = [
            t
            for t in merged
            if is_prompt_contaminated(
                calib_mod.strip_prompt_boilerplate(t["instruct_prompt"]),
                eval_sets,
                eval_grams,
            )
            is None
        ]

        def _verify_one(t: dict) -> tuple[dict, bool]:
            res = verify_task_quality(
                code_prompt=t["code_prompt"],
                canonical_solution=t["canonical_solution"],
                test_code=t["test"],
                entry_point=t.get("entry_point", "task_func"),
                timeout_s=timeout_s,
                min_tests=2,
            )
            return t, res.ok

        verified = []
        with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
            for task, ok in pool.map(_verify_one, decontam):
                if ok:
                    verified.append(task)

    os.makedirs(os.path.dirname(os.path.abspath(cache_path)), exist_ok=True)
    with open(cache_path, "w", encoding="utf-8") as fh:
        for row in verified:
            fh.write(json.dumps(row) + "\n")
    with open(done_flag, "w", encoding="utf-8") as fh:
        fh.write(f"{len(verified)}\n")
    print(f"Prepared {len(verified)}/{len(merged)} verified clean SFT tasks -> {cache_path}", flush=True)
    return verified


class SftCodeDataset(Dataset):
    """Tokenized instruction -> Python solution dataset with prompt tokens masked to -100."""

    def __init__(self, tasks: list[dict], tokenizer: Any, max_seq_len: int = 1024) -> None:
        self.samples: list[dict[str, list[int]]] = []
        for task in tasks:
            user_content = build_instruct_chat_prompt(task["instruct_prompt"])
            code = f"{task['code_prompt'].strip()}\n{task['canonical_solution'].rstrip()}"
            assistant_content = f"```python\n{code}\n```"

            prompt_msgs = [{"role": "user", "content": user_content}]
            full_msgs = prompt_msgs + [{"role": "assistant", "content": assistant_content}]

            prompt_str = tokenizer.apply_chat_template(
                prompt_msgs, tokenize=False, add_generation_prompt=True
            )
            full_str = tokenizer.apply_chat_template(
                full_msgs, tokenize=False, add_generation_prompt=False
            )

            p_ids = tokenizer(prompt_str, add_special_tokens=False)["input_ids"]
            f_ids = tokenizer(full_str, add_special_tokens=False)["input_ids"]
            if len(p_ids) >= max_seq_len:
                continue
            f_ids = f_ids[:max_seq_len]
            if len(f_ids) <= len(p_ids):
                continue
            labels = [-100] * len(p_ids) + f_ids[len(p_ids) :]
            self.samples.append(
                {
                    "input_ids": f_ids,
                    "attention_mask": [1] * len(f_ids),
                    "labels": labels,
                }
            )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict[str, list[int]]:
        return self.samples[idx]


@dataclass
class SftDataCollator:
    """Right-pad variable-length SFT sequences cleanly for causal LM training."""

    pad_token_id: int

    def __call__(self, features: list[dict[str, list[int]]]) -> dict[str, torch.Tensor]:
        max_len = max(len(f["input_ids"]) for f in features)
        input_ids, attn_mask, labels = [], [], []
        for f in features:
            pad_n = max_len - len(f["input_ids"])
            input_ids.append(f["input_ids"] + [self.pad_token_id] * pad_n)
            attn_mask.append(f["attention_mask"] + [0] * pad_n)
            labels.append(f["labels"] + [-100] * pad_n)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attn_mask, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }


def main() -> None:
    parser = argparse.ArgumentParser(description="RFT/SFT warmup on curated custom BCB canonical solutions.")
    parser.add_argument("--model-dir", default="Qwen/Qwen2.5-Coder-1.5B-Instruct")
    parser.add_argument("--init-adapter", default=None)
    parser.add_argument("--init-merged-dir", default=None)
    parser.add_argument("--inputs", nargs="+", required=True)
    parser.add_argument("--exclude-jsonl", nargs="*", default=[])
    parser.add_argument("--replay-file", default=None)
    parser.add_argument("--max-replay", type=int, default=60)
    parser.add_argument("--output-dir", default=os.path.join(ROOT_DIR, "checkpoints", "sft_warmup_1.5b"))
    parser.add_argument("--epochs", type=float, default=1.5)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--per-device-batch-size", type=int, default=2)
    parser.add_argument("--grad-accum-steps", type=int, default=4)
    parser.add_argument("--max-seq-len", type=int, default=1024)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--timeout", type=float, default=12.0)
    parser.add_argument("--verify-workers", type=int, default=4)
    parser.add_argument("--use-4bit", action="store_true")
    parser.add_argument("--skip-verify", action="store_true")
    parser.add_argument("--precache", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    sft_cache = os.path.join(args.output_dir, "sft_verified_cache.jsonl")
    init_merged = args.init_merged_dir or os.path.join(args.output_dir, "init_merged")

    if args.precache:
        if args.init_adapter:
            grpo_mod.prepare_merged_init_model(args.model_dir, args.init_adapter, init_merged)
        build_clean_sft_examples(
            inputs=args.inputs,
            cache_path=sft_cache,
            exclude_paths=args.exclude_jsonl,
            replay_path=args.replay_file,
            max_replay=args.max_replay,
            timeout_s=args.timeout,
            workers=args.verify_workers,
            skip_verify=args.skip_verify,
        )
        return

    if not torch.cuda.is_available():
        raise SystemExit("CUDA GPU is required for SFT warmup.")

    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    is_main = int(os.environ.get("RANK", "0")) == 0
    torch.cuda.set_device(local_rank)

    model_source = args.model_dir
    if args.init_adapter:
        done_marker = os.path.join(init_merged, ".merge_done")
        if is_main:
            grpo_mod.prepare_merged_init_model(args.model_dir, args.init_adapter, init_merged)
        else:
            while not os.path.isfile(done_marker):
                time.sleep(0.5)
        model_source = init_merged

    if is_main:
        tasks = build_clean_sft_examples(
            inputs=args.inputs,
            cache_path=sft_cache,
            exclude_paths=args.exclude_jsonl,
            replay_path=args.replay_file,
            max_replay=args.max_replay,
            timeout_s=args.timeout,
            workers=args.verify_workers,
            skip_verify=args.skip_verify,
        )
    else:
        while not os.path.isfile(f"{sft_cache}.done"):
            time.sleep(0.5)
        with open(sft_cache, "r", encoding="utf-8") as fh:
            tasks = [json.loads(ln) for ln in fh if ln.strip()]

    tokenizer = AutoTokenizer.from_pretrained(model_source)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    dataset = SftCodeDataset(tasks, tokenizer, max_seq_len=args.max_seq_len)
    if len(dataset) == 0:
        raise RuntimeError("No valid SFT examples built after tokenization.")
    if is_main:
        print(f"SFT Warmup dataset ready: {len(dataset)} sequences | model={model_source}", flush=True)

    compute_dtype = torch.bfloat16 if torch.cuda.get_device_capability(local_rank)[0] >= 8 else torch.float16
    use_bf16 = compute_dtype == torch.bfloat16
    model_kwargs: dict[str, Any] = {"low_cpu_mem_usage": True}
    if args.use_4bit:
        model_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=compute_dtype,
        )
        model_kwargs["device_map"] = {"": local_rank}
    else:
        model_kwargs["torch_dtype"] = compute_dtype

    base = AutoModelForCausalLM.from_pretrained(model_source, **model_kwargs)
    lora_cfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(base, lora_cfg)

    train_args = TrainingArguments(
        output_dir=args.output_dir,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_steps=0.1,
        num_train_epochs=args.epochs,
        max_steps=2 if args.smoke else -1,
        per_device_train_batch_size=args.per_device_batch_size,
        gradient_accumulation_steps=args.grad_accum_steps,
        bf16=use_bf16,
        fp16=not use_bf16,
        logging_steps=5,
        save_strategy="no",
        report_to="none",
        remove_unused_columns=False,
        ddp_find_unused_parameters=False,
        seed=42,
    )

    trainer = Trainer(
        model=model,
        args=train_args,
        train_dataset=dataset,
        data_collator=SftDataCollator(pad_token_id=tokenizer.pad_token_id),
    )
    t0 = time.monotonic()
    trainer.train()

    adapter_dir = os.path.join(args.output_dir, "final_adapter")
    trainer.save_model(adapter_dir)
    if trainer.is_world_process_zero():
        tokenizer.save_pretrained(adapter_dir)
        print(f"SFT warmup finished in {time.monotonic() - t0:.1f}s -> {adapter_dir}", flush=True)


if __name__ == "__main__":
    main()
