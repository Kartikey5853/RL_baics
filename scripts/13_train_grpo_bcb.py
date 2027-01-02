"""Train Qwen2.5-Coder-1.5B-Instruct with Dr. GRPO on calibrated BigCodeBench-style tasks."""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from typing import Any

import torch
from datasets import load_dataset
from huggingface_hub import snapshot_download
from peft import LoraConfig, PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, TrainerCallback
from trl import GRPOConfig, GRPOTrainer

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from gym_env.unittest_sandbox import make_unittest_trl_reward_func

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_MODEL_DIR = "Qwen/Qwen2.5-Coder-1.5B-Instruct"
DEFAULT_TRAIN_FILE = os.path.join(ROOT_DIR, "data", "custom_bcb_all_goldilocks_train.jsonl")


class JsonlMetricsCallback(TrainerCallback):
    """Persist TRL step metrics to JSONL on rank 0 and print concise live progress."""

    def __init__(self, log_path: str) -> None:
        self.log_path = log_path
        if int(os.environ.get("RANK", "0")) == 0:
            os.makedirs(os.path.dirname(os.path.abspath(log_path)), exist_ok=True)
            with open(self.log_path, "w", encoding="utf-8"):
                pass

    def on_log(self, args, state, control, logs=None, **kwargs) -> None:
        if not logs or not state.is_world_process_zero:
            return
        entry = {"step": int(state.global_step), "epoch": state.epoch, **logs}
        with open(self.log_path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry) + "\n")
        if "reward" in logs or "gym/exact_pass_rate" in logs:
            rw = logs.get("reward", logs.get("rewards/unittest_gym_binary/mean", 0.0))
            pr = logs.get("gym/exact_pass_rate", 0.0)
            kl = logs.get("kl", 0.0)
            print(
                f"[Step {int(state.global_step)}] epoch={state.epoch:.2f} | "
                f"pass_rate={pr:.3f} | reward={rw:.3f} | kl={kl:.4f}",
                flush=True,
            )


def load_bcb_train_dataset(train_file: str):
    """Load Goldilocks JSONL keeping only the clean columns needed by GRPO + reward."""
    ds = load_dataset("json", data_files=train_file, split="train")
    wanted = [c for c in ("prompt", "test", "code_prompt", "entry_point", "task_id") if c in ds.column_names]
    return ds.select_columns(wanted)


def default_merged_init_dir(output_dir: str, run_name: str) -> str:
    return f"{output_dir}_{run_name}_init_merged"


def prepare_merged_init_model(base_model_dir: str, init_adapter_dir: str, merged_dir: str) -> str:
    """Merge a prior-stage LoRA adapter into base weights for continual GRPO (policy + KL ref)."""
    done_marker = os.path.join(merged_dir, ".merge_done")
    if os.path.isfile(done_marker) and os.path.isfile(os.path.join(merged_dir, "config.json")):
        return merged_dir

    os.makedirs(merged_dir, exist_ok=True)
    use_cuda = torch.cuda.is_available()
    load_dtype = (
        (torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16)
        if use_cuda
        else torch.float32
    )
    print(f"Merging init adapter {init_adapter_dir} into {base_model_dir} -> {merged_dir}...", flush=True)
    base_kwargs: dict[str, Any] = {"torch_dtype": load_dtype, "low_cpu_mem_usage": True}
    if use_cuda:
        base_kwargs["device_map"] = {"": 0}
    base_model = AutoModelForCausalLM.from_pretrained(base_model_dir, **base_kwargs)
    peft_model = PeftModel.from_pretrained(base_model, init_adapter_dir)
    merged_model = peft_model.merge_and_unload()
    if not use_cuda:
        merged_model = merged_model.to(torch.float16)
    merged_model.save_pretrained(merged_dir, safe_serialization=True)

    tok_src = (
        init_adapter_dir
        if os.path.isfile(os.path.join(init_adapter_dir, "tokenizer_config.json"))
        else base_model_dir
    )
    tok = AutoTokenizer.from_pretrained(tok_src, padding_side="left", truncation_side="left")
    tok.save_pretrained(merged_dir)

    del merged_model, peft_model, base_model
    gc.collect()
    if use_cuda:
        torch.cuda.empty_cache()

    with open(done_marker, "w", encoding="utf-8") as fh:
        fh.write(f"{init_adapter_dir}\n")
    print(f"Merged continual-RL base saved to: {merged_dir}", flush=True)
    return merged_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Qwen 1.5B with Dr. GRPO on custom BCB unittest tasks.")
    parser.add_argument("--model-dir", default=DEFAULT_MODEL_DIR)
    parser.add_argument("--train-file", default=DEFAULT_TRAIN_FILE)
    parser.add_argument("--output-dir", default=os.path.join(ROOT_DIR, "checkpoints", "grpo_1.5b_bcb"))
    parser.add_argument("--run-name", default="dr_grpo")
    parser.add_argument("--reward-mode", choices=["binary", "shaped"], default="binary")
    parser.add_argument("--loss-type", choices=["dr_grpo", "dapo", "grpo"], default="dr_grpo")
    parser.add_argument("--scale-rewards", choices=["none", "group", "batch"], default="none")
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--beta", type=float, default=0.001)
    parser.add_argument("--epochs", type=float, default=3.0)
    parser.add_argument("--num-generations", type=int, default=8)
    parser.add_argument("--num-iterations", type=int, default=2)
    parser.add_argument("--max-completion-length", type=int, default=512)
    parser.add_argument("--per-device-batch-size", type=int, default=2)
    parser.add_argument("--steps-per-generation", type=int, default=4)
    parser.add_argument("--grad-accum-steps", type=int, default=4)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--timeout", type=float, default=12.0)
    parser.add_argument("--reward-workers", type=int, default=4)
    parser.add_argument("--use-4bit", action="store_true", help="Load base in 4-bit NF4 instead of fp16/bf16")
    parser.add_argument("--save-steps", type=int, default=25)
    parser.add_argument("--resume-from-checkpoint", default=None)
    parser.add_argument(
        "--init-adapter",
        default=None,
        help="Optional prior-stage LoRA adapter to merge into base weights before Stage-2 LoRA GRPO",
    )
    parser.add_argument(
        "--merged-init-dir",
        default=None,
        help="Directory for merged --init-adapter weights (defaults inside output dir)",
    )
    parser.add_argument("--precache", action="store_true", help="Pre-download model/tokenizer before DDP launch")
    parser.add_argument("--smoke", action="store_true", help="Run 2 optimizer steps to verify VRAM & speed")
    args = parser.parse_args()

    merged_dir = args.merged_init_dir or default_merged_init_dir(args.output_dir, args.run_name)

    if args.precache:
        if not os.path.isdir(args.model_dir):
            snapshot_download(repo_id=args.model_dir)
        AutoTokenizer.from_pretrained(args.model_dir)
        if args.init_adapter:
            prepare_merged_init_model(args.model_dir, args.init_adapter, merged_dir)
        print(f"Pre-cached {args.model_dir}", flush=True)
        return

    if not torch.cuda.is_available():
        raise SystemExit("CUDA GPU is required for GRPO training.")

    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    is_main = int(os.environ.get("RANK", "0")) == 0

    model_source = args.model_dir
    if args.init_adapter:
        done_marker = os.path.join(merged_dir, ".merge_done")
        if is_main:
            prepare_merged_init_model(args.model_dir, args.init_adapter, merged_dir)
        else:
            deadline = time.monotonic() + 300.0
            while not os.path.isfile(done_marker):
                if time.monotonic() > deadline:
                    raise TimeoutError(f"Timed out waiting for merged init model at {merged_dir}")
                time.sleep(0.5)
        model_source = merged_dir

    torch.cuda.set_device(local_rank)

    compute_dtype = torch.bfloat16 if torch.cuda.get_device_capability(local_rank)[0] >= 8 else torch.float16
    use_bf16 = compute_dtype == torch.bfloat16
    if is_main:
        print(
            f"GPU: {torch.cuda.get_device_name(local_rank)} x{world_size} | dtype={compute_dtype} "
            f"| 4-bit={args.use_4bit} | model={model_source}",
            flush=True,
        )

    tokenizer = AutoTokenizer.from_pretrained(model_source, padding_side="left", truncation_side="left")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    train_ds = load_bcb_train_dataset(args.train_file)
    if is_main:
        print(f"Loaded {len(train_ds)} Goldilocks training tasks from {args.train_file}", flush=True)

    bnb_config = None
    model_init_kwargs: dict[str, Any] = {"low_cpu_mem_usage": True}
    if args.use_4bit:
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=compute_dtype,
        )
    else:
        model_init_kwargs["torch_dtype"] = compute_dtype

    lora_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )

    run_dir = f"{args.output_dir}_{args.run_name}"
    metrics_path = os.path.join(ROOT_DIR, "outputs", f"grpo_bcb_{args.run_name}_metrics.jsonl")

    grpo_config = GRPOConfig(
        output_dir=run_dir,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_steps=0.1,
        num_train_epochs=args.epochs,
        max_steps=2 if args.smoke else -1,
        per_device_train_batch_size=args.per_device_batch_size,
        gradient_accumulation_steps=args.grad_accum_steps,
        steps_per_generation=args.steps_per_generation,
        num_generations=args.num_generations,
        num_iterations=args.num_iterations,
        max_completion_length=args.max_completion_length,
        temperature=0.8,
        top_p=0.95,
        beta=args.beta,
        loss_type=args.loss_type,
        scale_rewards=args.scale_rewards,
        mask_truncated_completions=True,
        bf16=use_bf16,
        fp16=not use_bf16,
        optim="paged_adamw_8bit" if args.use_4bit else "adamw_torch",
        logging_steps=1,
        save_steps=args.save_steps,
        save_total_limit=3,
        report_to="none",
        remove_unused_columns=False,
        model_init_kwargs=model_init_kwargs,
        seed=42,
    )

    reward_fn = make_unittest_trl_reward_func(
        mode=args.reward_mode,
        timeout_s=args.timeout,
        max_workers=args.reward_workers,
    )

    trainer = GRPOTrainer(
        model=model_source,
        reward_funcs=reward_fn,
        args=grpo_config,
        train_dataset=train_ds,
        processing_class=tokenizer,
        quantization_config=bnb_config,
        peft_config=lora_config,
        callbacks=[JsonlMetricsCallback(metrics_path)],
    )

    if is_main:
        print(
            f"\nStarting BCB GRPO ({'SMOKE 2 steps' if args.smoke else f'{args.epochs} epochs'}) | "
            f"world_size={world_size} | loss={args.loss_type} | reward={args.reward_mode} | "
            f"G={args.num_generations} | mu={args.num_iterations} | lr={args.lr} | beta={args.beta}",
            flush=True,
        )
    t0 = time.monotonic()
    resume_ckpt: bool | str | None = args.resume_from_checkpoint
    if isinstance(resume_ckpt, str) and resume_ckpt.lower() in ("true", "1", "latest"):
        resume_ckpt = True
    trainer.train(resume_from_checkpoint=resume_ckpt)
    elapsed = time.monotonic() - t0

    final_adapter_dir = os.path.join(run_dir, "final_adapter")
    trainer.save_model(final_adapter_dir)
    if trainer.is_world_process_zero():
        tokenizer.save_pretrained(final_adapter_dir)
        peak_vram = torch.cuda.max_memory_allocated(local_rank) / (1024**3)
        print(f"\nFinished in {elapsed:.1f}s | Peak VRAM/GPU: {peak_vram:.2f} GiB", flush=True)
        print(f"Saved final LoRA adapter to: {final_adapter_dir}", flush=True)
        print(f"Metrics log written to     : {metrics_path}", flush=True)


if __name__ == "__main__":
    main()
