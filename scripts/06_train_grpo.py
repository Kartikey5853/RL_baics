"""Step 4: Train Qwen2.5-Coder-1.5B-Instruct with 4-bit QLoRA GRPO in our Coding Gym."""

import argparse
import json
import os
import sys
import time
from typing import Any

import torch
from datasets import load_dataset
from peft import LoraConfig
from transformers import AutoTokenizer, BitsAndBytesConfig, TrainerCallback
from trl import GRPOConfig, GRPOTrainer

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from gym_env import compute_reward
from gym_env.rewards import _completion_to_text

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_MODEL_DIR = os.path.join(ROOT_DIR, "models", "qwen2.5-coder-1.5b")
DEFAULT_TRAIN_PATH = os.path.join(ROOT_DIR, "data", "kodcode_goldilocks_train.jsonl")


class JsonlMetricsCallback(TrainerCallback):
    """Persist every TRL log event to JSONL so reward/KL/length curves are inspectable."""

    def __init__(self, log_path: str) -> None:
        self.log_path = log_path
        os.makedirs(os.path.dirname(log_path), exist_ok=True)
        with open(self.log_path, "w", encoding="utf-8"):
            pass

    def on_log(self, args, state, control, logs=None, **kwargs) -> None:
        if not logs:
            return
        entry = {"step": int(state.global_step), "epoch": state.epoch, **logs}
        with open(self.log_path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry) + "\n")


def build_logged_reward_func(mode: str, timeout_s: float = 2.0):
    """Create a verifiable reward function that also logs gym breakdown metrics to TRL."""

    def coding_gym_reward(
        completions: list[Any],
        test_suite: list[str],
        entry_point: list[str | None] | None = None,
        **kwargs: Any,
    ) -> list[float]:
        n = len(completions)
        ep_list = entry_point if entry_point is not None else [None] * n
        log_metric = kwargs.get("log_metric")

        rewards: list[float] = []
        passed_all = 0
        syntax_errors = 0
        timeouts = 0
        cheats = 0
        pass_frac_sum = 0.0

        for comp, suite, ep in zip(completions, test_suite, ep_list):
            text = _completion_to_text(comp)
            res = compute_reward(
                text,
                test_suite=suite,
                entry_point=ep,
                mode=mode,
                timeout_s=timeout_s,
            )
            rewards.append(res.reward)
            if res.status == "passed":
                passed_all += 1
            elif res.status == "syntax_error":
                syntax_errors += 1
            elif res.status == "timeout":
                timeouts += 1
            elif res.status == "blocked_cheat":
                cheats += 1
            pass_frac_sum += res.passed_count / max(1, res.total_count)

        if callable(log_metric) and n > 0:
            log_metric("gym/exact_pass_rate", passed_all / n)
            log_metric("gym/avg_test_pass_frac", pass_frac_sum / n)
            log_metric("gym/syntax_error_rate", syntax_errors / n)
            log_metric("gym/timeout_rate", timeouts / n)
            log_metric("gym/blocked_cheat_rate", cheats / n)

        return rewards

    coding_gym_reward.__name__ = f"coding_gym_{mode}"
    return coding_gym_reward


def print_dataset_token_stats(ds, tokenizer) -> None:
    lengths = []
    for row in ds:
        out = tokenizer.apply_chat_template(row["prompt"], tokenize=True, add_generation_prompt=True)
        ids = out["input_ids"] if hasattr(out, "keys") or isinstance(out, dict) else out
        lengths.append(len(ids))
    lengths.sort()
    mid = lengths[len(lengths) // 2]
    print(
        f"Train tasks: {len(ds)} | Prompt token lengths: "
        f"min={lengths[0]}, median={mid}, max={lengths[-1]}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run 4-bit QLoRA GRPO training in the Coding Gym.")
    parser.add_argument("--model-dir", default=DEFAULT_MODEL_DIR)
    parser.add_argument("--train-file", default=DEFAULT_TRAIN_PATH)
    parser.add_argument("--output-dir", default=os.path.join(ROOT_DIR, "checkpoints", "grpo_qwen2.5_1.5b"))
    parser.add_argument("--reward-mode", choices=["shaped", "binary"], default="shaped")
    parser.add_argument("--beta", type=float, default=0.02, help="KL penalty coefficient (0.0 disables ref check)")
    parser.add_argument("--lr", type=float, default=5e-6)
    parser.add_argument("--epochs", type=float, default=2.0)
    parser.add_argument("--num-generations", type=int, default=4)
    parser.add_argument("--max-completion-length", type=int, default=448)
    parser.add_argument("--per-device-batch-size", type=int, default=1)
    parser.add_argument("--grad-accum-steps", type=int, default=8, help="8 micro-steps = 2 prompts x 4 rollouts/update")
    parser.add_argument("--steps-per-generation", type=int, default=4, help="Generate 4 rollouts (1 prompt) at a time")
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--num-iterations", type=int, default=1, help="Policy updates per rollout batch")
    parser.add_argument("--loss-type", choices=["dapo", "dr_grpo", "grpo"], default="dapo")
    parser.add_argument("--scale-rewards", choices=["group", "batch", "none"], default="group")
    parser.add_argument("--max-baseline-pass-rate", type=float, default=1.0, help="Filter tasks with baseline pass rate <= X")
    parser.add_argument("--no-4bit", action="store_true", help="Train LoRA over fp16/bf16 base (faster on 15GB T4 for 1.5B)")
    parser.add_argument("--run-name", default="", help="Optional custom output/metrics prefix")
    parser.add_argument("--resume-from-checkpoint", default=None)
    parser.add_argument("--save-steps", type=int, default=20)
    parser.add_argument("--smoke", action="store_true", help="Run only 2 optimizer steps to verify VRAM and speed")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("CUDA GPU is required for GRPO training.")

    compute_dtype = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
    use_bf16 = compute_dtype == torch.bfloat16
    print(f"GPU: {torch.cuda.get_device_name(0)} | compute_dtype={compute_dtype} | 4-bit={not args.no_4bit}")

    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, padding_side="left", truncation_side="left")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    train_ds = load_dataset("json", data_files=args.train_file, split="train")
    if args.max_baseline_pass_rate < 1.0 and "baseline_pass_rate" in train_ds.column_names:
        train_ds = train_ds.filter(lambda r: r["baseline_pass_rate"] <= args.max_baseline_pass_rate)
        print(f"Filtered to tasks with baseline_pass_rate <= {args.max_baseline_pass_rate}: {len(train_ds)} tasks")
    print_dataset_token_stats(train_ds, tokenizer)

    bnb_config = None
    model_init_kwargs: dict[str, Any] = {"low_cpu_mem_usage": True}
    if not args.no_4bit:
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

    run_tag = args.run_name or f"{args.reward_mode}"
    run_dir = f"{args.output_dir}_{run_tag}"
    metrics_path = os.path.join(ROOT_DIR, "outputs", f"grpo_{run_tag}_metrics.jsonl")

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
        optim="paged_adamw_8bit",
        logging_steps=1,
        save_steps=args.save_steps,
        save_total_limit=3,
        report_to="none",
        remove_unused_columns=False,
        model_init_kwargs=model_init_kwargs,
        seed=42,
    )

    reward_fn = build_logged_reward_func(mode=args.reward_mode, timeout_s=2.0)

    trainer = GRPOTrainer(
        model=args.model_dir,
        reward_funcs=reward_fn,
        args=grpo_config,
        train_dataset=train_ds,
        processing_class=tokenizer,
        quantization_config=bnb_config,
        peft_config=lora_config,
        callbacks=[JsonlMetricsCallback(metrics_path)],
    )

    print(
        f"\nStarting GRPO ({'SMOKE 2 steps' if args.smoke else f'{args.epochs} epochs'}) | "
        f"run={run_tag} | reward={args.reward_mode} | loss={args.loss_type} | "
        f"scale={args.scale_rewards} | beta={args.beta} | lr={args.lr} | mu={args.num_iterations}"
    )
    t0 = time.monotonic()
    resume_ckpt: bool | str | None = args.resume_from_checkpoint
    if isinstance(resume_ckpt, str) and resume_ckpt.lower() in ("true", "1", "latest"):
        resume_ckpt = True
    trainer.train(resume_from_checkpoint=resume_ckpt)
    elapsed = time.monotonic() - t0

    final_adapter_dir = os.path.join(run_dir, "final_adapter")
    trainer.save_model(final_adapter_dir)
    tokenizer.save_pretrained(final_adapter_dir)

    peak_vram = torch.cuda.max_memory_allocated(0) / (1024**3)
    print(f"\nFinished in {elapsed:.1f}s | Peak VRAM: {peak_vram:.2f} GiB")
    print(f"Saved final LoRA adapter to: {final_adapter_dir}")
    print(f"Metrics log written to     : {metrics_path}")


if __name__ == "__main__":
    main()
