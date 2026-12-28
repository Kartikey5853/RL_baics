"""Step 2: Run held-out baseline coding evaluation (HumanEval+ / MBPP+) + failure taxonomy.

Data Lab discipline: ALWAYS measure your baseline score and inspect actual failure
modes BEFORE writing RL reward shaping or starting training.
"""

import argparse
import ast
import json
import os
import sys
import time
from collections import Counter

import torch
from peft import PeftModel
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from evalplus.data import (
    get_human_eval_plus,
    get_human_eval_plus_hash,
    get_mbpp_plus,
    get_mbpp_plus_hash,
)
from evalplus.eval import PASS
from evalplus.eval._special_oracle import MBPP_OUTPUT_NOT_NONE_TASKS
from evalplus.evaluate import check_correctness, get_groundtruth

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from gym_env.extractor import extract_and_validate

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_MODEL_DIR = os.path.join(ROOT_DIR, "models", "qwen2.5-coder-1.5b")


def build_prompt(task_prompt: str) -> str:
    """Use the exact same prompt template we will use during RL training."""
    return (
        "Complete the following Python problem. Return a self-contained Python "
        "implementation inside a ```python ... ``` code block, preserving the exact "
        "function signature.\n\n"
        f"```python\n{task_prompt.strip()}\n```"
    )


def _prompt_imports(task_prompt: str) -> str:
    """Extract top-level import lines from a benchmark prompt (e.g., typing.List)."""
    try:
        tree = ast.parse(task_prompt)
    except SyntaxError:
        return ""
    lines = task_prompt.splitlines()
    imports = []
    for node in tree.body:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            imports.extend(lines[node.lineno - 1 : node.end_lineno])
    return "\n".join(imports)


def prepare_solution(completion: str, task_prompt: str, entry_point: str) -> tuple[str, str]:
    """Extract clean code; prepend prompt imports or signature if omitted by the model."""
    extracted = extract_and_validate(completion, entry_point=entry_point)
    if extracted.syntax_ok and extracted.has_entry_point:
        prompt_imports = _prompt_imports(task_prompt)
        if prompt_imports:
            missing = [ln for ln in prompt_imports.splitlines() if ln.strip() and ln.strip() not in extracted.code]
            if missing:
                return "\n".join(missing) + "\n\n" + extracted.code, "ok_with_prompt_imports"
        return extracted.code, "ok"

    # Some completions output only the indented body under the prompt signature.
    combined = task_prompt.rstrip() + "\n" + extracted.code
    combined_check = extract_and_validate(combined, entry_point=entry_point)
    if combined_check.syntax_ok and combined_check.has_entry_point:
        return combined_check.code, "ok_prepended_prompt"

    if not extracted.syntax_ok:
        return extracted.code, "syntax_error"
    return extracted.code, "missing_entry_point"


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
    if lora_dir:
        model = PeftModel.from_pretrained(model, lora_dir)
    model.eval()
    return model, tokenizer


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate baseline coding pass@1 on EvalPlus.")
    parser.add_argument("--dataset", choices=["humaneval", "mbpp"], default="humaneval")
    parser.add_argument("--model-dir", default=DEFAULT_MODEL_DIR)
    parser.add_argument("--lora-dir", default=None, help="Optional LoRA adapter path to evaluate after RL")
    parser.add_argument("--limit", type=int, default=0, help="Evaluate only first N problems (0 = all)")
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--no-4bit", action="store_true", help="Load bf16/fp16 instead of 4-bit NF4")
    parser.add_argument("--tag", default="baseline", help="Output filename prefix")
    args = parser.parse_args()

    os.makedirs(os.path.join(ROOT_DIR, "outputs"), exist_ok=True)
    report_path = os.path.join(ROOT_DIR, "outputs", f"{args.tag}_{args.dataset}_report.jsonl")

    if args.dataset == "humaneval":
        problems = get_human_eval_plus()
        dataset_hash = get_human_eval_plus_hash()
        expected_output = get_groundtruth(problems, dataset_hash, [])
    else:
        problems = get_mbpp_plus()
        dataset_hash = get_mbpp_plus_hash()
        expected_output = get_groundtruth(problems, dataset_hash, MBPP_OUTPUT_NOT_NONE_TASKS)

    task_items = list(problems.items())
    if args.limit > 0:
        task_items = task_items[: args.limit]

    print(f"Loading model from {args.model_dir} (4-bit={not args.no_4bit}, lora={args.lora_dir})...")
    model, tokenizer = load_model(args.model_dir, use_4bit=not args.no_4bit, lora_dir=args.lora_dir)

    base_passes = 0
    plus_passes = 0
    truncated_count = 0
    categories = Counter()

    t_start = time.monotonic()
    with open(report_path, "w", encoding="utf-8") as out_f:
        for idx, (task_id, problem) in enumerate(tqdm(task_items, desc=f"Eval {args.dataset}")):
            messages = [{"role": "user", "content": build_prompt(problem["prompt"])}]
            prompt_str = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            inputs = tokenizer(prompt_str, return_tensors="pt").to(model.device)
            prompt_len = inputs["input_ids"].shape[1]

            with torch.no_grad():
                outputs = model.generate(
                    **inputs,
                    max_new_tokens=args.max_new_tokens,
                    do_sample=False,
                    pad_token_id=tokenizer.pad_token_id,
                    eos_token_id=tokenizer.eos_token_id,
                )

            gen_ids = outputs[0][prompt_len:]
            hit_token_limit = len(gen_ids) >= args.max_new_tokens
            if hit_token_limit:
                truncated_count += 1

            completion = tokenizer.decode(gen_ids, skip_special_tokens=True)
            solution, prep_status = prepare_solution(
                completion,
                task_prompt=problem["prompt"],
                entry_point=problem["entry_point"],
            )

            eval_res = check_correctness(
                dataset=args.dataset,
                completion_id=idx,
                problem=problem,
                solution=solution,
                expected_output=expected_output[task_id],
                base_only=False,
                fast_check=True,
            )
            base_status = eval_res["base"][0]
            plus_status = eval_res["plus"][0]
            base_ok = base_status == PASS
            plus_ok = base_status == PASS and plus_status == PASS

            if base_ok:
                base_passes += 1
            if plus_ok:
                plus_passes += 1

            if plus_ok:
                cat = "passed_plus"
            elif prep_status in ("syntax_error", "missing_entry_point"):
                cat = prep_status
            elif hit_token_limit:
                cat = "truncated_at_max_tokens"
            elif base_ok and not plus_ok:
                cat = f"failed_plus_edge_case ({plus_status})"
            else:
                cat = f"failed_base ({base_status})"
            categories[cat] += 1

            record = {
                "task_id": task_id,
                "entry_point": problem["entry_point"],
                "base_passed": base_ok,
                "plus_passed": plus_ok,
                "base_status": base_status,
                "plus_status": plus_status,
                "prep_status": prep_status,
                "hit_token_limit": hit_token_limit,
                "gen_tokens": int(len(gen_ids)),
                "category": cat,
                "solution": solution,
                "raw_completion": completion,
            }
            out_f.write(json.dumps(record) + "\n")

    n = len(task_items)
    elapsed = time.monotonic() - t_start
    print("\n=== EvalPlus Summary ===")
    print(f"Dataset: {args.dataset} (n={n}) | Elapsed: {elapsed:.1f}s")
    print(f"Base pass@1: {base_passes}/{n} ({100.0 * base_passes / n:.1f}%)")
    print(f"Plus pass@1: {plus_passes}/{n} ({100.0 * plus_passes / n:.1f}%)")
    print(f"Truncated at max_new_tokens={args.max_new_tokens}: {truncated_count}/{n}")
    print("\nFailure / Outcome Taxonomy:")
    for cat, count in categories.most_common():
        print(f"  {cat:<36} {count:>4} ({100.0 * count / n:.1f}%)")
    print(f"\nDetailed log written to: {report_path}")


if __name__ == "__main__":
    main()
