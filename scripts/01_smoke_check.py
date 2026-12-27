"""Step 1: Verify local RTX 3050 CUDA, 4-bit model loading, VRAM usage, and Gym execution."""

import os
import sys
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from gym_env import compute_reward

MODEL_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "models",
    "qwen2.5-coder-1.5b",
)


def main() -> None:
    print("=== Environment Check ===")
    print(f"torch: {torch.__version__}")
    print(f"cuda available: {torch.cuda.is_available()}")
    if not torch.cuda.is_available():
        raise SystemExit("CUDA not available. Check PyTorch CUDA installation.")

    props = torch.cuda.get_device_properties(0)
    print(f"GPU: {props.name} | VRAM: {props.total_memory / (1024**3):.2f} GiB | CC: {props.major}.{props.minor}")
    compute_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    print(f"bf16 supported: {torch.cuda.is_bf16_supported()} -> using compute_dtype={compute_dtype}")

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=compute_dtype,
    )

    t0 = time.monotonic()
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_DIR,
        quantization_config=bnb_config,
        device_map="auto",
        low_cpu_mem_usage=True,
    )
    model.eval()
    load_s = time.monotonic() - t0
    vram_alloc = torch.cuda.memory_allocated(0) / (1024**3)
    vram_res = torch.cuda.memory_reserved(0) / (1024**3)
    print(f"Loaded 4-bit model in {load_s:.1f}s | VRAM allocated: {vram_alloc:.2f} GiB | reserved: {vram_res:.2f} GiB")

    prompt_text = (
        "Complete the following Python problem. Return a self-contained Python implementation "
        "inside a ```python ... ``` code block, preserving the exact function signature.\n\n"
        "```python\n"
        "def is_prime(n: int) -> bool:\n"
        '    """Return True if n is prime, else False."""\n'
        "```"
    )
    messages = [{"role": "user", "content": prompt_text}]
    formatted = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(formatted, return_tensors="pt").to(model.device)

    t1 = time.monotonic()
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=256,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
    gen_tokens = out.shape[1] - inputs["input_ids"].shape[1]
    gen_s = time.monotonic() - t1
    completion = tokenizer.decode(out[0][inputs["input_ids"].shape[1] :], skip_special_tokens=True)

    peak_vram = torch.cuda.max_memory_allocated(0) / (1024**3)
    print(f"\nGenerated {gen_tokens} tokens in {gen_s:.2f}s ({gen_tokens / max(gen_s, 1e-6):.1f} tok/s) | Peak VRAM: {peak_vram:.2f} GiB")
    print("\n--- Completion ---\n" + completion)

    tests = [
        "assert is_prime(2) is True",
        "assert is_prime(1) is False",
        "assert is_prime(0) is False",
        "assert is_prime(-5) is False",
        "assert is_prime(29) is True",
        "assert is_prime(49) is False",
    ]
    breakdown = compute_reward(completion, tests, entry_point="is_prime", mode="shaped")
    print("\n--- Gym Verifier Breakdown ---")
    print(breakdown)


if __name__ == "__main__":
    main()
