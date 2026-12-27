# Project Notes & Future Ideas

## Future Build Idea (Saved for Later)
- **Interactive Pipeline / Flow Visualizer Frontend:** Build a lightweight frontend UI that walks through the complete text/code execution flow visually with flow diagrams—showing how a prompt enters the LLM, gets parsed into an AST, passes static security checks, runs inside the isolated Python sandbox, produces a reward breakdown, and feeds GRPO policy updates (plus an execution/compiler-style flow inspector for candidate code).

## End-to-End RL Gym Data Flow
```text
Coding Prompt
   │
   ▼
Policy LLM (Qwen2.5-Coder-1.5B, 4-bit QLoRA)
   │  generates raw completion
   ▼
Extractor (extractor.py)
   │  extracts ```python``` block -> ast.parse() -> checks entry_point exists
   ▼
Static Anti-Cheat Check (sandbox.py)
   │  blocks subprocess / socket / sys.exit(0) / os._exit(0)
   ▼
Isolated Subprocess Sandbox (sandbox.py)
   │  temp dir + 512MB RAM cap + 2s killpg timeout + per-test assertions + sentinel
   ▼
Verifiable Reward (rewards.py)
   │  binary (0 or 1) OR shaped (format + partial pass <= 0.80 < 1.00 full pass)
   ▼
GRPO Trainer (next step)
      group-relative advantage A_i = (r_i - mean) / std -> LoRA weight update
```
