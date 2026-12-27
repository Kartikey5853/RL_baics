# RL Coding Gym (`Qwen2.5-Coder-1.5B-Instruct`)

A transparent, Data-Lab-style Reinforcement Learning with Verifiable Rewards (RLVR / GRPO) workspace for coding exercises.

## Structure
- `gym_env/extractor.py` — Extract fenced Python code blocks, check syntax (`ast.parse`), and verify target entry points.
- `gym_env/sandbox.py` — Isolated subprocess verifier with memory caps, process-group timeout kills, anti-reward-hacking AST checks, and sentinel validation.
- `gym_env/rewards.py` — Verifiable `binary` and `shaped` reward functions + TRL `GRPOTrainer` adapter.
- `gym_env/coding_gym.py` — Stateful `reset(task) -> step(action)` RL Gym environment (supports single-turn and multi-turn self-debugging).
- `tests/test_gym.py` — Unit tests verifying the verifier itself before running RL.
- `scripts/01_smoke_check.py` — Verify CUDA, 4-bit VRAM footprint, generation speed, and sandbox scoring.
- `scripts/02_eval_baseline.py` — Held-out `EvalPlus` (`HumanEval+` / `MBPP+`) baseline `pass@1` evaluation and failure taxonomy.

## Run Order (Phase 1)
```bash
cd /home/kartikey/projects/RL/rl-code-gym
source venv/bin/activate

# 1. Verify our RL Gym verifier & anti-cheat checks first
python tests/test_gym.py

# 2. Verify RTX 3050 CUDA + 4-bit model load + VRAM footprint
python scripts/01_smoke_check.py

# 3. Quick 30-problem baseline smoke eval (then run without --limit for full 164)
python scripts/02_eval_baseline.py --dataset humaneval --limit 30
```
