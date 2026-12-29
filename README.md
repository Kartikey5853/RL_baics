# RL Coding & SWE Gym (`Qwen2.5-Coder`)

A transparent, Data-Lab-style Reinforcement Learning with Verifiable Rewards (RLVR / GRPO) workspace — covering isolated single-function code RL (`HumanEval+` / `MBPP+` / `KodCode`) and moving into repository-level `SWE-bench` evaluation + custom open-source SWE RL task authoring with `Qwen 7B`.

## Verified Phase 1 Benchmarks (`Qwen2.5-Coder-1.5B-Instruct` on Held-Out `HumanEval+`, `n=164`)
- **Run #1 (Local 4-bit QLoRA, `shaped` + `DAPO`, `lr=5e-6`, `beta=0.02`, `G=4`):**
  `Base: 65.9% -> 67.7% (+3)` | `Plus: 61.0% -> 62.2% (+2)`
- **Run #2 (Colab `fp16` LoRA, `binary` + `Dr. GRPO`, `lr=2e-5`, `beta=0.001`, `G=8`, `mu=2`):**
  `Base: 65.9% -> 72.6% (+11)` | `Plus: 59.1% -> 65.9% (+11)` (`Avg tokens: 167.2 -> 164.3`)

## Structure
- `gym_env/extractor.py` — Extract fenced Python code blocks, check syntax (`ast.parse`), and verify target entry points.
- `gym_env/sandbox.py` — Isolated subprocess verifier (`python -I`, `RLIMIT_AS`, process-group timeout kills, anti-cheat AST checks, sentinel validation).
- `gym_env/rewards.py` — Verifiable `binary` and `shaped` reward functions + TRL `GRPOTrainer` adapter.
- `gym_env/coding_gym.py` — Stateful `reset(task) -> step(action)` RL Gym environment.
- `scripts/02_eval_baseline.py` — Held-out `EvalPlus` (`HumanEval+` / `MBPP+`) `pass@1` evaluation and failure taxonomy.
- `scripts/05_curate_kodcode.py` — 4-gate Data Lab curation pipeline (hygiene, EvalPlus decontamination, canonical execution, `pass@4` Goldilocks filtering).
- `scripts/06_train_grpo.py` — Configurable GRPO / Dr. GRPO / DAPO training (`fp16` LoRA & `4-bit` QLoRA).
- `scripts/07_compare_evals.py` & `scripts/08_plot_results.py` — Task-level flip diffs and summary plots.
- `scripts/09_swebench_7b_predict.py` & `scripts/10_eval_swebench_local.py` — Non-oracle Qwen 7B SWE-bench predictor (BM25 + 2-turn `SEARCH/REPLACE` + self-repair) and disk-safe batched Docker grader.
- `scripts/build_frontend_data.py` — Generates and checks verbatim line-by-line curriculum data for the frontend against the Python source files.
- `frontend/` — Interactive **RL Harness Studio** (`index.html`, `styles.css`, `app.js`, `simulator.js`, `specs/`, `generated/curriculum.js`): hover-over line-by-line code walkthrough, live Prompt Contract Linter, Coding Gym & GRPO simulator, and SWE `SEARCH/REPLACE` lab.
- `notebooks/colab_1.5b.ipynb`, `notebooks/kaggle_7b.ipynb`, & `notebooks/kaggle_7b_swebench.ipynb` — Cloud T4 training & eval notebooks.

## Launch Interactive RL Harness Studio (Frontend)
```bash
cd /home/kartikey/projects/RL/rl-code-gym
python3 -m http.server 8000 --directory frontend
# Open http://localhost:8000 in your browser
```

To rebuild or verify that the frontend curriculum stays synced line-for-line with the Python files:
```bash
./venv/bin/python scripts/build_frontend_data.py
./venv/bin/python tests/test_frontend_curriculum.py
```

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
