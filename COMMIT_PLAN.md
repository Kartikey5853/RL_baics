# Git Commit Plan (Incremental Human Commits)

Remote: `https://github.com/Kartikey5853/RL_baics.git`

## Completed Commits (Steps 1–5 on `main`)
- Phase 1: `.gitignore`, `README.md`, `NOTES.md`, `gym_env/`, `tests/test_gym.py`, `scripts/01_smoke_check.py`..`03_inspect_failures.py`
- Step 3a: `scripts/04_inspect_kodcode.py`, `scripts/04_inspect_dataset.py`, `HANDOFF.md`, `COMMIT_PLAN.md`
- Step 3b: `gym_env/` KodCode `def test_*()` suite execution + `tests/test_gym.py` (14 tests)
- Step 3c: `scripts/05_curate_kodcode.py` + `data/kodcode_goldilocks_train.jsonl` (89 tasks; raw Gate 3/4 intermediate logs ignored in `.gitignore`)
- Step 4: `scripts/06_train_grpo.py` (4-bit QLoRA GRPO trainer + gym telemetry)
- Step 5: `scripts/02_eval_baseline.py` (`--lora-dir`), `scripts/07_compare_evals.py`, `scripts/08_plot_results.py`

## Upcoming Commits (Optional Ablations / Visualizer)
- Binary reward ablation (`scripts/06_train_grpo.py --reward-mode binary`) or `MBPP+` evaluation comparison
- Pipeline / execution flow visualizer frontend
