# Git Commit Plan (Incremental Human Commits)

Remote: `https://github.com/Kartikey5853/RL_baics.git`

## Phase 1 Log Sync & Phase 2 SWE Pipeline (`2026-12-28`)
```bash
cd /home/kartikey/projects/RL/rl-code-gym
source venv/bin/activate
python tests/test_swebench_tools.py
git status
git add .gitignore README.md NOTES.md HANDOFF.md COMMIT_PLAN.md notebooks/ scripts/ gym_env/ tests/
git commit -m "add non-oracle Qwen 7B SWE-bench predictor, Kaggle notebook, and disk-safe Docker grader"
git push origin main
```

## Earlier Phase 1 Commit Reference
- `add Run 1 eval tools, cloud ablation flags, and persistent Colab notebook`
