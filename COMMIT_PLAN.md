# Git Commit Plan (Incremental Human Commits)

Remote: `https://github.com/Kartikey5853/RL_baics.git`

## Push Before Launching Colab (1.5B) & Kaggle (7B)
```bash
cd /home/kartikey/projects/RL/rl-code-gym
git status
git add gym_env/ tests/test_gym.py notebooks/ scripts/02_eval_baseline.py scripts/05_curate_kodcode.py scripts/06_train_grpo.py scripts/07_compare_evals.py scripts/08_plot_results.py data/kodcode_goldilocks_train.jsonl COMMIT_PLAN.md HANDOFF.md
git commit -m "add Run 1 eval tools, cloud ablation flags, and persistent Colab notebook"
git push origin main
```
