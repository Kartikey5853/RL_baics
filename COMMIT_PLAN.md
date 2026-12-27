# Git Commit Plan (Incremental Human Commits)

Remote: `https://github.com/Kartikey5853/RL_baics.git`
Note: Check `git status` first—Phase 1 + `04_inspect_kodcode.py` may already be committed on `main`.

## Pending Commit (Inspection Preview + Commit Plan)
*(Optional: if you don't want both `04_inspect_kodcode.py` and `04_inspect_dataset.py`, delete `04_inspect_dataset.py` after inspecting `outputs/kodcode_sample_preview.md`.)*

```bash
cd /home/kartikey/projects/RL/rl-code-gym
git status
git add scripts/04_inspect_dataset.py COMMIT_PLAN.md HANDOFF.md
git commit -m "add KodCode overlap check, preview exporter, and commit plan"
git push origin main
```

## Upcoming Commits (Steps 3b–5)
1. **Step 3b — Sandbox `def test_*()` runner & unit tests:**
   `git commit -m "extend sandbox verifier to isolate and run KodCode test_ functions"`
2. **Step 3c — Data Lab curation & Goldilocks filtering:**
   `git commit -m "add dataset validator, HumanEval+ decontamination, and pass@4 goldilocks filter"`
3. **Step 4 — GRPO QLoRA trainer & telemetry:**
   `git commit -m "add 4-bit QLoRA GRPO training script with reward and length tracking"`
4. **Step 5 — Post-RL eval & reward ablation:**
   `git commit -m "add post-RL humaneval+ evaluation and shaped vs binary reward ablation"`
