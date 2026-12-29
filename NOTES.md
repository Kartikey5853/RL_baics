# Project Notes & Future Ideas

## Future Build Idea (Saved for Later)
- **Interactive Pipeline / Flow Visualizer Frontend:** Build a lightweight frontend UI (`frontend/`) that walks through the complete text/code execution flow visually with flow diagrams and hover-over line-by-line code explanations—showing how prompts enter the LLM, get parsed into an AST, pass static security checks, run inside the isolated Python sandbox, produce a reward breakdown, feed GRPO policy updates, evaluate via EvalPlus, and scale to non-oracle SWE-bench localization/patching. *(Built & tested via `scripts/build_frontend_data.py` and `tests/test_frontend_curriculum.py`.)*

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

## Progress & Cross-Chat Handoff Notes (Phase 1 -> Step 3)
- **Phase 1 Repo State & Push:**
  - Verified `tests/test_gym.py` passes (`10/10`) and `scripts/03_inspect_failures.py` outputs exist under `outputs/`.
  - Pushed Phase 1 codebase cleanly to `https://github.com/Kartikey5853/RL_baics.git` (`main`).
- **Step 3a Completed — `KodCode/KodCode-Light-RL-10K` Inspection (`scripts/04_inspect_kodcode.py`):**
  - Dataset cached locally (`10,000` rows, 18 columns; `gpt_difficulty`: 6,601 `easy`, 1,922 `medium`, 1,477 `hard`; 12 `subset` categories).
  - **Prompt signature mismatch:** `question` is natural language without the expected function name, while `test_info` (length `1` on all `10,000` rows) always provides `function_name`, `function_declaration`, and `docstring`.
  - **Test runner mismatch:** All `10,000` rows define `def test_*():` functions (not bare top-level `assert` lines). `8,784` start with `from solution import ...`, `3` use `import solution`, and `1,216` call the function directly without importing `solution`. `494` reference `pytest`, `74` reference `mock`, and `28` reference `unittest` (`pytest` is not installed in `venv`).
- **Handoff for Next Chat (Start at Step 3b):**
  1. Update `gym_env/sandbox.py` (plus `rewards.py` / `tests/test_gym.py`) to support `def test_*()` test suites: write candidate code to `solution.py` in `tmpdir`, prepend `tmpdir` to `sys.path` (required under `python -I`), preload candidate symbols for direct-call tests, and execute each top-level `test_*()` function independently.
  2. Run Data Lab curation: filter out `pytest`/`unittest`/`mock` and non-stdlib rows, validate canonical `solution` in `sandbox.py`, format prompts as `question` + `function_declaration` matching `scripts/02_eval_baseline.py`, decontaminate against `HumanEval+` (and `MBPP+` if used), and filter `k=4` rollouts to ~100–150 Goldilocks tasks (`1/4–3/4` pass band) before Step 4 GRPO.
- **Push Sync (`main`):**
  - Committed and pushed Step 3b–5 codebase + `data/kodcode_goldilocks_train.jsonl` (89 tasks) to `https://github.com/Kartikey5853/RL_baics.git` (`main`).
  - Intermediate Gate 3/4 artifacts (`data/kodcode_clean_pool.jsonl`, `data/kodcode_calibration_log.jsonl`), `checkpoints/`, and `outputs/` stay gitignored locally.
  - **Step 4 & Step 5 Results Logged Locally:**
    - `scripts/06_train_grpo.py` (`reward_mode="shaped"`, 88 optimizer steps, 2.0 epochs, ~6008.7s runtime): final step reward `0.864`, `gym/exact_pass_rate` `0.625`, `kl` `0.00029`.
    - `scripts/07_compare_evals.py` on held-out `HumanEval+` (`n=164`): Base pass@1 `108/164 (65.9%) -> 111/164 (67.7%) [+3]`; Plus pass@1 `100/164 (61.0%) -> 102/164 (62.2%) [+2]` (+3 gained: `HumanEval/87`, `HumanEval/90`, `HumanEval/143`; -1 regressed: `HumanEval/48`).
    - Next optional runs: `scripts/08_plot_results.py` chart generation and/or `binary` reward ablation (`--reward-mode binary`).
- **Cloud Ablations Logged (`2026-12-28`, Colab T4 & Kaggle T4):**
  - **Colab `1.5B` Run #2 (`fp16`, `binary` + `Dr. GRPO`, `scale_rewards=none`, `lr=2e-5`, `beta=0.001`, `mu=2`, `G=8`, `epochs=3`, `330` steps, `5272s`, `7.07 GiB` peak VRAM):**
    - `HumanEval+` (`n=164`, apples-to-apples against `baseline_fp16`): `Base pass@1: 108/164 (65.9%) -> 119/164 (72.6%) [+11]`, `Plus pass@1: 97/164 (59.1%) -> 108/164 (65.9%) [+11]`.
    - `Avg gen tokens: 167.2 -> 164.3`; `truncated_at_max_tokens: 3 -> 1`; `failed_base: 52 -> 43`; flips (`Plus`): `+19 gained / -8 regressed`.
  - **Kaggle `7B` (`Qwen/Qwen2.5-Coder-7B-Instruct`, 4-bit QLoRA, `MBPP+` `n=80` slice):**
    - Baseline: `Base pass@1: 68/80 (85.0%)`, `Plus pass@1: 56/80 (70.0%)` (`12` `failed_base`, `12` `failed_plus_edge_case`, `0` truncated, `708.9s`).
    - Post-GRPO (`binary`, `dr_grpo`, `lr=1e-5`, `G=4`, `grad_accum=8`, `2` epochs): `Base pass@1: 67/80 (83.8%) [-1]`, `Plus pass@1: 56/80 (70.0%) [+0]`, `Avg gen tokens: 119.8 -> 120.5` (under-stepped / needs telemetry check).
- **Phase 2 Pivot (`2026-12-28` Afternoon — Boss Requirement):**
  - Strictly lock model to **`Qwen 7B`** (`Qwen/Qwen2.5-Coder-7B-Instruct`).
  - Step 1: Benchmark `7B` on **`SWE-bench`** (`20–50` tasks first with no cloud VM access, then scale full run overnight).
  - Step 2: Improve `7B` SWE score by **manually authoring verifiable SWE RL tasks from open-source GitHub repositories** (disjoint from `SWE-bench` eval repos).
