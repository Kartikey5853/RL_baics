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
  - Committed and pushed `scripts/04_inspect_dataset.py`, `COMMIT_PLAN.md`, `HANDOFF.md`, and `NOTES.md` to `https://github.com/Kartikey5853/RL_baics.git` (`main`).
  - Note for next chat: `outputs/kodcode_sample_preview.md` has not been generated yet (`scripts/04_inspect_dataset.py` has not been executed yet, and line 39 checks `"g_difficulty"` while the dataset column is `"gpt_difficulty"`).
