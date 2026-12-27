# Chat Handoff — RL Coding Gym (`Qwen2.5-Coder-1.5B-Instruct`)

> **Instructions for Next Chat:** Read this file (`HANDOFF.md`), `README.md`, and `NOTES.md`, then continue directly from **Next Steps** below.

---

## 1. User Goals, Deadline & Working Style (Important!)
* **Deadline:** Interview on **January 4, 2027** (started Dec 26–27, 2026).
* **Company requirement:** Demonstrate improving an LLM on coding exercises using **Reinforcement Learning (RLVR / GRPO)** and **RL Gyms**.
* **User's strict rule — NO blind vibe-coding:**
  * User already knows NLP and RL basics and wants to **understand the technical mechanics** of every component (Data Lab workflow, gym verifier design, anti-cheat guards, GRPO advantage/KL/length dynamics, ablations) so they can explain and defend everything in the interview.
  * **Communication preference:** Explain the technical design and reasoning in plain English **before** writing code; keep steps small and avoid dumping huge code walls all at once.
* **Future Project Note (Saved for Later):** After the RL coding task is done, build an interactive frontend text/code flow visualizer showing compiler/execution and RL pipeline flow diagrams step-by-step (also noted in `NOTES.md`).

---

## 2. Hardware & Environment History
* **Local Machine:** NVIDIA GeForce RTX 3050 (**6 GiB VRAM**), **11 GiB System RAM**, ~45 GB free disk.
* **Why `Qwen2.5-Coder-1.5B-Instruct` instead of `Qwen3.5-4B` locally:**
  * Originally had `Qwen3.5-4B` (~9.3 GB bf16, 248k vocab, Vision Encoder, hybrid Gated DeltaNet layers), which does not fit comfortably for GRPO training on 6 GB VRAM / 11 GB RAM.
  * Tested Google Colab Free briefly (got T4 15 GB with dynamic ~4h20m session limit / 12.7 GB RAM), then decided to reset cleanly and execute **locally** on `Qwen/Qwen2.5-Coder-1.5B-Instruct` (`~3.1 GB`, `Qwen2ForCausalLM`, `hidden_size: 1536`, `vocab_size: 151936`, pure text coder model that fits 4-bit QLoRA + GRPO rollouts on 6 GB VRAM).
* **Workspace Path:** `/home/kartikey/projects/RL/rl-code-gym`
  * Previous chat session had `cwd` locked to deleted `/home/kartikey/projects/RL ` (trailing space), which broke `run_command`; switching IDE workspace to `/home/kartikey/projects/RL/rl-code-gym` fixes terminal access.
* **Installed Stack (`venv`, Python 3.12.3):**
  * `torch 2.16.0+cu132`
  * `transformers 5.27.1`
  * `peft 0.22.0`
  * `bitsandbytes`
  * `trl` (supports `GRPOConfig`, `GRPOTrainer`, `environment_factory`, `beta=0.0` default)
  * `evalplus`, `datasets`, `accelerate`, `huggingface_hub`
* **GitHub Remote Requested:** `https://github.com/Kartikey5853/RL_baics.git` (to be pushed with `.gitignore` and descriptive human-style incremental commits).

---

## 3. Current Repo State (Phase 1 Built & Baseline Measured)
* `.gitignore` — Excludes `venv/`, `models/`, `checkpoints/`, `outputs/`, `wandb/`, `logs/`, caches.
* `README.md` — Project structure and Phase 1 commands.
* `NOTES.md` — End-to-end data flow diagram + future frontend visualizer idea.
* `gym_env/`:
  * `extractor.py` — Regex extraction of fenced Python blocks (including unclosed truncated fences), `ast.parse` syntax gate, top-level `entry_point` existence check.
  * `sandbox.py` — AST static safety/anti-cheat check (blocks `subprocess`, `socket`, `ctypes`, `shutil`, `http`, `urllib`, `requests`, `sys.exit`, `os._exit`, `exit`, `quit`, `os.system`, etc.), isolated `python -I` subprocess in temp dir, `RLIMIT_AS` 512 MB cap, `start_new_session=True` + `os.killpg` timeout kill, per-test assertion loop, `__RL_GYM_VERIFIER_DONE__` sentinel check.
  * `rewards.py` — `compute_reward` in `binary` (`1.0` iff all pass) and `shaped` mode (`0.0` on syntax/cheat, `+0.10` valid AST & entry point, `+0.05` fenced block, `+0.65 * pass_frac`, `+0.20` all-pass bonus so partial caps at `0.80 < 1.00`), plus `make_trl_reward_func` for TRL `GRPOTrainer`.
  * `coding_gym.py` — Stateful `CodingGymEnv` (`reset(task) -> step(action)`) supporting single-turn RLVR and multi-turn self-debugging feedback.
* `tests/test_gym.py` — Unit tests for verifier, timeouts, anti-cheat blocking, reward monotonicity, and 2-turn debug loop. **Already run by user and passed.**
* `scripts/01_smoke_check.py` — CUDA + 4-bit NF4 load + VRAM/tok/s probe.
* `scripts/02_eval_baseline.py` — EvalPlus baseline runner + error taxonomy logger (`outputs/baseline_humaneval_report.jsonl`).
* `scripts/03_inspect_failures.py` — Formats failing rows into `outputs/baseline_humaneval_report_failures.md` and `outputs/baseline_humaneval_report_failures_pretty.json` (already run).
* `scripts/04_inspect_kodcode.py` — Inspects `KodCode/KodCode-Light-RL-10K` schema, subsets, and test structure (already run; dataset cached locally).
* **GitHub `main` pushed:** `https://github.com/Kartikey5853/RL_baics.git` contains the Phase 1 commits cleanly.

---

## 4. Baseline Benchmark Results (Untrained `Qwen2.5-Coder-1.5B-Instruct`, 4-bit NF4)
Measured on **full `HumanEval+` (`n=164`)** via `scripts/02_eval_baseline.py --dataset humaneval`:
* **Elapsed:** `1746.0s` (~29 min, ~10.6s/task average on RTX 3050)
* **Base pass@1:** `108/164` (**65.9%**)
* **Plus pass@1:** `100/164` (**61.0%**)
* **Truncated at `max_new_tokens=512`:** `4/164`
* **Outcome Taxonomy:**
  * `passed_plus`: `100` (`61.0%`)
  * `failed_base (fail)`: `52` (`31.7%`)
  * `failed_plus_edge_case (fail)`: `8` (`4.9%`)
  * `truncated_at_max_tokens`: `2` (`1.2%`)
  * `syntax_error`: `2` (`1.2%`)

### Observed Failure Modes (From `outputs/baseline_humaneval_report.jsonl`)
1. **Self-test sabotage / token waste:** Model appends unrequested `assert` / `print(...)` blocks below its function (`HumanEval/126` truncated mid-print at 512 tokens; `HumanEval/143` crashed on its own wrong assertion).
   * *Design rule:* Keep the **exact same prompt** for RL and post-RL eval so benchmark gains come strictly from RL weight updates, not prompt engineering.
2. **Stubbing out hard problems:** e.g., `HumanEval/129` (`minPath`) returned `# Your implementation goes here` + `pass`.
3. **Spec/logic errors:** e.g., `HumanEval/5` (`delimeter` vs `delimiter` typo), `HumanEval/6` (never appended to `result`), `HumanEval/10` (prefix vs postfix palindrome + undefined `is_palindrome`), `HumanEval/11` (XNOR instead of XOR), `HumanEval/135` (first index vs largest index), `HumanEval/139` (`n!` instead of Brazilian factorial), `HumanEval/140` (`'-' * space_count` instead of `'-'`), `HumanEval/142` (omitted non-multiple branch).
4. **Edge-case failures (`Plus`):** e.g., `HumanEval/22` (`isinstance(item, int)` matches `bool`), `HumanEval/15`, `HumanEval/124`.

---

## 5. Exact Next Steps (Where to Resume)
1. **Completed:**
   * Ran `scripts/03_inspect_failures.py` (`outputs/baseline_humaneval_report_failures.md` generated).
   * Pushed Phase 1 commits to `https://github.com/Kartikey5853/RL_baics.git` (`main`).
   * **Step 3a — Inspected `KodCode/KodCode-Light-RL-10K`** (`scripts/04_inspect_kodcode.py`, cached locally; 10,000 rows, 18 columns; `gpt_difficulty`: `easy` 6,601, `medium` 1,922, `hard` 1,477; 12 subsets).
     * `question` is prose without function name; `test_info` (len=1 on all 10,000 rows) provides `function_name`, `function_declaration`, and `docstring`.
     * `test` defines `def test_*():` functions on all 10,000 rows (`8,784` use `from solution import ...`, `3` use `import solution`, `1,216` call directly). `494` use `pytest`, `74` `mock`, `28` `unittest` (`pytest` is not installed in `venv`).
2. **Step 3b & 3c — Sandbox Update & Data Lab Curation (Resume Here — explain design before coding!):**
   * Update `gym_env/sandbox.py` (plus `rewards.py` / `tests/test_gym.py`) to run `def test_*()` test suites cleanly: write candidate code to `solution.py`, prepend `tmpdir` to `sys.path` (required under `python -I`), preload candidate symbols for direct-call rows, and run each `test_*()` individually.
   * Filter out `pytest`/`unittest`/`mock` and non-stdlib rows, **validate reference `solution`s** through `sandbox.py`, format prompts with `question` + `function_declaration` matching `scripts/02_eval_baseline.py`, **decontaminate** against `HumanEval+` (and `MBPP+` if used as secondary eval), and run **Goldilocks difficulty filtering** (`k=4` rollouts -> keep **~100–150 tasks** in the `1/4–3/4` pass band).
3. **Step 4 — GRPO Training (Explained First, No Vibe-Coding):**
   * Walk through GRPO loss, group advantage normalization, KL `beta`, `num_generations`, `max_completion_length`, and QLoRA memory tuning on RTX 3050 before training.
   * Track `mean_reward`, `reward_std`, zero-variance fraction, completion length, KL divergence, and checkpoint evals.
   * Run at least one **Data Lab ablation** (e.g., `shaped` vs `binary` reward, or 2-turn `CodingGymEnv` self-debug loop).
4. **Step 5 — Post-RL Held-Out Evaluation:**
   * Re-run `02_eval_baseline.py` on untouched `HumanEval+` (and optionally `MBPP+`) with the trained LoRA adapter and compare before/after `pass@1` and failure taxonomy shifts.
