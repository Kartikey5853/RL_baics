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
2. **Step 3b & 3c — Sandbox Update & Data Lab Curation (Completed):**
   * Updated `gym_env/sandbox.py`, `gym_env/rewards.py`, `gym_env/coding_gym.py`, `gym_env/__init__.py`, and `tests/test_gym.py` (14/14 tests passing) to support `def test_*()` test suites (`solution.py` in `tmpdir`, `sys.path` insertion under `python -I`, public symbol preloading for direct-call suites, and per-test function scoring).
   * Wrote `scripts/05_curate_kodcode.py` and **ran all 4 Gates**:
     * Gates 1 & 2: `6,062` passed static + strict decontamination (`3,196` overlap dropped, `742` non-stdlib/unsafe dropped).
     * Gate 3: `394/400` canonical passed (`6` broken ground-truth tasks caught & dropped).
     * Gate 4 (`pass@4` on 200 candidates in `3466.9s`): **`89` `goldilocks`** (`44.5%`), **`48` `too_easy`**, **`63` `too_hard`** -> saved to `data/kodcode_goldilocks_train.jsonl`.
3. **Step 4 & 5 — Run #1 Complete (`shaped` on `Qwen2.5-Coder-1.5B-Instruct`):**
   * `scripts/06_train_grpo.py`: Ran 88 optimizer steps (2.0 epochs, `lr=5e-6`, `beta=0.02`, `num_generations=4`, `6009.0s`, Peak VRAM `2.87 GiB`, `KL ~ 0.0003`) -> adapter saved in `checkpoints/grpo_qwen2.5_1.5b_shaped/final_adapter`.
   * Held-out `HumanEval+` (`n=164`): Base pass@1 `108/164 (65.9%) -> 111/164 (67.7%) [+3]`, Plus pass@1 `100/164 (61.0%) -> 102/164 (62.2%) [+2]` (`scripts/07_compare_evals.py`).
   * Added `scripts/08_plot_results.py` and cloud/ablation flags across `05_curate_kodcode.py` and `06_train_grpo.py` (`--no-4bit`, `--num-iterations`, `--loss-type`, `--scale-rewards`, `--max-baseline-pass-rate`, `--difficulties`, `--tag`, `--run-name`, `--resume-from-checkpoint`, plus T4 `float16` capability check).
4. **Next Experiment (Parallel Cloud Strategy):**
   * **Colab (1.5B):** Fix Run #1 under-training (`--no-4bit`, `lr=2e-5`, `beta=0.001`, `num_iterations=2`, `--reward-mode binary`, `--max-baseline-pass-rate 0.50`, `num_generations=6` or `8`).
   * **Kaggle (7B, `CUDA_VISIBLE_DEVICES=0`):** Evaluate `MBPP+` / `HumanEval+` baseline first, calibrate `KodCode` with `--difficulties medium hard --tag 7b`, then run 4-bit GRPO.

---

## 7. Completed Cloud Results & Phase 2 SWE Pivot (`2026-12-28`)
* **Colab `1.5B` Run #2 (`fp16` LoRA, `binary` + `Dr. GRPO`, `scale_rewards=none`, `lr=2e-5`, `beta=0.001`, `mu=2`, `G=8`, `epochs=3`, `330` steps, `5272.0s`, `7.07 GiB` peak VRAM):**
  * Held-out `HumanEval+` (`n=164`, vs `baseline_fp16`):
    * `Base pass@1`: `108/164 (65.9%) -> 119/164 (72.6%)` (`+11` / `+6.7 pp`)
    * `Plus pass@1`: `97/164 (59.1%) -> 108/164 (65.9%)` (`+11` / `+6.8 pp`)
    * `Avg gen tokens`: `167.2 -> 164.3`; `truncated_at_max_tokens`: `3 -> 1`; `failed_base`: `52 -> 43`
    * `Flips (Plus)`: `+19 gained / -8 regressed`
* **Kaggle `7B` (`Qwen/Qwen2.5-Coder-7B-Instruct`, 4-bit QLoRA, `MBPP+` `n=80` slice):**
  * Baseline: `Base pass@1: 68/80 (85.0%)`, `Plus pass@1: 56/80 (70.0%)` (`12` `failed_base`, `12` `failed_plus_edge_case`, `0` truncated, `708.9s`).
  * Post-GRPO (`binary`, `dr_grpo`, `lr=1e-5`, `G=4`, `grad_accum=8`, `2` epochs): `Base pass@1: 67/80 (83.8%) [-1]`, `Plus pass@1: 56/80 (70.0%) [+0]`, `Avg gen tokens: 119.8 -> 120.5` (`1209.8s`).
* **Phase 2 New Mandate (Boss / Company Order):**
  1. **Model locked strictly to `Qwen 7B`** (`Qwen/Qwen2.5-Coder-7B-Instruct`).
  2. **First:** Evaluate `Qwen 7B` on **`SWE-bench`** starting with a fast **`20–50` task subset** (no cloud VM access yet; local PC has 6 GB VRAM / 11 GB RAM / ~45 GB free disk, so keep Docker disk footprint bounded or use Modal), then scale to the full run overnight.
  3. **Second:** Improve `7B` on SWE by **manually authoring verifiable SWE RL tasks from open-source GitHub repositories** (disjoint from `SWE-bench` repos, verified with `FAIL_TO_PASS` + `PASS_TO_PASS` + `.git` anti-leakage scrub).

---

## 8. Interactive RL Harness Studio Frontend (`2026-12-29`)
* Built `frontend/` (`index.html`, `styles.css`, `app.js`, `simulator.js`, `specs/*.json`, `generated/curriculum.js`) plus `scripts/build_frontend_data.py` and `tests/test_frontend_curriculum.py`.
* Covers the complete 8-stage flow (Prompt Contract -> AST Extractor -> Anti-Cheat Sandbox -> Rewards & Gym -> 4-Gate Curation -> GRPO/Dr. GRPO -> EvalPlus & Flips -> Non-Oracle SWE Harness & Docker Grader) across 12 lessons, 151 line/block annotations, and 2,287 verbatim repo lines.
* Hovering any line teaches what it does, why it is written that way, what breaks without it, and interview takeaways; the Lab tab includes live Prompt Linter, Coding Gym + GRPO Advantage simulator, and SWE `SEARCH/REPLACE` repair simulator.
