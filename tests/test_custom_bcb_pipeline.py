"""Unit tests for unittest sandbox, quality gates, and custom BCB calibration pipeline."""

import importlib.util
import json
import os
import shutil
import sys
import tempfile
import unittest

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT_DIR)

from gym_env.unittest_sandbox import (
    build_prompt_fingerprints,
    is_prompt_contaminated,
    make_unittest_trl_reward_func,
    prepare_unittest_solution,
    run_unittest_suite,
    verify_task_quality,
)


def _load_calib_module():
    path = os.path.join(ROOT_DIR, "scripts", "12_calibrate_custom_bcb.py")
    spec = importlib.util.spec_from_file_location("calib_custom_bcb", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["calib_custom_bcb"] = mod
    spec.loader.exec_module(mod)
    return mod


calib = _load_calib_module()


class TestCustomBCBPipeline(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.mkdtemp(prefix="bcb_pipe_")

    def tearDown(self) -> None:
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def test_verify_task_quality_accepts_good_and_rejects_weak_or_broken(self) -> None:
        code_prompt = "def task_func(x):"
        good_sol = "    return x * 2"
        good_test = (
            "import unittest\n"
            "class TestCases(unittest.TestCase):\n"
            "    def test_a(self): self.assertEqual(task_func(3), 6)\n"
            "    def test_b(self): self.assertEqual(task_func(0), 0)\n"
        )
        res = verify_task_quality(code_prompt, good_sol, good_test, timeout_s=5.0)
        self.assertTrue(res.ok, res)
        self.assertEqual(res.tests_run, 2)

        weak_test = (
            "import unittest\n"
            "class TestCases(unittest.TestCase):\n"
            "    def test_a(self): self.assertTrue(True)\n"
            "    def test_b(self): self.assertEqual(1, 1)\n"
        )
        weak_res = verify_task_quality(code_prompt, good_sol, weak_test, timeout_s=5.0)
        self.assertFalse(weak_res.ok)
        self.assertEqual(weak_res.reason, "weak_tests_stub_passed")

        bad_res = verify_task_quality(code_prompt, "    return x + 1", good_test, timeout_s=5.0)
        self.assertFalse(bad_res.ok)
        self.assertEqual(bad_res.reason, "canonical_assertion_error")

    def test_sandbox_blocks_sys_exit_and_timeouts(self) -> None:
        test_code = (
            "import unittest\n"
            "class TestCases(unittest.TestCase):\n"
            "    def test_a(self): self.assertEqual(task_func(2), 4)\n"
        )
        cheat_res = run_unittest_suite("import sys\ndef task_func(x):\n    sys.exit(0)\n", test_code, timeout_s=5.0)
        self.assertEqual(cheat_res.status, "blocked_cheat")

        to_res = run_unittest_suite("import time\ndef task_func(x):\n    time.sleep(5)\n    return 4\n", test_code, timeout_s=0.4)
        self.assertEqual(to_res.status, "timeout")

    def test_trl_reward_func_and_import_repair(self) -> None:
        code_prompt = "import math\n\ndef task_func(x):"
        sol, prep, _ = prepare_unittest_solution("```python\ndef task_func(x):\n    return math.sqrt(x)\n```", code_prompt, "task_func")
        self.assertEqual(prep, "ok_with_imports")
        self.assertIn("import math", sol)

        reward_fn = make_unittest_trl_reward_func(mode="binary", timeout_s=5.0, max_workers=4)
        test_code = (
            "import unittest\n"
            "class TestCases(unittest.TestCase):\n"
            "    def test_a(self): self.assertEqual(task_func(9), 3.0)\n"
            "    def test_b(self): self.assertEqual(task_func(0), 0.0)\n"
        )
        logged = {}
        rewards = reward_fn(
            completions=[
                "```python\ndef task_func(x):\n    return math.sqrt(x)\n```",
                "```python\ndef task_func(x):\n    return -1\n```",
                "```python\ndef task_func(x):\n    return math.sqrt(x)\n```",
                "bad syntax (",
            ],
            test=[test_code] * 4,
            code_prompt=[code_prompt] * 4,
            entry_point=["task_func"] * 4,
            log_metric=lambda k, v: logged.__setitem__(k, v),
        )
        self.assertEqual(rewards, [1.0, 0.0, 1.0, 0.0])
        self.assertAlmostEqual(logged["gym/exact_pass_rate"], 0.5)
        self.assertAlmostEqual(logged["gym/syntax_error_rate"], 0.25)

    def test_boilerplate_strip_prevents_false_contamination_and_detects_real_leak(self) -> None:
        eval_p = "Calculate rolling weekly mean of warehouse product demand.\nYou should write self-contained code starting with:\n```python\ndef task_func(df):\n```"
        sets, grams = build_prompt_fingerprints([calib.strip_prompt_boilerplate(eval_p)])

        clean_p = "Compute patient wait time IQR across hospital departments.\nYou should write self-contained code starting with:\n```python\ndef task_func(df):\n```"
        self.assertIsNone(is_prompt_contaminated(calib.strip_prompt_boilerplate(clean_p), sets, grams))

        leaked_p = "Calculate rolling weekly mean of warehouse product demand per site.\nYou should write self-contained code starting with:\n```python\ndef task_func(df):\n```"
        self.assertEqual(is_prompt_contaminated(calib.strip_prompt_boilerplate(leaked_p), sets, grams), "7gram_match")

    def test_load_multi_json_and_raw_dataset_and_merge(self) -> None:
        raw_path = os.path.join(ROOT_DIR, "data", "custom_bcb_raw.json")
        tasks = calib.load_multi_json(raw_path)
        self.assertEqual(len(tasks), 640)
        self.assertEqual(len({t["task_id"] for t in tasks}), len(tasks))

        v5_path = os.path.join(ROOT_DIR, "data", "custom_bcb_raw_v5.json")
        self.assertTrue(os.path.isfile(v5_path))
        self.assertEqual(len(calib.load_multi_json(v5_path)), 60)

        v6_path = os.path.join(ROOT_DIR, "data", "custom_bcb_raw_v6.json")
        self.assertTrue(os.path.isfile(v6_path))
        self.assertEqual(len(calib.load_multi_json(v6_path)), 100)

        seed_path = os.path.join(ROOT_DIR, "data", "custom_bcb_seed_goldilocks.jsonl")
        rem_path = os.path.join(ROOT_DIR, "data", "custom_bcb_remaining_k8.json")
        self.assertTrue(os.path.isfile(seed_path) and os.path.isfile(rem_path))
        seed_rows = [json.loads(ln) for ln in open(seed_path, encoding="utf-8") if ln.strip()]
        rem_rows = calib.load_multi_json(rem_path)
        self.assertEqual(len(seed_rows), 265)
        self.assertEqual(len(rem_rows), 175)
        self.assertEqual(len({r["task_id"] for r in seed_rows} & {r["task_id"] for r in rem_rows}), 0)

        gold_file = os.path.join(ROOT_DIR, "data", "custom_bcb_goldilocks_train.jsonl")
        self.assertTrue(os.path.isfile(gold_file))
        with open(gold_file, encoding="utf-8") as fh:
            g_rows = [json.loads(ln) for ln in fh if ln.strip()]
        self.assertEqual(len(g_rows), 361)
        self.assertEqual(len({r["task_id"] for r in g_rows}), 361)

        nb_path = os.path.join(ROOT_DIR, "notebooks", "kaggle_1.5b_bcb_full_rl.ipynb")
        self.assertTrue(os.path.isfile(nb_path))
        with open(nb_path, encoding="utf-8") as fh:
            nb = json.load(fh)
        self.assertEqual(nb.get("nbformat"), 4)
        code_cells = [c for c in nb["cells"] if c.get("cell_type") == "code"]
        self.assertEqual(len(code_cells), 6)
        import ast
        for idx, cell in enumerate(code_cells):
            ast.parse("".join(cell["source"]), filename=f"full_rl_cell_{idx}")
        full_src = "\n".join("".join(c["source"]) for c in code_cells)
        for marker in (
            "14_eval_bcb_parallel.py",
            "12_calibrate_custom_bcb.py",
            "13_train_grpo_bcb.py",
            "K_ROLLOUTS = 8",
            "--multi_gpu",
            "CUDA_DEVICE_ORDER",
            "--gen-batch-size",
            "--batch-size",
            "--train-file",
            "custom_bcb_goldilocks_train.jsonl",
            "custom_bcb_verified_pool.jsonl",
            "final_adapter",
        ):
            self.assertIn(marker, full_src)

        multi_path = os.path.join(self.tmpdir, "multi.json")
        with open(multi_path, "w", encoding="utf-8") as fh:
            fh.write(json.dumps([tasks[0]]) + "\n\n" + json.dumps([tasks[0], tasks[1]]))
        deduped = calib.load_multi_json(multi_path)
        self.assertEqual(len(deduped), 2)

        for shard, bucket, passes in ((0, "goldilocks", 2), (1, "too_easy", 4)):
            vp, cp = calib.shard_paths(self.tmpdir, "t", shard)
            with open(vp, "w", encoding="utf-8") as fh:
                fh.write(json.dumps({"task_id": f"X/{shard}", "bucket": bucket, "passes": passes, "k": 4}) + "\n")
            with open(cp, "w", encoding="utf-8") as fh:
                fh.write(json.dumps({"task_id": f"X/{shard}", "status": bucket, "passes": passes, "k": 4}) + "\n")
        calib.merge_shards(self.tmpdir, "t", 2)
        with open(os.path.join(self.tmpdir, "t_goldilocks_train.jsonl"), "r", encoding="utf-8") as fh:
            gold = [json.loads(ln) for ln in fh if ln.strip()]
        self.assertEqual(len(gold), 1)
        self.assertEqual(gold[0]["task_id"], "X/0")

    def test_parallel_eval_merge_and_lib_parse(self) -> None:
        eval_path = os.path.join(ROOT_DIR, "scripts", "14_eval_bcb_parallel.py")
        spec = importlib.util.spec_from_file_location("eval_bcb_par", eval_path)
        ev = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(ev)

        self.assertEqual(ev.parse_libs("['pandas', 'numpy']"), ["pandas", "numpy"])
        ids_file = os.path.join(self.tmpdir, "ids.json")
        json.dump(["BCB/0", "BCB/1"], open(ids_file, "w"))
        for s, tid, ok in ((0, "BCB/0", True), (1, "BCB/1", False)):
            with open(ev.shard_path(self.tmpdir, "base", s), "w") as fh:
                fh.write(json.dumps({
                    "task_id": tid, "libs": ["pandas"], "passed": ok,
                    "status": "passed" if ok else "runtime_error",
                    "prep_status": "ok", "hit_token_limit": False,
                    "gen_tokens": 100, "error": "ValueError: bad" if not ok else "",
                }) + "\n")
        ev.summarize_and_merge(self.tmpdir, "base", 2, ids_file)
        rep = os.path.join(self.tmpdir, "base_bigcodebench_report.jsonl")
        self.assertEqual(sum(1 for _ in open(rep)), 2)

    def test_batched_async_calibration_and_eval_pipelines(self) -> None:
        from unittest.mock import patch
        import torch

        class _Enc(dict):
            def to(self, _dev):
                return self

        class _FakeTokenizer:
            padding_side = "left"
            pad_token = "<pad>"
            pad_token_id = 0
            eos_token = "<eos>"
            eos_token_id = 2

            def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=True):
                return msgs[0]["content"]

            def __call__(self, prompts, return_tensors="pt", padding=True):
                return _Enc({"input_ids": torch.ones((len(prompts), 3), dtype=torch.long)})

            def decode(self, token_ids, skip_special_tokens=True):
                body = "    return x * 2" if int(token_ids[0].item()) == 9 else "    return x + 1"
                return f"```python\ndef task_func(x):\n{body}\n```"

        class _FakeCalibModel:
            device = "cpu"

            def generate(self, **kwargs):
                bs = kwargs["input_ids"].shape[0]
                k = kwargs["num_return_sequences"]
                rows = []
                for b in range(bs):
                    for j in range(k):
                        tok = 9 if (b + j) % 2 == 0 else 8
                        rows.append([1, 1, 1, tok, 2])
                return torch.tensor(rows, dtype=torch.long)

        sample_tasks = [
            {
                "task_id": f"Batched/{i}",
                "libs": ["math"],
                "entry_point": "task_func",
                "instruct_prompt": f"Multiply input x by 2 (variant {i}).",
                "code_prompt": "def task_func(x):",
                "canonical_solution": "    return x * 2",
                "test": (
                    "import unittest\n"
                    "class TestCases(unittest.TestCase):\n"
                    "    def test_a(self): self.assertEqual(task_func(3), 6)\n"
                    "    def test_b(self): self.assertEqual(task_func(0), 0)\n"
                ),
            }
            for i in range(3)
        ]
        raw_in = os.path.join(self.tmpdir, "raw.json")
        json.dump(sample_tasks, open(raw_in, "w"))

        with (
            patch.object(calib, "load_eval_fingerprints", return_value=([], set())),
            patch.object(calib, "load_model", return_value=(_FakeCalibModel(), _FakeTokenizer())),
            patch("torch.cuda.get_device_name", return_value="Mock T4"),
            patch.object(
                sys,
                "argv",
                [
                    "12_calibrate_custom_bcb.py",
                    "--input", raw_in,
                    "--out-dir", self.tmpdir,
                    "--tag", "bat",
                    "--k", "2",
                    "--gen-batch-size", "2",
                    "--eval-workers", "2",
                ],
            ),
        ):
            calib.main()

        gold_rows = [json.loads(ln) for ln in open(os.path.join(self.tmpdir, "bat_goldilocks_train.jsonl"))]
        self.assertEqual(len(gold_rows), 3)
        self.assertEqual([r["passes"] for r in gold_rows], [1, 1, 1])

        eval_path = os.path.join(ROOT_DIR, "scripts", "14_eval_bcb_parallel.py")
        spec = importlib.util.spec_from_file_location("eval_bcb_par2", eval_path)
        ev = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(ev)

        class _FakeEvalModel:
            device = "cpu"
            def eval(self): return self
            def generate(self, **kwargs):
                bs = kwargs["input_ids"].shape[0]
                return torch.tensor([[1, 1, 1, 9 if b % 2 == 0 else 8, 2] for b in range(bs)], dtype=torch.long)

        ids_p = os.path.join(self.tmpdir, "ev_ids.json")
        json.dump([t["task_id"] for t in sample_tasks], open(ids_p, "w"))
        fake_ds = [{**t, "libs": str(t["libs"])} for t in sample_tasks]

        with (
            patch("torch.cuda.is_available", return_value=True),
            patch("torch.cuda.set_device", return_value=None),
            patch("torch.cuda.get_device_capability", return_value=(7, 5)),
            patch("torch.cuda.get_device_name", return_value="Mock T4"),
            patch.object(ev, "load_dataset", return_value=fake_ds),
            patch.object(ev.AutoTokenizer, "from_pretrained", return_value=_FakeTokenizer()),
            patch.object(ev.AutoModelForCausalLM, "from_pretrained", return_value=_FakeEvalModel()),
            patch.object(
                sys,
                "argv",
                [
                    "14_eval_bcb_parallel.py",
                    "--ids-file", ids_p,
                    "--out-dir", self.tmpdir,
                    "--tag", "evbat",
                    "--batch-size", "2",
                    "--eval-workers", "2",
                ],
            ),
        ):
            ev.main()

        ev_rows = [json.loads(ln) for ln in open(os.path.join(self.tmpdir, "evbat_bigcodebench_report.jsonl"))]
        self.assertEqual([r["passed"] for r in ev_rows], [True, False, True])
        self.assertEqual([r["gen_tokens"] for r in ev_rows], [2, 2, 2])

    def test_stage2_continual_rl_merge_and_v7_assets(self) -> None:
        import ast
        from unittest.mock import MagicMock, patch

        # 1. Verify scripts/12_calibrate_custom_bcb.py forwards --lora-dir to load_model
        raw_in = os.path.join(self.tmpdir, "raw_s2.json")
        json.dump(
            [{
                "task_id": "S2/1",
                "libs": ["math"],
                "entry_point": "task_func",
                "instruct_prompt": "Double x",
                "code_prompt": "def task_func(x):",
                "canonical_solution": "    return x * 2",
                "test": (
                    "import unittest\nclass TestCases(unittest.TestCase):\n"
                    "    def test_a(self): self.assertEqual(task_func(2), 4)\n"
                    "    def test_b(self): self.assertEqual(task_func(0), 0)\n"
                ),
            }],
            open(raw_in, "w"),
        )
        fake_lm = MagicMock()
        fake_tok = MagicMock()
        fake_tok.return_value = MagicMock(to=lambda _: {"input_ids": __import__("torch").ones((1, 2), dtype=__import__("torch").long)})
        fake_tok.decode.return_value = "def task_func(x): return x * 2"
        fake_lm.generate.return_value = __import__("torch").ones((2, 4), dtype=__import__("torch").long)

        with (
            patch.object(calib, "load_eval_fingerprints", return_value=([], set())),
            patch.object(calib, "load_model", return_value=(fake_lm, fake_tok)) as mock_load,
            patch("torch.cuda.get_device_name", return_value="Mock T4"),
            patch.object(
                sys,
                "argv",
                [
                    "12_calibrate_custom_bcb.py",
                    "--input", raw_in,
                    "--out-dir", self.tmpdir,
                    "--tag", "s2",
                    "--lora-dir", "/fake/stage1_adapter",
                    "--k", "2",
                    "--gen-batch-size", "1",
                ],
            ),
        ):
            calib.main()
        mock_load.assert_called_once_with("Qwen/Qwen2.5-Coder-1.5B-Instruct", use_4bit=False, lora_dir="/fake/stage1_adapter")

        # 2. Verify scripts/13_train_grpo_bcb.py --precache --init-adapter merges cleanly
        train_path = os.path.join(ROOT_DIR, "scripts", "13_train_grpo_bcb.py")
        spec = importlib.util.spec_from_file_location("train_grpo_bcb_s2", train_path)
        tr_mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(tr_mod)

        merged_dir = os.path.join(self.tmpdir, "merged_init")
        fake_base = MagicMock()
        fake_merged = MagicMock()
        fake_merged.to.return_value = fake_merged

        def _fake_save(out_dir, **kwargs):
            os.makedirs(out_dir, exist_ok=True)
            with open(os.path.join(out_dir, "config.json"), "w") as fh:
                fh.write("{}")

        fake_merged.save_pretrained.side_effect = _fake_save
        fake_peft_wrap = MagicMock()
        fake_peft_wrap.merge_and_unload.return_value = fake_merged
        fake_tok_obj = MagicMock()

        with (
            patch("torch.cuda.is_available", return_value=False),
            patch.object(tr_mod, "snapshot_download", return_value=None),
            patch.object(tr_mod.AutoModelForCausalLM, "from_pretrained", return_value=fake_base) as m_base,
            patch.object(tr_mod.PeftModel, "from_pretrained", return_value=fake_peft_wrap) as m_peft,
            patch.object(tr_mod.AutoTokenizer, "from_pretrained", return_value=fake_tok_obj),
            patch.object(
                sys,
                "argv",
                [
                    "13_train_grpo_bcb.py",
                    "--precache",
                    "--model-dir", self.tmpdir,
                    "--init-adapter", "/fake/stage1",
                    "--merged-init-dir", merged_dir,
                ],
            ),
        ):
            tr_mod.main()

        m_base.assert_called_once()
        m_peft.assert_called_once_with(fake_base, "/fake/stage1")
        fake_peft_wrap.merge_and_unload.assert_called_once()
        self.assertTrue(os.path.isfile(os.path.join(merged_dir, ".merge_done")))

        # Second call hits .merge_done cache without re-merging
        m_peft.reset_mock()
        with patch.object(tr_mod.PeftModel, "from_pretrained") as m_peft2:
            out = tr_mod.prepare_merged_init_model(self.tmpdir, "/fake/stage1", merged_dir)
            self.assertEqual(out, merged_dir)
            m_peft2.assert_not_called()

        # 3. Validate data/custom_bcb_raw_v7.json schema, AST, and sample execution
        v7_path = os.path.join(ROOT_DIR, "data", "custom_bcb_raw_v7.json")
        v7 = json.load(open(v7_path, encoding="utf-8"))
        self.assertEqual(len(v7), 90)
        self.assertEqual(len({t["task_id"] for t in v7}), 90)
        by_tid = {t["task_id"]: t for t in v7}
        for t in v7:
            ast.parse(f"{t['code_prompt']}\n{t['canonical_solution']}\n")
            ast.parse(t["test"])
        for tid in ("OsFileV7/1", "OsFileV7/24", "ImportTrapV7/4", "MockApiBinV7/11", "PdSkRandV7/13"):
            t = by_tid[tid]
            res = verify_task_quality(t["code_prompt"], t["canonical_solution"], t["test"], t["entry_point"], timeout_s=5.0, min_tests=2)
            self.assertTrue(res.ok, f"{tid}: {res}")

        # 4. Validate notebooks/kaggle_1.5b_stage2_polish.ipynb structure & Python syntax
        nb_path = os.path.join(ROOT_DIR, "notebooks", "kaggle_1.5b_stage2_polish.ipynb")
        nb = json.load(open(nb_path, encoding="utf-8"))
        self.assertEqual(len(nb["cells"]), 5)
        for idx, cell in enumerate(nb["cells"]):
            if cell["cell_type"] != "code":
                continue
            lines = cell["source"]
            if lines and lines[0].lstrip().startswith("%%bash"):
                bash_txt = "".join(lines)
                self.assertIn("--init-adapter", bash_txt)
                self.assertIn("--merged-init-dir", bash_txt)
                continue
            ast.parse("".join(lines), filename=f"stage2_cell_{idx}")

    def test_sft_warmup_multi_input_exclude_and_two_turn_eval(self) -> None:
        import ast
        from unittest.mock import MagicMock, patch
        import torch

        # 1. Multi-input loading + exclude filtering in 12_calibrate_custom_bcb.py
        f1 = os.path.join(self.tmpdir, "part1.json")
        f2 = os.path.join(self.tmpdir, "part2.json")
        ex = os.path.join(self.tmpdir, "ex.jsonl")
        t1 = {
            "task_id": "M/1", "libs": ["math"], "entry_point": "task_func",
            "instruct_prompt": "Return x + 1", "code_prompt": "def task_func(x):",
            "canonical_solution": "    return x + 1",
            "test": "import unittest\nclass TestCases(unittest.TestCase):\n    def test_a(self): self.assertEqual(task_func(2), 3)\n    def test_b(self): self.assertEqual(task_func(0), 1)\n",
        }
        t2 = {
            "task_id": "M/2", "libs": ["math"], "entry_point": "task_func",
            "instruct_prompt": "Return x * 3", "code_prompt": "def task_func(x):",
            "canonical_solution": "    return x * 3",
            "test": "import unittest\nclass TestCases(unittest.TestCase):\n    def test_a(self): self.assertEqual(task_func(2), 6)\n    def test_b(self): self.assertEqual(task_func(0), 0)\n",
        }
        with open(f1, "w") as fh:
            json.dump([t1], fh)
        with open(f2, "w") as fh:
            json.dump([t2], fh)
        with open(ex, "w") as fh:
            fh.write(json.dumps({"task_id": "M/1"}) + "\n")

        loaded = calib.load_multi_json([f1, f2])
        self.assertEqual([t["task_id"] for t in loaded], ["M/1", "M/2"])
        excluded = calib.load_excluded_task_ids([ex])
        self.assertEqual(excluded, {"M/1"})

        # 2. SFT warmup verification, label masking, and collator padding
        sft_path = os.path.join(ROOT_DIR, "scripts", "15_sft_warmup_bcb.py")
        spec = importlib.util.spec_from_file_location("sft_warmup_mod", sft_path)
        sft_mod = importlib.util.module_from_spec(spec)
        sys.modules["sft_warmup_mod"] = sft_mod
        spec.loader.exec_module(sft_mod)

        cache_p = os.path.join(self.tmpdir, "sft_cache.jsonl")
        with patch.object(sft_mod.calib_mod, "load_eval_fingerprints", return_value=([], set())):
            examples = sft_mod.build_clean_sft_examples(
                inputs=[f1, f2], cache_path=cache_p, exclude_paths=[ex],
                replay_path=None, max_replay=0, workers=1, skip_verify=False,
            )
        self.assertEqual([e["task_id"] for e in examples], ["M/2"])

        class _MockSftTok:
            pad_token_id = 0
            def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=False):
                return "|".join(f"{m['role']}:{m['content']}" for m in msgs) + ("|" if add_generation_prompt else "")
            def __call__(self, text, add_special_tokens=False):
                return {"input_ids": [ord(c) for c in text]}

        ds = sft_mod.SftCodeDataset(examples, _MockSftTok(), max_seq_len=512)
        self.assertEqual(len(ds), 1)
        item = ds[0]
        self.assertTrue(any(v == -100 for v in item["labels"]))
        self.assertTrue(any(v != -100 for v in item["labels"]))
        batch = sft_mod.SftDataCollator(pad_token_id=0)([item, {"input_ids": [5, 6], "attention_mask": [1, 1], "labels": [-100, 6]}])
        self.assertEqual(batch["input_ids"].shape[0], 2)
        self.assertEqual(int(batch["labels"][1, -1].item()), -100)

        # 3. 2-Turn Docker-free repair & Pass@k in 14_eval_bcb_parallel.py
        eval_path = os.path.join(ROOT_DIR, "scripts", "14_eval_bcb_parallel.py")
        spec_ev = importlib.util.spec_from_file_location("eval_bcb_2t", eval_path)
        ev = importlib.util.module_from_spec(spec_ev)
        sys.modules["eval_bcb_2t"] = ev
        spec_ev.loader.exec_module(ev)

        blind_msg = ev.build_repair_feedback_prompt("assertion_error", "AssertionError: 2 != 6", "blind_assertions")
        self.assertNotIn("2 != 6", blind_msg)
        rt_msg = ev.build_repair_feedback_prompt("runtime_error", "NameError: name 'plt' is not defined", "blind_assertions")
        self.assertIn("plt", rt_msg)

        class _TwoTurnTok:
            pad_token = "<pad>"
            eos_token = "<eos>"
            pad_token_id = 0
            eos_token_id = 2
            padding_side = "left"
            def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=True):
                return str(len(msgs))
            def __call__(self, texts, return_tensors="pt", padding=True):
                class _Inp(dict):
                    def to(self, _): return self
                return _Inp({"input_ids": torch.ones((len(texts), 3), dtype=torch.long)})
            def decode(self, ids, skip_special_tokens=True):
                tok = int(ids[0].item())
                return "def task_func(x): return 0" if tok == 8 else "def task_func(x): return x * 3"

        class _TwoTurnModel:
            device = "cpu"
            calls = 0
            def eval(self): return self
            def generate(self, **kwargs):
                self.calls += 1
                bs = kwargs["input_ids"].shape[0]
                if kwargs.get("num_return_sequences", 1) > 1:
                    k = kwargs["num_return_sequences"]
                    rows = []
                    for _ in range(bs):
                        rows.append([1, 1, 1, 8, 2])
                        rows.append([1, 1, 1, 9, 2])
                    return torch.tensor(rows, dtype=torch.long)
                tok = 8 if self.calls == 1 else 9
                return torch.tensor([[1, 1, 1, tok, 2] for _ in range(bs)], dtype=torch.long)

        ids_p = os.path.join(self.tmpdir, "ids_2t.json")
        with open(ids_p, "w") as fh:
            json.dump(["M/2"], fh)
        fake_ds = [{**t2, "libs": str(t2["libs"])}]

        with (
            patch("torch.cuda.is_available", return_value=True),
            patch("torch.cuda.set_device", return_value=None),
            patch("torch.cuda.get_device_capability", return_value=(7, 5)),
            patch("torch.cuda.get_device_name", return_value="Mock T4"),
            patch.object(ev, "load_dataset", return_value=fake_ds),
            patch.object(ev.AutoTokenizer, "from_pretrained", return_value=_TwoTurnTok()),
            patch.object(ev.AutoModelForCausalLM, "from_pretrained", return_value=_TwoTurnModel()),
            patch.object(
                sys,
                "argv",
                [
                    "14_eval_bcb_parallel.py", "--ids-file", ids_p, "--out-dir", self.tmpdir,
                    "--tag", "t2", "--batch-size", "2", "--max-turns", "2", "--repair-mode", "blind_assertions",
                ],
            ),
        ):
            ev.main()
        with open(os.path.join(self.tmpdir, "t2_bigcodebench_report.jsonl")) as fh:
            rows_2t = [json.loads(ln) for ln in fh if ln.strip()]
        self.assertEqual(len(rows_2t), 1)
        self.assertFalse(rows_2t[0]["turn1_passed"])
        self.assertTrue(rows_2t[0]["passed"])
        self.assertEqual(rows_2t[0]["turns_used"], 2)

        # Pass@2 check
        with (
            patch("torch.cuda.is_available", return_value=True),
            patch("torch.cuda.set_device", return_value=None),
            patch("torch.cuda.get_device_capability", return_value=(7, 5)),
            patch("torch.cuda.get_device_name", return_value="Mock T4"),
            patch.object(ev, "load_dataset", return_value=fake_ds),
            patch.object(ev.AutoTokenizer, "from_pretrained", return_value=_TwoTurnTok()),
            patch.object(ev.AutoModelForCausalLM, "from_pretrained", return_value=_TwoTurnModel()),
            patch.object(
                sys,
                "argv",
                ["14_eval_bcb_parallel.py", "--ids-file", ids_p, "--out-dir", self.tmpdir, "--tag", "p2", "--batch-size", "1", "--k", "2"],
            ),
        ):
            ev.main()
        with open(os.path.join(self.tmpdir, "p2_bigcodebench_report.jsonl")) as fh:
            rows_p2 = [json.loads(ln) for ln in fh if ln.strip()]
        self.assertTrue(rows_p2[0]["passed"])
        self.assertEqual(rows_p2[0]["passes"], 1)
        self.assertEqual(rows_p2[0]["k"], 2)

        # 4. Max-out notebook structure & Python AST syntax
        max_nb_path = os.path.join(ROOT_DIR, "notebooks", "kaggle_1.5b_max_out.ipynb")
        with open(max_nb_path, encoding="utf-8") as fh:
            max_nb = json.load(fh)
        self.assertEqual(len(max_nb["cells"]), 6)
        for idx, cell in enumerate(max_nb["cells"]):
            if cell["cell_type"] != "code":
                continue
            lines = cell["source"]
            if lines and lines[0].lstrip().startswith("%%bash"):
                txt = "".join(lines)
                self.assertIn("--lr", txt)
                continue
            ast.parse("".join(lines), filename=f"max_out_cell_{idx}")


if __name__ == "__main__":
    unittest.main()
