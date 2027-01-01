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


if __name__ == "__main__":
    unittest.main()
