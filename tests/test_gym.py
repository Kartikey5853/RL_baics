"""Unit tests for the coding RL Gym verifier, sandbox, and reward functions.

Data Lab rule: test your verifier on valid, buggy, hanging, and reward-hacking
solutions BEFORE spending GPU time on RL training.
"""

import os
import sys
import time
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from gym_env import (
    CodingGymEnv,
    CodingTask,
    compute_reward,
    extract_and_validate,
    make_trl_reward_func,
    run_python_test_suite,
    run_python_tests,
)


class TestExtractor(unittest.TestCase):
    def test_extracts_fenced_python(self) -> None:
        text = "Here is the solution:\n```python\ndef add(a, b):\n    return a + b\n```\nHope this helps!"
        res = extract_and_validate(text, entry_point="add")
        self.assertTrue(res.had_code_block)
        self.assertTrue(res.syntax_ok)
        self.assertTrue(res.has_entry_point)

    def test_prefers_last_valid_block(self) -> None:
        text = "```python\ndef add(a, b):\n    return a - b\n```\nCorrection:\n```python\ndef add(a, b):\n    return a + b\n```"
        res = extract_and_validate(text, entry_point="add")
        self.assertIn("return a + b", res.code)

    def test_handles_unclosed_truncated_fence(self) -> None:
        text = "```python\ndef add(a, b):\n    return a + b"
        res = extract_and_validate(text, entry_point="add")
        self.assertTrue(res.had_code_block)
        self.assertTrue(res.syntax_ok)
        self.assertTrue(res.has_entry_point)


class TestSandboxAndRewards(unittest.TestCase):
    TESTS = [
        "assert add(1, 2) == 3",
        "assert add(-1, 1) == 0",
        "assert add(0, 0) == 0",
    ]

    SUITE_WITH_IMPORT = (
        "from solution import add\n\n"
        "def test_positive():\n    assert add(1, 2) == 3\n\n"
        "def test_zero():\n    assert add(0, 0) == 0\n\n"
        "def test_negative():\n    assert add(-2, 1) == -1\n"
    )

    SUITE_DIRECT_CALL = (
        "def test_direct():\n    assert add(10, 5) == 15\n\n"
        "def test_direct_neg():\n    assert add(-1, -1) == -2\n"
    )

    def test_passing_solution_gets_full_reward(self) -> None:
        comp = "```python\ndef add(a, b):\n    return a + b\n```"
        shaped = compute_reward(comp, self.TESTS, entry_point="add", mode="shaped")
        binary = compute_reward(comp, self.TESTS, entry_point="add", mode="binary")
        self.assertEqual(shaped.status, "passed")
        self.assertEqual(shaped.reward, 1.0)
        self.assertEqual(binary.reward, 1.0)

    def test_partial_solution_never_reaches_full_reward(self) -> None:
        comp = "```python\ndef add(a, b):\n    return 3 if a == 1 else 999\n```"
        shaped = compute_reward(comp, self.TESTS, entry_point="add", mode="shaped")
        binary = compute_reward(comp, self.TESTS, entry_point="add", mode="binary")
        self.assertEqual(shaped.status, "assertion_error")
        self.assertEqual(shaped.passed_count, 1)
        self.assertGreater(shaped.reward, 0.15)
        self.assertLess(shaped.reward, 1.0)
        self.assertEqual(binary.reward, 0.0)

    def test_syntax_error_gets_zero(self) -> None:
        comp = "```python\ndef add(a, b)\n    return a + b\n```"
        shaped = compute_reward(comp, self.TESTS, entry_point="add", mode="shaped")
        self.assertEqual(shaped.status, "syntax_error")
        self.assertEqual(shaped.reward, 0.0)

    def test_infinite_loop_times_out_cleanly(self) -> None:
        code = "def add(a, b):\n    while True:\n        pass\n"
        t0 = time.monotonic()
        res = run_python_tests(code, self.TESTS, timeout_s=0.6)
        elapsed = time.monotonic() - t0
        self.assertEqual(res.status, "timeout")
        self.assertLess(elapsed, 2.0)

    def test_blocks_sys_exit_reward_hacking(self) -> None:
        comp = "```python\nimport sys\ndef add(a, b):\n    sys.exit(0)\n```"
        shaped = compute_reward(comp, self.TESTS, entry_point="add", mode="shaped")
        self.assertEqual(shaped.status, "blocked_cheat")
        self.assertEqual(shaped.reward, 0.0)

    def test_blocks_subprocess_import(self) -> None:
        comp = "```python\nimport subprocess\ndef add(a, b):\n    return a + b\n```"
        shaped = compute_reward(comp, self.TESTS, entry_point="add", mode="shaped")
        self.assertEqual(shaped.status, "blocked_cheat")
        self.assertEqual(shaped.reward, 0.0)

    def test_kodcode_suite_from_solution_import(self) -> None:
        comp = "```python\ndef add(a, b):\n    return a + b\n```"
        res = compute_reward(comp, test_suite=self.SUITE_WITH_IMPORT, entry_point="add", mode="shaped")
        self.assertEqual(res.status, "passed")
        self.assertEqual(res.passed_count, 3)
        self.assertEqual(res.total_count, 3)
        self.assertEqual(res.reward, 1.0)

    def test_kodcode_suite_partial_credit(self) -> None:
        comp = "```python\ndef add(a, b):\n    return 3 if a == 1 else 0\n```"
        res = compute_reward(comp, test_suite=self.SUITE_WITH_IMPORT, entry_point="add", mode="shaped")
        self.assertEqual(res.status, "assertion_error")
        self.assertEqual(res.passed_count, 2)
        self.assertEqual(res.total_count, 3)
        self.assertLess(res.reward, 1.0)

    def test_kodcode_suite_direct_call_without_import(self) -> None:
        code = "def add(a, b):\n    return a + b\n"
        res = run_python_test_suite(code, self.SUITE_DIRECT_CALL)
        self.assertEqual(res.status, "passed")
        self.assertEqual(res.passed_count, 2)

    def test_trl_reward_adapter_handles_test_suite(self) -> None:
        fn = make_trl_reward_func(mode="shaped")
        scores = fn(
            completions=["```python\ndef add(a, b):\n    return a + b\n```"],
            test_suite=[self.SUITE_WITH_IMPORT],
            entry_point=["add"],
        )
        self.assertEqual(scores, [1.0])

    def test_multiturn_gym_gives_error_feedback_then_solves(self) -> None:
        env = CodingGymEnv(reward_mode="shaped", max_turns=2)
        task = CodingTask(
            task_id="sample/0",
            prompt="Write def add(a, b)",
            entry_point="add",
            test_cases=self.TESTS,
        )
        env.reset(task)
        obs1, r1, done1, info1 = env.step("```python\ndef add(a, b):\n    return a - b\n```")
        self.assertFalse(done1)
        self.assertLess(r1, 1.0)
        self.assertIn("assertion_error", obs1)

        obs2, r2, done2, info2 = env.step("```python\ndef add(a, b):\n    return a + b\n```")
        self.assertTrue(done2)
        self.assertEqual(r2, 1.0)
        self.assertEqual(info2["turn"], 2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
