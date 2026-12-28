"""Verifiable reward functions and TRL GRPO adapters for coding RL."""

from dataclasses import dataclass
from typing import Any, Callable

from gym_env.extractor import extract_and_validate
from gym_env.sandbox import (
    extract_test_function_names,
    run_python_test_suite,
    run_python_tests,
)


@dataclass(frozen=True)
class RewardBreakdown:
    """Detailed breakdown of how a completion was scored by the Gym verifier."""

    reward: float
    status: str
    had_code_block: bool
    syntax_ok: bool
    has_entry_point: bool
    passed_count: int
    total_count: int
    error_msg: str | None = None


def _completion_to_text(completion: Any) -> str:
    """Normalize TRL completion inputs (plain string or chat message list) to text."""
    if isinstance(completion, str):
        return completion
    if isinstance(completion, list):
        parts = []
        for msg in completion:
            if isinstance(msg, dict) and "content" in msg:
                parts.append(str(msg["content"]))
            else:
                parts.append(str(msg))
        return "\n".join(parts)
    if isinstance(completion, dict) and "content" in completion:
        return str(completion["content"])
    return str(completion)


def _count_expected_tests(
    test_cases: list[str] | None,
    test_suite: str | None,
) -> int:
    if test_cases:
        return len(test_cases)
    if test_suite:
        try:
            return max(1, len(extract_test_function_names(test_suite)))
        except SyntaxError:
            return 1
    raise ValueError("Provide either test_cases or test_suite")


def compute_reward(
    completion: str,
    test_cases: list[str] | None = None,
    entry_point: str | None = None,
    mode: str = "shaped",
    timeout_s: float = 2.0,
    test_suite: str | None = None,
) -> RewardBreakdown:
    """Score a generated coding completion against hidden unit tests.

    Accepts either `test_cases` (list of assert strings) or `test_suite`
    (KodCode-style Python module with `def test_*()` functions).

    Modes:
    - "binary": Pure RLVR (1.0 if all tests pass, else 0.0). Minimal reward-hacking
      surface, best once baseline pass rate is non-trivial.
    - "shaped": Small credit for clean fenced formatting + valid AST + entry point,
      proportional credit for partial unit tests passed, and a +0.20 bonus only when
      100% of tests pass (capping partial solutions at 0.80 < 1.00).
    """
    if mode not in ("binary", "shaped"):
        raise ValueError(f"Unsupported reward mode: {mode}")

    total = _count_expected_tests(test_cases, test_suite)
    extracted = extract_and_validate(completion, entry_point=entry_point)

    if not extracted.syntax_ok:
        return RewardBreakdown(
            reward=0.0,
            status="syntax_error",
            had_code_block=extracted.had_code_block,
            syntax_ok=False,
            has_entry_point=False,
            passed_count=0,
            total_count=total,
            error_msg=extracted.error,
        )

    if not extracted.has_entry_point:
        base = 0.05 if (mode == "shaped" and extracted.had_code_block) else 0.0
        return RewardBreakdown(
            reward=base,
            status="missing_entry_point",
            had_code_block=extracted.had_code_block,
            syntax_ok=True,
            has_entry_point=False,
            passed_count=0,
            total_count=total,
            error_msg=extracted.error,
        )

    if test_suite is not None:
        exec_res = run_python_test_suite(extracted.code, test_suite, timeout_s=timeout_s)
    else:
        exec_res = run_python_tests(extracted.code, test_cases or [], timeout_s=timeout_s)

    if exec_res.status == "blocked_cheat":
        return RewardBreakdown(
            reward=0.0,
            status="blocked_cheat",
            had_code_block=extracted.had_code_block,
            syntax_ok=True,
            has_entry_point=True,
            passed_count=0,
            total_count=exec_res.total_count,
            error_msg=exec_res.error_msg,
        )

    if mode == "binary":
        reward = 1.0 if exec_res.status == "passed" else 0.0
    else:
        reward = 0.10  # valid AST + expected entry_point exists
        if extracted.had_code_block:
            reward += 0.05
        reward += 0.65 * (exec_res.passed_count / max(1, exec_res.total_count))
        if exec_res.status == "passed":
            reward += 0.20

    return RewardBreakdown(
        reward=round(reward, 6),
        status=exec_res.status,
        had_code_block=extracted.had_code_block,
        syntax_ok=True,
        has_entry_point=True,
        passed_count=exec_res.passed_count,
        total_count=exec_res.total_count,
        error_msg=exec_res.error_msg,
    )


def make_trl_reward_func(
    mode: str = "shaped",
    timeout_s: float = 2.0,
) -> Callable[..., list[float]]:
    """Build a TRL GRPOTrainer-compatible reward callable.

    Supports dataset columns `test_cases` (list[str]) and/or `test_suite` (str),
    alongside optional `entry_point`.
    """

    def verifiable_code_reward(
        completions: list[Any],
        test_cases: list[list[str] | None] | None = None,
        test_suite: list[str | None] | None = None,
        entry_point: list[str | None] | None = None,
        **kwargs: Any,
    ) -> list[float]:
        n = len(completions)
        tc_list = test_cases if test_cases is not None else [None] * n
        ts_list = test_suite if test_suite is not None else [None] * n
        ep_list = entry_point if entry_point is not None else [None] * n

        rewards: list[float] = []
        for comp, cases, suite, ep in zip(completions, tc_list, ts_list, ep_list):
            text = _completion_to_text(comp)
            breakdown = compute_reward(
                text,
                test_cases=cases,
                test_suite=suite,
                entry_point=ep,
                mode=mode,
                timeout_s=timeout_s,
            )
            rewards.append(breakdown.reward)
        return rewards

    verifiable_code_reward.__name__ = f"verifiable_code_reward_{mode}"
    return verifiable_code_reward
