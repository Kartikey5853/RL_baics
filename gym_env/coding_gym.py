"""Gymnasium-style environment wrapper for single-turn and multi-turn coding RL."""

from dataclasses import dataclass, field
from typing import Any

from gym_env.rewards import RewardBreakdown, compute_reward


@dataclass(frozen=True)
class CodingTask:
    """A verifiable coding exercise with hidden assert cases or a `def test_*()` suite."""

    task_id: str
    prompt: str
    entry_point: str | None
    test_cases: list[str] = field(default_factory=list)
    test_suite: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


class CodingGymEnv:
    """Stateful RL environment supporting single-turn or multi-turn self-debugging.

    Turn loop:
      obs = env.reset(task)
      obs, reward, done, info = env.step(model_completion)
    If max_turns > 1 and the first submission fails, `obs` contains the exact
    sandbox failure feedback so an agent can patch its own bug on the next turn.
    """

    def __init__(
        self,
        reward_mode: str = "shaped",
        max_turns: int = 1,
        timeout_s: float = 2.0,
    ) -> None:
        if max_turns < 1:
            raise ValueError("max_turns must be >= 1")
        self.reward_mode = reward_mode
        self.max_turns = max_turns
        self.timeout_s = timeout_s
        self._task: CodingTask | None = None
        self._turn = 0
        self._done = False
        self._history: list[RewardBreakdown] = []

    def reset(self, task: CodingTask) -> str:
        """Reset episode state to a new coding task and return the initial prompt."""
        self._task = task
        self._turn = 0
        self._done = False
        self._history = []
        return task.prompt

    def step(self, action: str) -> tuple[str, float, bool, dict[str, Any]]:
        """Evaluate the model's completion in the sandbox and return (obs, reward, done, info)."""
        if self._task is None:
            raise RuntimeError("Call reset(task) before step(action)")
        if self._done:
            raise RuntimeError("Episode is already finished; call reset(task)")

        self._turn += 1
        breakdown = compute_reward(
            action,
            test_cases=self._task.test_cases or None,
            test_suite=self._task.test_suite,
            entry_point=self._task.entry_point,
            mode=self.reward_mode,
            timeout_s=self.timeout_s,
        )
        self._history.append(breakdown)

        solved = breakdown.status == "passed"
        self._done = solved or (self._turn >= self.max_turns)

        if solved:
            obs = f"All {breakdown.total_count} tests passed."
        elif self._done:
            obs = f"Episode finished ({breakdown.status}): {breakdown.error_msg or 'tests failed'}"
        else:
            obs = (
                f"Execution feedback ({breakdown.passed_count}/{breakdown.total_count} passed, "
                f"status={breakdown.status}):\n{breakdown.error_msg or 'Assertion failed.'}\n"
                "Fix the implementation and output the full updated Python code in a ```python block."
            )

        info = {
            "task_id": self._task.task_id,
            "turn": self._turn,
            "status": breakdown.status,
            "passed_count": breakdown.passed_count,
            "total_count": breakdown.total_count,
            "had_code_block": breakdown.had_code_block,
            "syntax_ok": breakdown.syntax_ok,
            "has_entry_point": breakdown.has_entry_point,
            "error_msg": breakdown.error_msg,
        }
        return obs, breakdown.reward, self._done, info
