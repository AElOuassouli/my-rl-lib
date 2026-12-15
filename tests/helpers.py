"""Assertion helpers and small environments shared by the learning tests."""

from typing import Any

from pydantic import Field

from my_rl_lib.environments.abstract import (
    Environment,
    EnvironmentType,
    RenderMode,
    RenderPolicyOptions,
    StepResult,
)
from my_rl_lib.values.action_state import ActionStateValues


def get_single_updated_action_value(
    values: ActionStateValues[Any, Any], state: Any = 0, initial_value: float = 0.0
) -> tuple[Any, float]:
    """Return the only action of `state` whose value moved away from `initial_value`.

    Greedy policies break ties randomly, so from zero-initialised values the first action
    taken is any of the tied actions. Tests that check the arithmetic of one update use
    this helper instead of assuming which action was taken. It also asserts that every
    other action of the state kept its initial value.
    """
    assert values.values is not None
    updated = {
        action: value for action, value in values.values[state].items() if value != initial_value
    }
    assert len(updated) == 1, f"expected exactly one updated action, got {updated}"
    return next(iter(updated.items()))


class FixedRewardBandit(Environment[int, int]):
    """A never-terminating single-state bandit whose arm ``a`` always pays ``rewards[a]``.

    It reports no step information (no `OptimalActionInfo`), records the actions taken in
    `actions_taken`, and is terminal from the start when `terminal` is True (to test that
    continuing-only algorithms reject it).
    """

    type: EnvironmentType = EnvironmentType.SIMULATOR
    rewards: list[float]
    terminal: bool = False
    actions_taken: list[int] = Field(default_factory=list)

    def get_states(self) -> list[int]:
        return [0]

    def get_actions_per_state(self) -> dict[int, list[int]]:
        return {0: list(range(len(self.rewards)))}

    def get_terminal_states(self) -> list[int]:
        return []

    def reset(self) -> int:
        self.current_state = 0
        return 0

    def get_current_possible_actions(self) -> list[int]:
        return list(range(len(self.rewards)))

    def is_current_state_terminal(self) -> bool:
        return self.terminal

    def step(self, action: int) -> StepResult[int]:
        self.actions_taken.append(action)
        return StepResult(next_state=0, reward=self.rewards[action])

    def render(self, mode: RenderMode = RenderMode.HUMAN) -> None:
        pass

    def render_policy(
        self, values: Any, options: list[RenderPolicyOptions], file_path: str | None = None
    ) -> None:
        pass

    def generate_agent_animation_greedy_policy_from_values(
        self, values: Any, number_episodes: int, fps: int = 10, file_path: str | None = None
    ) -> None:
        pass
