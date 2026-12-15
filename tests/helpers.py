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


class _StubBandit(Environment[int, int]):
    """Shared parts of the test bandits: never terminal (unless `terminal`), no rendering.

    It records the actions taken in `actions_taken`, and is terminal from the start when
    `terminal` is True (to test that continuing-only algorithms reject it).
    """

    type: EnvironmentType = EnvironmentType.SIMULATOR
    terminal: bool = False
    actions_taken: list[int] = Field(default_factory=list)

    def get_terminal_states(self) -> list[int]:
        return []

    def is_current_state_terminal(self) -> bool:
        return self.terminal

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


class FixedRewardBandit(_StubBandit):
    """A never-terminating single-state bandit whose arm ``a`` always pays ``rewards[a]``.

    It reports no step information (no `OptimalActionInfo`), records the actions taken in
    `actions_taken`, and is terminal from the start when `terminal` is True (to test that
    continuing-only algorithms reject it).
    """

    rewards: list[float]

    def get_states(self) -> list[int]:
        return [0]

    def get_actions_per_state(self) -> dict[int, list[int]]:
        return {0: list(range(len(self.rewards)))}

    def reset(self) -> int:
        self.current_state = 0
        return 0

    def get_current_possible_actions(self) -> list[int]:
        return list(range(len(self.rewards)))

    def step(self, action: int) -> StepResult[int]:
        self.actions_taken.append(action)
        return StepResult(next_state=0, reward=self.rewards[action])


class ScriptedStateBandit(_StubBandit):
    """A never-terminating contextual bandit whose states follow a fixed script.

    The state sequence is `state_script` (the state at step t is ``state_script[t]``,
    cycling when the run is longer than the script), whatever the actions taken, as in
    the associative search of Sutton & Barto §2.9. Arm ``a`` in state ``s`` always pays
    ``state_rewards[s][a]``. `reset` restarts the script and clears `actions_taken`.
    """

    state_rewards: dict[int, list[float]]
    state_script: list[int]
    step_index: int = 0

    def get_states(self) -> list[int]:
        return sorted(self.state_rewards)

    def get_actions_per_state(self) -> dict[int, list[int]]:
        return {state: list(range(len(rewards))) for state, rewards in self.state_rewards.items()}

    def reset(self) -> int:
        self.step_index = 0
        self.actions_taken.clear()
        self.current_state = self.state_script[0]
        return self.current_state

    def get_current_possible_actions(self) -> list[int]:
        assert self.current_state is not None
        return list(range(len(self.state_rewards[self.current_state])))

    def step(self, action: int) -> StepResult[int]:
        assert self.current_state is not None
        reward = self.state_rewards[self.current_state][action]
        self.actions_taken.append(action)
        self.step_index += 1
        self.current_state = self.state_script[self.step_index % len(self.state_script)]
        return StepResult(next_state=self.current_state, reward=reward)
