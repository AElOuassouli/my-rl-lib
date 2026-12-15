"""Unit tests for the step loop shared by the bandit algorithms."""

from typing import Any

import pytest

from my_rl_lib.environments.abstract import (
    Environment,
    EnvironmentType,
    RenderMode,
    RenderPolicyOptions,
    StepResult,
)
from my_rl_lib.environments.info import OptimalActionInfo, StepInfo
from my_rl_lib.learning.bandit._loop import run_bandit_steps
from my_rl_lib.metrics import MetricsCollector, MetricType


class CountdownEnvironment(Environment[int, int]):
    """A single-state environment that becomes terminal after `steps_before_terminal` steps.

    Each step's reward is the step's index; the step reports `OptimalActionInfo` (action 1
    is optimal) when `report_optimal_action` is set.
    """

    type: EnvironmentType = EnvironmentType.SIMULATOR
    steps_before_terminal: int | None = None
    report_optimal_action: bool = True
    steps_taken: int = 0

    def get_states(self) -> list[int]:
        return [0]

    def get_actions_per_state(self) -> dict[int, list[int]]:
        return {0: [0, 1]}

    def get_terminal_states(self) -> list[int]:
        return []

    def reset(self) -> int:
        self.current_state = 0
        self.steps_taken = 0
        return 0

    def get_current_possible_actions(self) -> list[int]:
        return [0, 1]

    def is_current_state_terminal(self) -> bool:
        return (
            self.steps_before_terminal is not None
            and self.steps_taken >= self.steps_before_terminal
        )

    def step(self, action: int) -> StepResult[int]:
        reward = float(self.steps_taken)
        self.steps_taken += 1
        info: StepInfo = (
            OptimalActionInfo(optimal_action=action == 1)
            if self.report_optimal_action
            else StepInfo()
        )
        return StepResult(next_state=0, reward=reward, info=info)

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


def _run(
    environment: CountdownEnvironment,
    num_steps: int,
    actions: list[int],
    metrics_collector: MetricsCollector | None = None,
) -> list[int]:
    """Run the loop, taking `actions` in turn, and return the states the step was given."""
    seen_states: list[int] = []

    def bandit_step(state: int) -> StepResult[int]:
        seen_states.append(state)
        return environment.step(actions[len(seen_states) - 1])

    run_bandit_steps(
        environment,
        num_steps,
        bandit_step,
        algorithm_name="my_bandit",
        progress_description="My bandit",
        metrics_collector=metrics_collector,
        show_progress=False,
    )
    return seen_states


class TestRunBanditSteps:
    def test_calls_the_step_once_per_step_with_the_current_state(self):
        environment = CountdownEnvironment()
        environment.reset()
        assert _run(environment, num_steps=3, actions=[0, 1, 0]) == [0, 0, 0]
        assert environment.steps_taken == 3

    def test_terminal_state_at_the_start_raises_before_any_step(self):
        environment = CountdownEnvironment(steps_before_terminal=0)
        environment.reset()
        with pytest.raises(ValueError, match="my_bandit only supports continuing"):
            _run(environment, num_steps=3, actions=[0, 0, 0])
        assert environment.steps_taken == 0

    def test_terminal_state_reached_during_the_run_raises(self):
        environment = CountdownEnvironment(steps_before_terminal=2)
        environment.reset()
        with pytest.raises(ValueError, match="continuing"):
            _run(environment, num_steps=5, actions=[0] * 5)
        assert environment.steps_taken == 2

    def test_none_state_raises_before_any_step(self):
        environment = CountdownEnvironment()  # not reset: current_state is None
        with pytest.raises(ValueError, match="None"):
            _run(environment, num_steps=3, actions=[0, 0, 0])
        assert environment.steps_taken == 0

    def test_records_step_reward_and_optimal_action(self):
        environment = CountdownEnvironment()
        environment.reset()
        collector = MetricsCollector(track=[MetricType.STEP_REWARD, MetricType.OPTIMAL_ACTION])
        _run(environment, num_steps=3, actions=[1, 0, 1], metrics_collector=collector)
        assert collector.get_series(MetricType.STEP_REWARD).y.tolist() == [0.0, 1.0, 2.0]
        assert collector.get_series(MetricType.OPTIMAL_ACTION).y.tolist() == [1.0, 0.0, 1.0]

    def test_records_no_optimal_action_without_optimal_action_info(self):
        environment = CountdownEnvironment(report_optimal_action=False)
        environment.reset()
        collector = MetricsCollector(track=[MetricType.STEP_REWARD, MetricType.OPTIMAL_ACTION])
        _run(environment, num_steps=2, actions=[1, 1], metrics_collector=collector)
        assert collector.get_series(MetricType.STEP_REWARD).y.tolist() == [0.0, 1.0]
        with pytest.raises(KeyError):
            collector.get_series(MetricType.OPTIMAL_ACTION)
