"""Unit tests for the simple bandit algorithm (Sutton & Barto, p. 32)."""

import random
from collections import Counter, defaultdict
from typing import Any

import numpy as np
import pytest
from pydantic import PrivateAttr

from my_rl_lib.environments.abstract import (
    Environment,
    EnvironmentType,
    RenderMode,
    RenderPolicyOptions,
    StepResult,
)
from my_rl_lib.environments.k_armed_bandit import BANDIT_STATE, KArmedBandit
from my_rl_lib.learning.bandit import simple_bandit
from my_rl_lib.learning.result import LearningResult
from my_rl_lib.learning.step_size import ConstantStepSize, SampleAverageStepSize
from my_rl_lib.metrics import MetricsCollector, MetricType
from my_rl_lib.policies.epsilon_greedy import EpsilonGreedy
from my_rl_lib.policies.upper_confidence_bound import UpperConfidenceBound
from my_rl_lib.values.initializer import Initializer, InitializerType
from tests.helpers import ScriptedStateBandit


class RecordingBandit(KArmedBandit):
    """A KArmedBandit that records every (action, reward) pair it produces."""

    _history: list[tuple[int, float]] = PrivateAttr(default_factory=list)

    def step(self, action: int) -> Any:
        step_result = super().step(action)
        self._history.append((action, step_result.reward))
        return step_result

    @property
    def history(self) -> list[tuple[int, float]]:
        return self._history


class PlainInfoEnvironment(Environment[int, int]):
    """A never-terminating single-state environment reporting no step information."""

    type: EnvironmentType = EnvironmentType.SIMULATOR
    terminal: bool = False

    def get_states(self) -> list[int]:
        return [0]

    def get_actions_per_state(self) -> dict[int, list[int]]:
        return {0: [0, 1]}

    def get_terminal_states(self) -> list[int]:
        return []

    def reset(self) -> int:
        self.current_state = 0
        return 0

    def get_current_possible_actions(self) -> list[int]:
        return [0, 1]

    def is_current_state_terminal(self) -> bool:
        return self.terminal

    def step(self, action: int) -> StepResult[int]:
        return StepResult(next_state=0, reward=1.0)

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


def _tracked_collector() -> MetricsCollector:
    return MetricsCollector(track=[MetricType.STEP_REWARD, MetricType.OPTIMAL_ACTION])


class TestReturnAndValidation:
    def test_returns_learning_result_with_epsilon_greedy_policy(self):
        result = simple_bandit(
            KArmedBandit(seed=0),
            num_steps=10,
            epsilon=0.1,
            step_size=SampleAverageStepSize(),
            show_progress=False,
        )
        assert isinstance(result, LearningResult)
        assert isinstance(result.policy, EpsilonGreedy)
        assert set(result.values.values[BANDIT_STATE]) == set(range(10))

    @pytest.mark.parametrize("num_steps", [0, -5])
    def test_invalid_num_steps(self, num_steps):
        with pytest.raises(ValueError, match="num_steps"):
            simple_bandit(
                KArmedBandit(), num_steps=num_steps, epsilon=0.1, step_size=SampleAverageStepSize()
            )

    @pytest.mark.parametrize("epsilon", [-0.1, 1.1])
    def test_invalid_epsilon(self, epsilon):
        with pytest.raises(ValueError, match="epsilon"):
            simple_bandit(
                KArmedBandit(), num_steps=10, epsilon=epsilon, step_size=SampleAverageStepSize()
            )

    def test_terminal_environment_rejected(self):
        with pytest.raises(ValueError, match="continuing"):
            simple_bandit(
                PlainInfoEnvironment(terminal=True),
                num_steps=5,
                epsilon=0.1,
                step_size=SampleAverageStepSize(),
                show_progress=False,
            )

    def test_runs_without_collector(self):
        simple_bandit(
            KArmedBandit(seed=0),
            num_steps=20,
            epsilon=0.1,
            step_size=ConstantStepSize(alpha=0.1),
            show_progress=False,
        )

    def test_show_progress_false_prints_nothing(self, capsys):
        simple_bandit(
            KArmedBandit(seed=0),
            num_steps=20,
            epsilon=0.1,
            step_size=SampleAverageStepSize(),
            show_progress=False,
        )
        assert capsys.readouterr().err == ""


class TestLearning:
    def test_greedy_with_exact_rewards_learns_true_values_of_pulled_arms(self):
        random.seed(0)
        bandit = RecordingBandit(seed=1, reward_standard_deviation=0.0)
        result = simple_bandit(
            bandit,
            num_steps=50,
            epsilon=0.0,
            step_size=SampleAverageStepSize(),
            show_progress=False,
        )
        pulled = {action for action, _ in bandit.history}
        for action in pulled:
            assert result.values.get_value((BANDIT_STATE, action)) == pytest.approx(
                bandit.q_star[action]
            )

    def test_epsilon_one_explores_uniformly(self):
        random.seed(0)
        bandit = RecordingBandit(seed=0, k=5)
        simple_bandit(
            bandit,
            num_steps=5000,
            epsilon=1.0,
            step_size=SampleAverageStepSize(),
            show_progress=False,
        )
        counts = Counter(action for action, _ in bandit.history)
        for action in range(5):
            assert counts[action] == pytest.approx(1000, rel=0.1)

    def test_sample_average_gives_mean_of_received_rewards(self):
        random.seed(0)
        bandit = RecordingBandit(seed=0, k=4)
        result = simple_bandit(
            bandit,
            num_steps=500,
            epsilon=0.3,
            step_size=SampleAverageStepSize(),
            show_progress=False,
        )
        rewards_per_arm: dict[int, list[float]] = defaultdict(list)
        for action, reward in bandit.history:
            rewards_per_arm[action].append(reward)
        for action, rewards in rewards_per_arm.items():
            assert result.values.get_value((BANDIT_STATE, action)) == pytest.approx(
                np.mean(rewards)
            )

    def test_contextual_states_keep_separate_estimates_and_counts(self):
        # Associative search (§2.9): the states follow a script, whatever the actions.
        # ε = 1 draws uniformly, so with this seed every (state, action) pair is visited.
        state_script = [0, 0, 1, 0, 1, 1, 1, 0, 0, 1, 0, 1, 1, 0, 0, 1]
        state_rewards = {0: [1.0, 3.0], 1: [10.0, 20.0]}
        random.seed(0)
        bandit = ScriptedStateBandit(state_rewards=state_rewards, state_script=state_script)
        step_size: SampleAverageStepSize[tuple[int, int]] = SampleAverageStepSize()
        result = simple_bandit(
            bandit,
            num_steps=len(state_script),
            epsilon=1.0,
            step_size=step_size,
            show_progress=False,
        )

        received: dict[tuple[int, int], list[float]] = defaultdict(list)
        for step_state, action in zip(state_script, bandit.actions_taken, strict=True):
            received[(step_state, action)].append(state_rewards[step_state][action])
        assert set(received) == {(state, action) for state in (0, 1) for action in (0, 1)}
        for key, rewards in received.items():
            # A handful of incremental-average steps on exact rewards: rounding far below 1e-12.
            assert result.values.get_value(key) == pytest.approx(
                sum(rewards) / len(rewards), abs=1e-12
            )
            # Each (state, action) has its own count n: the next step size is 1/(n + 1).
            assert step_size.next(key) == pytest.approx(1 / (len(rewards) + 1), abs=1e-15)

    def test_default_initializer_starts_at_zero(self):
        result = simple_bandit(
            PlainInfoEnvironment(),
            num_steps=1,
            epsilon=0.0,
            step_size=ConstantStepSize(alpha=0.5),
            show_progress=False,
        )
        # one arm was updated towards reward 1.0 from Q1 = 0 with alpha 0.5; the other is 0
        assert sorted(result.values.values[0].values()) == pytest.approx([0.0, 0.5])

    def test_optimistic_initial_values_try_every_arm_first(self):
        # §2.6: with Q1 = 5 and greedy selection, every arm disappoints once, so the first
        # k actions are k distinct arms.
        random.seed(0)
        bandit = RecordingBandit(seed=0, k=10)
        optimistic = Initializer(
            initializer_type=InitializerType.CONSTANT,
            terminal_states_value=None,
            constant_value_non_terminal=5.0,
        )
        simple_bandit(
            bandit,
            num_steps=10,
            epsilon=0.0,
            step_size=ConstantStepSize(alpha=0.1),
            initializer=optimistic,
            show_progress=False,
        )
        assert sorted(action for action, _ in bandit.history) == list(range(10))

    def test_reused_step_size_is_reset_between_runs(self):
        def run(step_size: SampleAverageStepSize) -> dict[int, float]:
            random.seed(0)
            result = simple_bandit(
                KArmedBandit(seed=0),
                num_steps=200,
                epsilon=0.1,
                step_size=step_size,
                show_progress=False,
            )
            return dict(result.values.values[BANDIT_STATE])

        shared = SampleAverageStepSize()
        run(shared)
        assert run(shared) == run(SampleAverageStepSize())


class TestMetrics:
    def test_records_reward_and_optimal_action_every_step(self):
        random.seed(0)
        bandit = RecordingBandit(seed=0)
        collector = _tracked_collector()
        simple_bandit(
            bandit,
            num_steps=30,
            epsilon=0.1,
            step_size=SampleAverageStepSize(),
            metrics_collector=collector,
            show_progress=False,
        )
        rewards = collector.get_series(MetricType.STEP_REWARD)
        assert rewards.y.tolist() == pytest.approx([reward for _, reward in bandit.history])
        assert rewards.x.tolist() == list(range(1, 31))
        optimal = collector.get_series(MetricType.OPTIMAL_ACTION).y
        assert set(optimal.tolist()) <= {0.0, 1.0}

    def test_no_optimal_action_series_when_environment_does_not_report_it(self):
        collector = _tracked_collector()
        simple_bandit(
            PlainInfoEnvironment(),
            num_steps=5,
            epsilon=0.1,
            step_size=SampleAverageStepSize(),
            metrics_collector=collector,
            show_progress=False,
        )
        assert collector.get_series(MetricType.STEP_REWARD).y.tolist() == [1.0] * 5
        with pytest.raises(KeyError):
            collector.get_series(MetricType.OPTIMAL_ACTION)

    def test_stationary_testbed_reaches_book_performance(self):
        # Figure 2.2: epsilon = 0.1 reaches an average reward of about 1.3-1.4 by step 1000.
        collector = _tracked_collector()
        for seed in range(100):
            random.seed(seed)
            collector.start_run()
            simple_bandit(
                KArmedBandit(seed=seed),
                num_steps=1000,
                epsilon=0.1,
                step_size=SampleAverageStepSize(),
                metrics_collector=collector,
                show_progress=False,
            )
        rewards = collector.get_series(MetricType.STEP_REWARD)
        assert rewards.number_of_runs == 100
        assert rewards.mean_over_last(100) > 1.0
        optimal = collector.get_series(MetricType.OPTIMAL_ACTION)
        assert optimal.mean_over_last(100) > 0.6


class TestPolicyArgument:
    def test_ucb_tries_every_arm_first(self):
        # §2.7: untried arms are maximising, so the first k actions are a permutation.
        random.seed(0)
        bandit = RecordingBandit(seed=0, k=10)
        simple_bandit(bandit, num_steps=10, policy=UpperConfidenceBound(), show_progress=False)
        assert sorted(action for action, _ in bandit.history) == list(range(10))

    def test_returns_the_given_policy_with_counts_of_the_pulls(self):
        random.seed(0)
        bandit = RecordingBandit(seed=0, k=10)
        policy: UpperConfidenceBound[int, int] = UpperConfidenceBound(c=2)
        result = simple_bandit(bandit, num_steps=300, policy=policy, show_progress=False)
        assert result.policy is policy
        counts = policy.action_counts(BANDIT_STATE)
        assert sum(counts.values()) == 300
        pulls = Counter(action for action, _ in bandit.history)
        assert counts == {action: pulls[action] for action in range(10)}

    def test_done_when_call(self):
        policy: UpperConfidenceBound[int, int] = UpperConfidenceBound(c=2)
        result = simple_bandit(
            KArmedBandit(seed=0), num_steps=1000, policy=policy, show_progress=False
        )
        assert result.policy is policy
        assert sum(policy.action_counts(BANDIT_STATE).values()) == 1000

    def test_reused_policy_restarts_from_zero(self):
        policy: UpperConfidenceBound[int, int] = UpperConfidenceBound()
        simple_bandit(KArmedBandit(seed=0), num_steps=50, policy=policy, show_progress=False)
        random.seed(1)
        bandit = RecordingBandit(seed=1, k=10)
        simple_bandit(bandit, num_steps=30, policy=policy, show_progress=False)
        assert sum(policy.action_counts(BANDIT_STATE).values()) == 30
        assert sorted(action for action, _ in bandit.history[:10]) == list(range(10))

    def test_both_epsilon_and_policy_rejected(self):
        with pytest.raises(ValueError, match="not both"):
            simple_bandit(KArmedBandit(), num_steps=10, epsilon=0.1, policy=UpperConfidenceBound())

    def test_neither_epsilon_nor_policy_rejected(self):
        with pytest.raises(ValueError, match="neither"):
            simple_bandit(KArmedBandit(), num_steps=10)

    def test_omitted_step_size_gives_sample_averages(self):
        random.seed(0)
        bandit = RecordingBandit(seed=0, k=4)
        result = simple_bandit(
            bandit, num_steps=200, policy=UpperConfidenceBound(), show_progress=False
        )
        rewards_per_arm: dict[int, list[float]] = defaultdict(list)
        for action, reward in bandit.history:
            rewards_per_arm[action].append(reward)
        assert set(rewards_per_arm) == set(range(4))
        for action, rewards in rewards_per_arm.items():
            assert result.values.get_value((BANDIT_STATE, action)) == pytest.approx(
                np.mean(rewards)
            )

    def test_epsilon_greedy_policy_matches_epsilon_argument(self):
        def run(**selection: Any) -> list[tuple[int, float]]:
            random.seed(3)
            bandit = RecordingBandit(seed=3)
            simple_bandit(
                bandit,
                num_steps=200,
                step_size=SampleAverageStepSize(),
                show_progress=False,
                **selection,
            )
            return bandit.history

        assert run(policy=EpsilonGreedy(epsilon=0.1)) == run(epsilon=0.1)
