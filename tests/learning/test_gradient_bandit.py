"""Unit tests for the gradient bandit algorithm (Sutton & Barto, §2.8)."""

import random
from collections.abc import Iterator
from math import exp
from typing import Any

import pytest
from pydantic import PrivateAttr

from my_rl_lib import GradientBanditResult, gradient_bandit
from my_rl_lib.environments.k_armed_bandit import BANDIT_STATE, KArmedBandit
from my_rl_lib.learning.step_size import ConstantStepSize, SampleAverageStepSize
from my_rl_lib.metrics import MetricsCollector, MetricType
from my_rl_lib.policies.softmax import Softmax
from my_rl_lib.values.action_state import ActionStateValues
from tests.helpers import FixedRewardBandit, ScriptedStateBandit

# Hand computations involve a handful of float operations: 1e-12 absolute is far above
# their rounding error and far below any difference an update mistake would make.
HAND_COMPUTATION_TOLERANCE = 1e-12


def _script_actions(monkeypatch: pytest.MonkeyPatch, actions: list[int]) -> None:
    """Make `Softmax.select_action` return `actions` in order (no random draw)."""
    scripted: Iterator[int] = iter(actions)

    def select_action(self: Softmax[Any, Any], state: Any, *, record: bool = True) -> int:
        return next(scripted)

    monkeypatch.setattr(Softmax, "select_action", select_action)


def _preferences(result: GradientBanditResult[int, int]) -> list[float]:
    assert result.preferences.values is not None
    state_preferences = result.preferences.values[0]
    return [state_preferences[action] for action in sorted(state_preferences)]


def _softmax(preferences: list[float]) -> list[float]:
    weights = [exp(preference) for preference in preferences]
    return [weight / sum(weights) for weight in weights]


class TestReturnAndValidation:
    def test_returns_gradient_bandit_result_with_softmax_policy(self):
        result = gradient_bandit(KArmedBandit(seed=0), num_steps=10, show_progress=False)
        assert isinstance(result, GradientBanditResult)
        assert isinstance(result.policy, Softmax)
        assert result.policy.temperature == 1.0
        assert isinstance(result.preferences, ActionStateValues)
        assert set(result.preferences.values[BANDIT_STATE]) == set(range(10))
        assert set(result.baseline) == {BANDIT_STATE}

    def test_policy_field_is_typed_softmax(self) -> None:
        # mypy runs on `src/` only, not on `tests/`: this test checks the runtime value only.
        # The static type (GradientBanditResult.policy typed Softmax, not the abstract Policy)
        # is covered by mypy on `src/`, where GradientBanditResult is declared.
        result: GradientBanditResult[int, int] = gradient_bandit(
            KArmedBandit(seed=0), num_steps=1, show_progress=False
        )
        temperature: float = result.policy.temperature
        assert temperature == 1.0

    @pytest.mark.parametrize("num_steps", [0, -5])
    def test_invalid_num_steps(self, num_steps):
        with pytest.raises(ValueError, match="num_steps"):
            gradient_bandit(KArmedBandit(), num_steps=num_steps)

    @pytest.mark.parametrize("alpha", [0.0, -0.1])
    def test_invalid_alpha(self, alpha):
        with pytest.raises(ValueError, match="alpha"):
            gradient_bandit(KArmedBandit(), num_steps=10, alpha=alpha)

    def test_alpha_above_one_is_accepted(self):
        # Figure 2.6 sweeps α up to 4, which ConstantStepSize would refuse.
        gradient_bandit(KArmedBandit(seed=0), num_steps=5, alpha=4.0, show_progress=False)

    def test_baseline_step_size_without_baseline_rejected(self):
        with pytest.raises(ValueError, match="baseline_step_size"):
            gradient_bandit(
                KArmedBandit(),
                num_steps=10,
                baseline=False,
                baseline_step_size=SampleAverageStepSize(),
            )

    def test_constant_baseline_step_size_of_one_rejected(self):
        # β = 1 makes R̄ = R at every step, so R − R̄ = 0 and H would never move.
        with pytest.raises(ValueError, match="never change"):
            gradient_bandit(
                FixedRewardBandit(rewards=[1.0, 2.0]),
                num_steps=5,
                baseline_step_size=ConstantStepSize(alpha=1.0),
                show_progress=False,
            )

    def test_constant_baseline_step_size_below_one_learns(self, monkeypatch):
        # Effective step α(1 − β) = 0.1 · 0.1 > 0: the preferences move from step 1.
        _script_actions(monkeypatch, [1, 0])
        result = gradient_bandit(
            FixedRewardBandit(rewards=[1.0, 2.0]),
            num_steps=2,
            baseline_step_size=ConstantStepSize(alpha=0.9),
            show_progress=False,
        )
        assert max(abs(preference) for preference in _preferences(result)) > 1e-3

    def test_terminal_environment_rejected(self):
        with pytest.raises(ValueError, match="continuing"):
            gradient_bandit(
                FixedRewardBandit(rewards=[1.0, 2.0], terminal=True),
                num_steps=5,
                show_progress=False,
            )

    def test_show_progress_false_prints_nothing(self, capsys):
        gradient_bandit(KArmedBandit(seed=0), num_steps=20, show_progress=False)
        assert capsys.readouterr().err == ""


class TestUpdate:
    def test_sample_average_baseline_first_step_leaves_preferences_at_zero(self, monkeypatch):
        # R̄ includes the current reward: after one sample R̄ = R, so R − R̄ = 0.
        _script_actions(monkeypatch, [2])
        result = gradient_bandit(
            FixedRewardBandit(rewards=[1.0, 2.0, 3.0]), num_steps=1, show_progress=False
        )
        assert _preferences(result) == [0.0, 0.0, 0.0]
        assert result.baseline[0] == pytest.approx(3.0, abs=HAND_COMPUTATION_TOLERANCE)

    def test_one_step_without_baseline(self, monkeypatch):
        # Uniform π = 1/3: H(A) += α·R·(1 − 1/3), H(a ≠ A) += α·R·(0 − 1/3).
        alpha, reward = 0.1, 3.0
        _script_actions(monkeypatch, [1])
        result = gradient_bandit(
            FixedRewardBandit(rewards=[5.0, reward, 7.0]),
            num_steps=1,
            alpha=alpha,
            baseline=False,
            show_progress=False,
        )
        expected = [-alpha * reward / 3, alpha * reward * 2 / 3, -alpha * reward / 3]
        assert _preferences(result) == pytest.approx(expected, abs=HAND_COMPUTATION_TOLERANCE)
        assert result.baseline == {0: 0.0}

    def test_two_steps_with_baseline_use_probabilities_before_the_update(self, monkeypatch):
        # β = 0.5 makes the first step move H, so π is no longer uniform at the second
        # step; the second update must use that π_2, not the soft-max of the new H.
        alpha, beta = 0.1, 0.5
        rewards = [1.0, 2.0, 3.0]
        _script_actions(monkeypatch, [0, 2])
        result = gradient_bandit(
            FixedRewardBandit(rewards=rewards),
            num_steps=2,
            alpha=alpha,
            baseline_step_size=ConstantStepSize(alpha=beta),
            show_progress=False,
        )
        # Step 1: A = 0, R = 1, R̄ = 0 + 0.5·(1 − 0) = 0.5, R − R̄ = 0.5, π_1 uniform.
        preferences = [alpha * 0.5 * (2 / 3), -alpha * 0.5 / 3, -alpha * 0.5 / 3]
        # Step 2: A = 2, R = 3, R̄ = 0.5 + 0.5·(3 − 0.5) = 1.75, R − R̄ = 1.25.
        probabilities = _softmax(preferences)
        indicator = [0.0, 0.0, 1.0]
        expected = [
            preferences[action] + alpha * 1.25 * (indicator[action] - probabilities[action])
            for action in range(3)
        ]
        assert _preferences(result) == pytest.approx(expected, abs=HAND_COMPUTATION_TOLERANCE)
        assert result.baseline[0] == pytest.approx(1.75, abs=HAND_COMPUTATION_TOLERANCE)

        # Reading π after the update would move H by a different amount.
        wrong_probabilities = _softmax(
            [
                preferences[action] + alpha * 1.25 * (indicator[action] - 1 / 3)
                for action in range(3)
            ]
        )
        wrong = [
            preferences[action] + alpha * 1.25 * (indicator[action] - wrong_probabilities[action])
            for action in range(3)
        ]
        assert max(abs(w - e) for w, e in zip(wrong, expected, strict=True)) > 1e-4

    def test_constant_baseline_step_size_gives_hand_computed_baseline(self, monkeypatch):
        # R̄: 0 → 0.5·2 = 1 → 1 + 0.5·(4 − 1) = 2.5 → 2.5 + 0.5·(2 − 2.5) = 2.25
        _script_actions(monkeypatch, [0, 1, 0])
        result = gradient_bandit(
            FixedRewardBandit(rewards=[2.0, 4.0]),
            num_steps=3,
            baseline_step_size=ConstantStepSize(alpha=0.5),
            show_progress=False,
        )
        assert result.baseline[0] == pytest.approx(2.25, abs=HAND_COMPUTATION_TOLERANCE)

    def test_sample_average_baseline_is_mean_of_rewards(self):
        random.seed(0)
        bandit = FixedRewardBandit(rewards=[1.0, 2.0, 3.0, 4.0])
        result = gradient_bandit(bandit, num_steps=200, show_progress=False)
        received = [bandit.rewards[action] for action in bandit.actions_taken]
        # Incremental averaging of 200 terms: rounding stays far below 1e-9.
        assert result.baseline[0] == pytest.approx(sum(received) / len(received), abs=1e-9)

    def test_preferences_sum_to_zero_after_every_step(self, monkeypatch):
        # Σ_a (𝟙[a = A] − π(a)) = 0, so each update keeps Σ_a H(a) at its initial 0.
        sums: list[float] = []
        original = Softmax.update_probabilities_for_state

        def recording_update(self: Softmax[Any, Any], state: Any, values: Any) -> None:
            sums.append(sum(values.values[state].values()))
            original(self, state, values)

        monkeypatch.setattr(Softmax, "update_probabilities_for_state", recording_update)
        random.seed(0)
        gradient_bandit(
            KArmedBandit(seed=0, q_star_initial_mean=4.0),
            num_steps=300,
            alpha=0.4,
            show_progress=False,
        )
        # One call per state at initialisation, then one per step.
        assert len(sums) == 1 + 300
        # Preferences stay of order 1–10; 1e-9 covers the accumulated rounding of 300
        # updates of 10 terms each.
        assert sums == pytest.approx([0.0] * len(sums), abs=1e-9)

    def test_policy_is_softmax_of_final_preferences(self):
        random.seed(0)
        result = gradient_bandit(
            KArmedBandit(seed=0, q_star_initial_mean=4.0), num_steps=200, show_progress=False
        )
        probabilities = result.policy.get_actions_probabilities_given_state(BANDIT_STATE)
        expected = _softmax(_preferences(result))
        assert [probabilities[action] for action in range(10)] == pytest.approx(
            expected, abs=HAND_COMPUTATION_TOLERANCE
        )

    def test_reused_baseline_step_size_is_reset_between_runs(self):
        def run(step_size: SampleAverageStepSize[int]) -> GradientBanditResult[int, int]:
            random.seed(0)
            return gradient_bandit(
                KArmedBandit(seed=0),
                num_steps=100,
                baseline_step_size=step_size,
                show_progress=False,
            )

        shared: SampleAverageStepSize[int] = SampleAverageStepSize()
        run(shared)
        second = run(shared)
        fresh = run(SampleAverageStepSize())
        assert second.baseline == fresh.baseline
        assert _preferences(second) == _preferences(fresh)

    def test_sample_average_baseline_is_invariant_to_a_reward_shift(self, monkeypatch):
        # Figure 2.5: adding c to every reward shifts R̄ by exactly c (β_1 = 1), so
        # R − R̄ and the preferences are unchanged. Without the baseline they differ.
        rewards, shift = [1.0, 2.0, 3.0], 10.0
        actions = [0, 2, 1, 2, 2, 0, 1, 2]

        def run(offset: float, baseline: bool) -> GradientBanditResult[int, int]:
            _script_actions(monkeypatch, actions)
            return gradient_bandit(
                FixedRewardBandit(rewards=[reward + offset for reward in rewards]),
                num_steps=len(actions),
                alpha=0.4,
                baseline=baseline,
                show_progress=False,
            )

        original, shifted = run(0.0, True), run(shift, True)
        # Rewards of order 10 over 8 steps: rounding stays far below 1e-9.
        assert _preferences(shifted) == pytest.approx(_preferences(original), abs=1e-9)
        assert shifted.baseline[0] == pytest.approx(original.baseline[0] + shift, abs=1e-9)
        assert max(abs(preference) for preference in _preferences(original)) > 1e-3

        unshifted_no_baseline, shifted_no_baseline = run(0.0, False), run(shift, False)
        differences = [
            abs(first - second)
            for first, second in zip(
                _preferences(unshifted_no_baseline), _preferences(shifted_no_baseline), strict=True
            )
        ]
        assert max(differences) > 1e-1

    def test_contextual_states_keep_separate_baselines_and_preferences(self, monkeypatch):
        # Associative search (§2.9): the states follow a script, whatever the actions.
        state_script = [0, 0, 1, 1, 0, 1, 1, 0]
        actions = [0, 1, 1, 0, 1, 0, 1, 0]
        state_rewards = {0: [1.0, 3.0], 1: [10.0, 20.0]}
        snapshots: list[dict[int, dict[int, float]]] = []
        original = Softmax.update_probabilities_for_state

        def recording_update(self: Softmax[Any, Any], state: Any, values: Any) -> None:
            snapshots.append({s: dict(row) for s, row in values.values.items()})
            original(self, state, values)

        initial_values: dict[int, dict[int, float]] = {}
        original_init = Softmax.init_from_environment_and_values

        def init_then_clear(self: Softmax[Any, Any], environment: Any, values: Any) -> None:
            # Whatever calls the base class makes while initialising, keep only the
            # per-step calls: the snapshots start empty after initialisation.
            original_init(self, environment, values)
            initial_values.update({s: dict(row) for s, row in values.values.items()})
            snapshots.clear()

        monkeypatch.setattr(Softmax, "update_probabilities_for_state", recording_update)
        monkeypatch.setattr(Softmax, "init_from_environment_and_values", init_then_clear)
        _script_actions(monkeypatch, actions)
        result = gradient_bandit(
            ScriptedStateBandit(state_rewards=state_rewards, state_script=state_script),
            num_steps=len(state_script),
            show_progress=False,
        )

        for state in (0, 1):
            received = [
                state_rewards[state][action]
                for action, step_state in zip(actions, state_script, strict=True)
                if step_state == state
            ]
            # A handful of incremental-average steps: rounding far below 1e-12.
            assert result.baseline[state] == pytest.approx(
                sum(received) / len(received), abs=HAND_COMPUTATION_TOLERANCE
            )

        # The initialisation's calls were discarded, so exactly one call per step remains.
        step_snapshots = snapshots
        assert len(step_snapshots) == len(state_script)
        previous = initial_values
        for step_state, snapshot in zip(state_script, step_snapshots, strict=True):
            other_state = 1 - step_state
            # Untouched values are copied, not recomputed: they must be identical.
            assert snapshot[other_state] == previous[other_state]
            previous = snapshot
        # Both states learned something, so the check above is not vacuous.
        for state in (0, 1):
            assert max(abs(preference) for preference in snapshots[-1][state].values()) > 1e-3

    def test_seeded_run_is_reproducible(self):
        def run() -> GradientBanditResult[int, int]:
            random.seed(7)
            return gradient_bandit(KArmedBandit(seed=7), num_steps=300, show_progress=False)

        first, second = run(), run()
        # Same seeds, same draws, same operations: bit-for-bit equal.
        assert _preferences(first) == _preferences(second)
        assert first.baseline == second.baseline


class TestMetrics:
    def test_records_reward_and_optimal_action_every_step(self):
        random.seed(0)
        collector = MetricsCollector(track=[MetricType.STEP_REWARD, MetricType.OPTIMAL_ACTION])
        gradient_bandit(
            KArmedBandit(seed=0),
            num_steps=30,
            metrics_collector=collector,
            show_progress=False,
        )
        rewards = collector.get_series(MetricType.STEP_REWARD)
        assert rewards.x.tolist() == list(range(1, 31))
        optimal = collector.get_series(MetricType.OPTIMAL_ACTION)
        assert len(optimal.y) == 30
        assert set(optimal.y.tolist()) <= {0.0, 1.0}

    def test_no_optimal_action_series_when_environment_does_not_report_it(self):
        random.seed(0)
        collector = MetricsCollector(track=[MetricType.STEP_REWARD, MetricType.OPTIMAL_ACTION])
        bandit = FixedRewardBandit(rewards=[1.0, 2.0])
        gradient_bandit(bandit, num_steps=5, metrics_collector=collector, show_progress=False)
        expected = [bandit.rewards[action] for action in bandit.actions_taken]
        assert collector.get_series(MetricType.STEP_REWARD).y.tolist() == expected
        with pytest.raises(KeyError):
            collector.get_series(MetricType.OPTIMAL_ACTION)

    def test_baseline_beats_no_baseline_on_shifted_testbed(self):
        # Figure 2.5 (q*(a) ~ N(4, 1), α = 0.1): about 0.8 optimal actions with the
        # baseline vs about 0.5 without it, by step 1000.
        optimal_rates = {}
        for baseline in (True, False):
            collector = MetricsCollector(track=[MetricType.OPTIMAL_ACTION])
            for seed in range(50):
                random.seed(seed)
                collector.start_run()
                gradient_bandit(
                    KArmedBandit(seed=seed, q_star_initial_mean=4.0),
                    num_steps=1000,
                    alpha=0.1,
                    baseline=baseline,
                    metrics_collector=collector,
                    show_progress=False,
                )
            optimal_rates[baseline] = collector.get_series(
                MetricType.OPTIMAL_ACTION
            ).mean_over_last(100)
        # Seeds 0-49 give about 0.88 and 0.42; the thresholds leave room for platform
        # differences in the testbed draws while still requiring the book's gap.
        assert optimal_rates[True] > 0.75
        assert optimal_rates[True] - optimal_rates[False] > 0.3


class _RewardRecordingBandit(KArmedBandit):
    """A KArmedBandit that records every reward it pays."""

    _rewards: list[float] = PrivateAttr(default_factory=list)

    def step(self, action: int) -> Any:
        step_result = super().step(action)
        self._rewards.append(step_result.reward)
        return step_result

    @property
    def rewards(self) -> list[float]:
        return self._rewards


class TestNonstationary:
    def test_constant_baseline_step_tracks_recent_rewards_better_than_sample_average(self):
        # "(2.5) if nonstationary": on a random-walk testbed a constant β < 1 weights the
        # recent rewards, so the final R̄ is close to the mean of the last rewards, while
        # the sample average R̄ still weighs the early rewards of a since-moved q*.
        recent_steps = 20

        def final_baseline_error(baseline_step_size: ConstantStepSize[int] | None) -> float:
            random.seed(0)
            bandit = _RewardRecordingBandit(
                seed=0,
                q_star_initial_standard_deviation=0.0,
                reward_standard_deviation=0.1,
                random_walk_standard_deviation=0.1,
            )
            result = gradient_bandit(
                bandit,
                num_steps=2000,
                baseline_step_size=baseline_step_size,
                show_progress=False,
            )
            recent_mean = sum(bandit.rewards[-recent_steps:]) / recent_steps
            return abs(result.baseline[BANDIT_STATE] - recent_mean)

        constant_error = final_baseline_error(ConstantStepSize(alpha=0.1))
        sample_average_error = final_baseline_error(None)
        # Each q*(a) drifts by about 0.1·√2000 ≈ 4.5 over the run, so the all-history mean
        # lags the recent rewards by units (seed 0 gives ≈ 3.7; seeds 0-9 give 0.5 to 5.6).
        # With β = 0.1, R̄ averages about the last 10 rewards (noise 0.1, drift 0.1 per
        # step), so it stays within a few tenths of the last 20 (seed 0 gives ≈ 0.07;
        # seeds 0-9 stay below 0.08).
        assert constant_error < 0.25
        assert sample_average_error > 1.0
