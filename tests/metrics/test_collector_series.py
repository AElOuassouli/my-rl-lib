"""MetricsCollector learning curves: get_series and averaging across runs with start_run."""

import numpy as np
import pytest

from my_rl_lib.metrics import ContextKey, MetricsCollector, MetricType
from my_rl_lib.metrics.series import MetricSeries


def _step_collector() -> MetricsCollector:
    return MetricsCollector(track=[MetricType.STEP_REWARD, MetricType.OPTIMAL_ACTION])


def _record_steps(collector: MetricsCollector, rewards: list[float], optimal: list[float]) -> None:
    for step, (reward, flag) in enumerate(zip(rewards, optimal)):
        collector.on_step(episode=0, step=step, step_reward=reward, optimal_action=flag)


class TestSingleRun:
    def test_step_metric_series(self):
        collector = _step_collector()
        _record_steps(collector, [1.0, 2.0, 3.0], [0.0, 1.0, 1.0])
        series = collector.get_series(MetricType.STEP_REWARD)
        assert isinstance(series, MetricSeries)
        assert series.x.tolist() == [1, 2, 3]
        assert series.x_label == "step"
        assert series.y.tolist() == [1.0, 2.0, 3.0]
        assert series.standard_deviation is None
        assert series.number_of_runs == 1

    def test_episode_metric_series(self):
        collector = MetricsCollector(track=[MetricType.EPISODE_REWARD])
        for episode, reward in [(0, 5.0), (1, 7.0)]:
            collector.on_episode_end(episode=episode, episode_reward=reward)
        series = collector.get_series(MetricType.EPISODE_REWARD)
        assert series.x.tolist() == [0, 1]
        assert series.x_label == "episode"
        assert series.y.tolist() == [5.0, 7.0]

    def test_context_key_and_string_are_equivalent_keys(self):
        collector = _step_collector()
        _record_steps(collector, [1.0, 2.0], [1.0, 0.0])
        by_metric = collector.get_series(MetricType.OPTIMAL_ACTION).y
        assert collector.get_series(ContextKey.OPTIMAL_ACTION).y.tolist() == by_metric.tolist()
        assert collector.get_series("optimal_action").y.tolist() == by_metric.tolist()

    def test_untracked_metric_raises_key_error(self):
        with pytest.raises(KeyError, match="not tracked"):
            _step_collector().get_series(MetricType.EPISODE_STEPS)

    def test_tracked_but_unrecorded_raises_key_error(self):
        with pytest.raises(KeyError, match="no recorded values"):
            _step_collector().get_series(MetricType.STEP_REWARD)

    def test_without_memory_raises(self):
        collector = MetricsCollector(track=[MetricType.STEP_REWARD], keep_in_memory=False)
        with pytest.raises(RuntimeError):
            collector.get_series(MetricType.STEP_REWARD)
        with pytest.raises(RuntimeError):
            collector.start_run()

    def test_new_scalar_metric_stored_by_on_episode_end_without_list_edit(self):
        # STEP_REWARD was not in the collector's former hard-coded list of stored keys
        collector = MetricsCollector(track=[MetricType.STEP_REWARD])
        collector.on_episode_end(episode=0, step_reward=2.5)
        assert collector.get_metric(MetricType.STEP_REWARD) == [2.5]


class TestAveragingAcrossRuns:
    def test_mean_and_standard_deviation(self):
        collector = _step_collector()
        collector.start_run()
        _record_steps(collector, [1.0, 2.0], [1.0, 0.0])
        collector.start_run()
        _record_steps(collector, [3.0, 6.0], [1.0, 1.0])

        optimal = collector.get_series(MetricType.OPTIMAL_ACTION)
        assert optimal.y.tolist() == pytest.approx([1.0, 0.5])
        assert optimal.number_of_runs == 2

        reward = collector.get_series(MetricType.STEP_REWARD)
        assert reward.y.tolist() == pytest.approx([2.0, 4.0])
        assert reward.standard_deviation.tolist() == pytest.approx([1.0, 2.0])
        assert reward.x.tolist() == [1, 2]

    def test_matches_numpy_over_many_runs(self):
        all_rewards = np.random.default_rng(0).normal(size=(20, 5))
        collector = _step_collector()
        for rewards in all_rewards:
            collector.start_run()
            _record_steps(collector, rewards.tolist(), [1.0] * 5)
        series = collector.get_series(MetricType.STEP_REWARD)
        assert series.y == pytest.approx(all_rewards.mean(axis=0))
        assert series.standard_deviation == pytest.approx(all_rewards.std(axis=0))
        assert collector.number_of_runs == 20

    def test_get_series_is_idempotent(self):
        collector = _step_collector()
        for rewards in ([1.0], [3.0]):
            collector.start_run()
            _record_steps(collector, rewards, [1.0])
        first = collector.get_series(MetricType.STEP_REWARD)
        second = collector.get_series(MetricType.STEP_REWARD)
        assert first.y.tolist() == second.y.tolist() == [2.0]
        assert second.number_of_runs == 2

    def test_get_series_after_start_run_with_empty_current_run(self):
        collector = _step_collector()
        collector.start_run()
        _record_steps(collector, [4.0], [1.0])
        collector.start_run()  # the next run has not recorded anything yet
        assert collector.get_series(MetricType.STEP_REWARD).y.tolist() == [4.0]
        assert collector.number_of_runs == 1

    def test_start_run_twice_is_a_no_op(self):
        collector = _step_collector()
        collector.start_run()
        collector.start_run()
        _record_steps(collector, [1.0], [1.0])
        collector.start_run()
        collector.start_run()
        assert collector.number_of_runs == 1

    def test_current_run_values_only_in_get_metric(self):
        collector = _step_collector()
        collector.start_run()
        _record_steps(collector, [1.0, 2.0], [1.0, 1.0])
        collector.start_run()
        _record_steps(collector, [5.0, 6.0], [1.0, 1.0])
        assert collector.get_metric(MetricType.STEP_REWARD) == [5.0, 6.0]

    def test_length_mismatch_raises(self):
        collector = _step_collector()
        collector.start_run()
        _record_steps(collector, [1.0, 2.0], [1.0, 1.0])
        collector.start_run()
        _record_steps(collector, [1.0], [1.0])
        with pytest.raises(ValueError, match="same length"):
            collector.get_series(MetricType.STEP_REWARD)
        with pytest.raises(ValueError, match="same length"):
            collector.start_run()

    def test_metric_missing_from_a_run_raises(self):
        collector = _step_collector()
        collector.start_run()
        _record_steps(collector, [1.0], [1.0])
        collector.start_run()
        collector.on_step(episode=0, step=0, step_reward=2.0)  # no optimal_action this run
        with pytest.raises(ValueError, match="some runs"):
            collector.start_run()

    def test_metric_never_recorded_in_any_run_raises_key_error(self):
        collector = _step_collector()
        for _ in range(2):
            collector.start_run()
            collector.on_step(episode=0, step=0, step_reward=1.0)
        with pytest.raises(KeyError, match="no recorded values"):
            collector.get_series(MetricType.OPTIMAL_ACTION)

    def test_reset_clears_the_averages(self):
        collector = _step_collector()
        collector.start_run()
        _record_steps(collector, [1.0], [1.0])
        collector.start_run()
        collector.reset()
        assert collector.number_of_runs == 0
        with pytest.raises(KeyError):
            collector.get_series(MetricType.STEP_REWARD)

    def test_episode_metrics_average_too(self):
        collector = MetricsCollector(track=[MetricType.EPISODE_STEPS])
        for steps in ([10, 20], [30, 40]):
            collector.start_run()
            for episode, value in enumerate(steps):
                collector.on_episode_end(episode=episode, episode_steps=value)
        series = collector.get_series(MetricType.EPISODE_STEPS)
        assert series.y.tolist() == [20.0, 30.0]
        assert series.x_label == "episode"


class TestMeanOverLast:
    def test_mean_of_last_points(self):
        series = MetricSeries(
            key="k",
            x=np.arange(1, 5),
            x_label="step",
            y=np.array([0.0, 1.0, 2.0, 4.0]),
            standard_deviation=None,
            number_of_runs=1,
        )
        assert series.mean_over_last(2) == pytest.approx(3.0)
        assert series.mean_over_last(4) == pytest.approx(1.75)

    @pytest.mark.parametrize("number_of_points", [0, 5])
    def test_out_of_range_raises(self, number_of_points):
        series = MetricSeries(
            key="k",
            x=np.arange(1, 5),
            x_label="step",
            y=np.zeros(4),
            standard_deviation=None,
            number_of_runs=1,
        )
        with pytest.raises(ValueError):
            series.mean_over_last(number_of_points)
