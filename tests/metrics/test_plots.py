"""Unit tests for plot_metrics."""

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pytest

from my_rl_lib.metrics import MetricsCollector, MetricType
from my_rl_lib.metrics.plots import PLOT_STYLES, plot_metrics

KEYS = [MetricType.STEP_REWARD, MetricType.OPTIMAL_ACTION]


def _collector(runs: list[tuple[list[float], list[float]]]) -> MetricsCollector:
    collector = MetricsCollector(track=KEYS)
    for rewards, optimal in runs:
        if len(runs) > 1:
            collector.start_run()
        for step, (reward, flag) in enumerate(zip(rewards, optimal)):
            collector.on_step(episode=0, step=step, step_reward=reward, optimal_action=flag)
    return collector


@pytest.fixture
def single_run():
    return _collector([([1.0, 2.0, 3.0, 4.0], [0.0, 1.0, 1.0, 1.0])])


@pytest.fixture
def two_runs():
    return _collector(
        [([1.0, 1.0, 1.0, 1.0], [1.0, 0.0, 1.0, 1.0]), ([3.0, 3.0, 3.0, 3.0], [1.0, 1.0, 0.0, 1.0])]
    )


def test_writes_a_file(tmp_path, single_run):
    file_path = tmp_path / "curves.png"
    plot_metrics({"run": single_run}, keys=KEYS, file_path=file_path)
    assert file_path.exists()


def test_one_axis_per_key(tmp_path, single_run):
    figure = plot_metrics({"run": single_run}, keys=KEYS, file_path=tmp_path / "x.png")
    assert len(figure.axes) == 2
    assert [axis.get_ylabel() for axis in figure.axes] == ["Average reward", "% Optimal action"]
    assert figure.axes[0].get_xlabel() == ""
    assert figure.axes[1].get_xlabel() == "Steps"


def test_optimal_action_is_shown_as_a_percentage(tmp_path, two_runs):
    figure = plot_metrics({"runs": two_runs}, keys=KEYS, file_path=tmp_path / "x.png")
    line = figure.axes[1].get_lines()[0]
    assert line.get_ydata().tolist() == pytest.approx([100.0, 50.0, 50.0, 100.0])
    assert figure.axes[1].get_ylim() == (0.0, 100.0)


def test_one_line_per_source_and_mixed_sources(tmp_path, single_run, two_runs):
    figure = plot_metrics(
        {"one run": single_run, "two runs": two_runs}, keys=KEYS, file_path=tmp_path / "x.png"
    )
    labels = [line.get_label() for line in figure.axes[0].get_lines()]
    assert labels == ["one run", "two runs"]


def test_title_mentions_number_of_runs(tmp_path, two_runs):
    figure = plot_metrics(
        {"runs": two_runs}, keys=KEYS, title="Testbed", file_path=tmp_path / "x.png"
    )
    assert figure._suptitle.get_text() == "Testbed (average of 2 runs)"


def test_missing_key_warns_and_skips(tmp_path, single_run):
    other = MetricsCollector(track=[MetricType.STEP_REWARD])
    other.on_step(episode=0, step=0, step_reward=1.0)
    with pytest.warns(RuntimeWarning, match="Skipping 'other'"):
        figure = plot_metrics(
            {"run": single_run, "other": other}, keys=KEYS, file_path=tmp_path / "x.png"
        )
    assert len(figure.axes[1].get_lines()) == 1


def test_smoothing_window(tmp_path, single_run):
    figure = plot_metrics(
        {"run": single_run},
        keys=[MetricType.STEP_REWARD],
        smoothing_window=2,
        file_path=tmp_path / "x.png",
    )
    line = figure.axes[0].get_lines()[0]
    assert line.get_xdata().tolist() == [2, 3, 4]
    assert line.get_ydata().tolist() == pytest.approx([1.5, 2.5, 3.5])


def test_standard_deviation_band_only_for_several_runs(tmp_path, single_run, two_runs):
    figure = plot_metrics(
        {"one": single_run, "two": two_runs},
        keys=[MetricType.STEP_REWARD],
        show_standard_deviation=True,
        file_path=tmp_path / "x.png",
    )
    assert len(figure.axes[0].collections) == 1


def test_unknown_key_uses_its_name(tmp_path):
    collector = MetricsCollector(track=[MetricType.EPSILON])
    collector.on_episode_end(episode=0, epsilon=0.1)
    collector.on_episode_end(episode=1, epsilon=0.05)
    figure = plot_metrics({"run": collector}, keys=["epsilon"], file_path=tmp_path / "x.png")
    assert figure.axes[0].get_ylabel() == "epsilon"
    assert figure.axes[0].get_xlabel() == "Episodes"
    assert MetricType.EPSILON.value not in PLOT_STYLES


@pytest.mark.parametrize(
    "arguments",
    [{"sources": {}}, {"keys": []}, {"smoothing_window": 0}],
)
def test_invalid_arguments(single_run, arguments):
    call = {"sources": {"run": single_run}, "keys": KEYS} | arguments
    with pytest.raises(ValueError):
        plot_metrics(**call)


def test_works_with_episode_metrics_of_other_algorithms(tmp_path):
    collector = MetricsCollector(track=[MetricType.EPISODE_STEPS])
    for steps in ([10, 8, 5], [12, 6, 5]):
        collector.start_run()
        for episode, value in enumerate(steps):
            collector.on_episode_end(episode=episode, episode_steps=value)
    figure = plot_metrics(
        {"Q-learning": collector}, keys=[MetricType.EPISODE_STEPS], file_path=tmp_path / "x.png"
    )
    assert figure.axes[0].get_lines()[0].get_ydata().tolist() == pytest.approx([11.0, 7.0, 5.0])
    assert np.array_equal(figure.axes[0].get_lines()[0].get_xdata(), [0, 1, 2])
