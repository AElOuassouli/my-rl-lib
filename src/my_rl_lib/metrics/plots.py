"""Plot learning curves from metrics collectors, by metric key.

Any algorithm that records metrics in a `MetricsCollector` can be plotted the same way:
choose the metric keys, and give one collector per curve. A collector holds one run, or
the average of several runs (see `MetricsCollector.start_run`).

Examples:
    >>> plot_metrics(
    ...     {"sample average": sample_average_collector, "constant α = 0.1": constant_collector},
    ...     keys=[MetricType.STEP_REWARD, MetricType.OPTIMAL_ACTION],
    ...     file_path="figure_2_2.png",
    ... )
"""

import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure

from my_rl_lib.metrics.context_key import ContextKey
from my_rl_lib.metrics.metric_type import MetricType
from my_rl_lib.metrics.series import MetricSeries, metric_key_name


class SeriesSource(Protocol):
    """Anything that provides learning curves by metric key, such as a `MetricsCollector`."""

    def get_series(self, key: MetricType | ContextKey | str) -> MetricSeries:
        """Get the learning curve of a metric."""
        ...


@dataclass(frozen=True)
class PlotStyle:
    """How a metric is displayed.

    Attributes:
        y_label: Label of the y axis.
        scale: Factor applied to the values (e.g. 100 to show a fraction as a percentage).
        y_limits: Optional fixed (bottom, top) limits of the y axis.
    """

    y_label: str
    scale: float = 1.0
    y_limits: tuple[float, float] | None = None


PLOT_STYLES: dict[str, PlotStyle] = {
    MetricType.STEP_REWARD.value: PlotStyle(y_label="Average reward"),
    MetricType.OPTIMAL_ACTION.value: PlotStyle(
        y_label="% Optimal action", scale=100.0, y_limits=(0.0, 100.0)
    ),
    MetricType.EPISODE_REWARD.value: PlotStyle(y_label="Episode reward"),
    MetricType.EPISODE_STEPS.value: PlotStyle(y_label="Steps per episode"),
    MetricType.TD_ERROR.value: PlotStyle(y_label="TD error"),
    MetricType.VALUE_CHANGE.value: PlotStyle(y_label="Value change"),
}
"""Default display of known metrics. Unknown metrics use their name and no scaling.

Add or replace an entry to change how a metric is displayed.
"""


def plot_metrics(
    sources: Mapping[str, SeriesSource],
    keys: Sequence[MetricType | ContextKey | str],
    file_path: str | Path | None = None,
    title: str | None = None,
    smoothing_window: int = 1,
    show_standard_deviation: bool = False,
) -> Figure:
    """Plot learning curves: one subplot per metric key, one line per source.

    Subplots are stacked and share the x axis, which counts episodes or steps depending on
    the metric. With ``keys=[STEP_REWARD, OPTIMAL_ACTION]`` and one collector per method,
    this draws Figure 2.2 of Sutton & Barto.

    Args:
        sources: Label of each curve → its source (a `MetricsCollector`, for one run or the
            average of several runs).
        keys: Metrics to plot, as `MetricType`, `ContextKey` or string values.
        file_path: Where to save the figure. If ``None``, the figure is shown.
        title: Optional figure title.
        smoothing_window: Width of a moving average applied to each curve, to read noisy
            single runs. ``1`` (default) plots the values as they are. The smoothed curve
            starts at the window's first full position.
        show_standard_deviation: Shade ±1 standard deviation across runs around each curve
            that averages several runs.

    Returns:
        The matplotlib figure.

    Raises:
        ValueError: If `sources` or `keys` is empty, or `smoothing_window` is below 1.

    Warns:
        RuntimeWarning: When a source has no data for a key; that curve is skipped.
    """
    if not sources:
        raise ValueError("sources must contain at least one curve.")
    if not keys:
        raise ValueError("keys must contain at least one metric.")
    if smoothing_window < 1:
        raise ValueError("smoothing_window must be at least 1.")

    figure, axes = plt.subplots(
        len(keys), 1, sharex=True, figsize=(9, 3.2 * len(keys)), squeeze=False
    )
    run_counts: set[int] = set()

    for axis, key in zip(axes[:, 0], keys):
        name = metric_key_name(key)
        style = PLOT_STYLES.get(name, PlotStyle(y_label=name))
        x_label = None

        for label, source in sources.items():
            try:
                series = source.get_series(key)
            except KeyError as error:
                warnings.warn(f"Skipping '{label}' for '{name}': {error}", RuntimeWarning)
                continue

            x_label = series.x_label
            run_counts.add(series.number_of_runs)
            x = _smooth_positions(series.x, smoothing_window)
            y = _moving_average(series.y, smoothing_window) * style.scale
            (line,) = axis.plot(x, y, label=label, linewidth=1)

            if show_standard_deviation and series.standard_deviation is not None:
                spread = _moving_average(series.standard_deviation, smoothing_window) * style.scale
                axis.fill_between(x, y - spread, y + spread, color=line.get_color(), alpha=0.2)

        axis.set_ylabel(style.y_label)
        if style.y_limits is not None:
            axis.set_ylim(*style.y_limits)
        if x_label is not None and axis is axes[-1, 0]:  # shared x axis: label the bottom only
            axis.set_xlabel(x_label.capitalize() + "s")
        if axis.get_legend_handles_labels()[0]:
            axis.legend()
        axis.grid(alpha=0.3)

    figure.suptitle(_figure_title(title, run_counts))
    figure.tight_layout()

    if file_path is not None:
        figure.savefig(file_path)
        plt.close(figure)
    else:
        plt.show()
    return figure


def _moving_average(values: np.ndarray, window: int) -> np.ndarray:
    if window == 1:
        return values
    return np.convolve(values, np.ones(window) / window, mode="valid")


def _smooth_positions(x: np.ndarray, window: int) -> np.ndarray:
    return x if window == 1 else x[window - 1 :]


def _figure_title(title: str | None, run_counts: set[int]) -> str:
    """The title, with the number of runs averaged when it is the same for every curve."""
    runs_note = ""
    if len(run_counts) == 1 and (number_of_runs := next(iter(run_counts))) > 1:
        runs_note = f"(average of {number_of_runs} runs)"
    return " ".join(part for part in (title or "", runs_note) if part)
