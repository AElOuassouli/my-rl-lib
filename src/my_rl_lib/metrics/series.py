"""Learning curves read back from a `MetricsCollector`."""

from dataclasses import dataclass
from enum import Enum
from typing import Literal

import numpy as np

XLabel = Literal["episode", "step"]


def metric_key_name(key: Enum | str) -> str:
    """Normalise a metric key to its string name.

    `MetricType` and `ContextKey` members share their string values, so both (or the
    plain string) designate the same metric.

    Examples:
        >>> metric_key_name(MetricType.STEP_REWARD) == metric_key_name(ContextKey.STEP_REWARD)
        True
    """
    return str(key.value) if isinstance(key, Enum) else key


@dataclass(frozen=True)
class MetricSeries:
    """A learning curve: one run, or the per-point average of several runs.

    Attributes:
        key: Name of the metric (e.g. ``"step_reward"``).
        x: Episode numbers (episode-level metrics) or step numbers 1..N (step-level
            metrics, recorded with ``on_step``).
        x_label: ``"episode"`` or ``"step"``: what `x` counts.
        y: The values of a single run, or their mean across runs at each point.
        standard_deviation: Population standard deviation across runs at each point, or
            ``None`` for a single run.
        number_of_runs: How many runs `y` averages.
    """

    key: str
    x: np.ndarray
    x_label: XLabel
    y: np.ndarray
    standard_deviation: np.ndarray | None
    number_of_runs: int

    def mean_over_last(self, number_of_points: int) -> float:
        """Mean of `y` over the last `number_of_points` points.

        Useful to summarise a run with one number, as in the parameter study of
        Exercise 2.11 (average reward over the last steps).

        Raises:
            ValueError: If `number_of_points` is not in [1, len(y)].
        """
        if not 1 <= number_of_points <= len(self.y):
            raise ValueError(
                f"number_of_points must be in [1, {len(self.y)}], got {number_of_points}."
            )
        return float(np.mean(self.y[-number_of_points:]))
