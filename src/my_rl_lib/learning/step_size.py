"""Step-size schedules for incremental updates.

Sutton & Barto separate the *form* of an incremental update (equation 2.4),

    NewEstimate ← OldEstimate + StepSize · [Target − OldEstimate],

from the *choice* of step size. A `StepSize` is that choice: it returns α_n for the
n-th update of a key. Keys follow the `ActionStateValues` entry convention, a
``(state, action)`` pair, so the same schedules serve bandits and TD methods.

Examples:
    >>> step_size = SampleAverageStepSize()
    >>> [step_size.next((0, 3)) for _ in range(3)]
    [1.0, 0.5, 0.3333333333333333]
    >>> ConstantStepSize(alpha=0.1).next((0, 3))
    0.1
"""

from abc import ABC, abstractmethod
from typing import Generic

from pydantic import BaseModel, Field, PrivateAttr

from my_rl_lib.types import KeyT


class StepSize(BaseModel, ABC, Generic[KeyT]):
    """Step-size schedule α_n(key), tracked per key (e.g. a ``(state, action)`` pair)."""

    @abstractmethod
    def next(self, key: KeyT) -> float:
        """Record one more update of `key` and return the step size to use for it.

        Args:
            key: What is being updated, e.g. ``(state, action)``.

        Returns:
            The step size α for this update.
        """

    def reset(self) -> None:
        """Forget all update counts. Algorithms call it at the start of each run."""


class ConstantStepSize(StepSize[KeyT]):
    """Constant step size α (§2.5).

    Gives an exponential recency-weighted average: recent rewards weigh more, which
    tracks nonstationary problems.

    Attributes:
        alpha: The step size, in (0, 1].
    """

    alpha: float = Field(gt=0, le=1)

    def next(self, key: KeyT) -> float:
        """Return `alpha`, whatever the key."""
        return self.alpha

    def reset(self) -> None:
        """Do nothing: a constant step size has no state."""


class SampleAverageStepSize(StepSize[KeyT]):
    """Sample-average step size α_n = 1/n (§2.4).

    ``n`` counts the updates of the key, including the current one. The estimate is then
    exactly the mean of the targets seen so far (the first update, with α_1 = 1, erases
    the initial value).
    """

    _update_counts: dict[KeyT, int] = PrivateAttr(default_factory=dict)

    def next(self, key: KeyT) -> float:
        """Count one more update of `key` and return 1 / (number of updates of `key`)."""
        update_count = self._update_counts.get(key, 0) + 1
        self._update_counts[key] = update_count
        return 1.0 / update_count

    def reset(self) -> None:
        """Forget all update counts."""
        self._update_counts.clear()
