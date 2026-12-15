from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Generic

from my_rl_lib.types import ActionT, StateT

if TYPE_CHECKING:
    from my_rl_lib.policies.abstract import Policy
    from my_rl_lib.policies.softmax import Softmax
    from my_rl_lib.values.action_state import ActionStateValues


@dataclass
class LearningResult(Generic[StateT, ActionT]):
    """Result returned by all single-value-function learning algorithms."""

    values: ActionStateValues[StateT, ActionT]
    policy: Policy[StateT, ActionT]


@dataclass
class GradientBanditResult(Generic[StateT, ActionT]):
    """Result returned by the gradient bandit algorithm (Sutton & Barto, §2.8).

    The preferences H(s, a) are not action values: only their differences matter (the
    soft-max is unchanged when a constant is added to every preference of a state), and
    they do not estimate the expected reward of an action.

    Attributes:
        preferences: The final preferences H(s, a).
        policy: The soft-max policy over the final preferences (eq. 2.11).
        baseline: The final reward baseline R̄ per state, 0.0 when there is no baseline.
    """

    preferences: ActionStateValues[StateT, ActionT]
    policy: Softmax[StateT, ActionT]
    baseline: dict[StateT, float]


@dataclass
class DoubleQLearningResult(Generic[StateT, ActionT]):
    """Result returned by Double Q-Learning, which maintains two value functions."""

    values_a: ActionStateValues[StateT, ActionT]
    values_b: ActionStateValues[StateT, ActionT]
    policy: Policy[StateT, ActionT]
