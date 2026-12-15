"""Policies: greedy, epsilon-greedy, upper-confidence-bound, and the tie-breaking rule."""

from my_rl_lib.policies.abstract import Policy, TieBreaking
from my_rl_lib.policies.epsilon_greedy import EpsilonGreedy
from my_rl_lib.policies.greedy import Greedy
from my_rl_lib.policies.upper_confidence_bound import UpperConfidenceBound

__all__ = [
    "Policy",
    "TieBreaking",
    "EpsilonGreedy",
    "Greedy",
    "UpperConfidenceBound",
]
