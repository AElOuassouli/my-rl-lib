"""Tie-breaking in greedy policies (Sutton & Barto p. 27, p. 32: "breaking ties randomly")."""

from collections import Counter
from random import seed
from unittest.mock import MagicMock

import pytest

from my_rl_lib.policies.abstract import TieBreaking, get_greedy_actions
from my_rl_lib.policies.epsilon_greedy import EpsilonGreedy
from my_rl_lib.policies.greedy import Greedy
from my_rl_lib.values.action_state import ActionStateValues
from my_rl_lib.values.initializer import Initializer, InitializerType


def _make_env_and_values(state_values: list[float]):
    """One state (0) with four actions holding the given values."""
    env = MagicMock()
    env.get_terminal_states.return_value = []
    env.get_actions_per_state.return_value = {0: [0, 1, 2, 3]}
    init = Initializer(
        initializer_type=InitializerType.CONSTANT,
        terminal_states_value=None,
        constant_value_non_terminal=0.0,
    )
    values = ActionStateValues()
    values.init_from_environment(env, init)
    for action, value in enumerate(state_values):
        values.set_value((0, action), value)
    return env, values


def _probabilities(policy, env, values) -> list[float]:
    policy.init_from_environment_and_values(env, values)
    return [policy.get_action_probability_given_state(0, action) for action in range(4)]


class TestDefaults:
    def test_greedy_defaults_to_random(self):
        assert Greedy().tie_breaking == TieBreaking.RANDOM

    def test_epsilon_greedy_defaults_to_random(self):
        assert EpsilonGreedy().tie_breaking == TieBreaking.RANDOM


class TestGetGreedyActions:
    def test_random_returns_all_ties(self):
        _, values = _make_env_and_values([1.0, 0.0, 1.0, 0.0])
        assert get_greedy_actions(values, 0, TieBreaking.RANDOM) == [0, 2]

    def test_first_returns_first_maximum_only(self):
        _, values = _make_env_and_values([1.0, 0.0, 1.0, 0.0])
        assert get_greedy_actions(values, 0, TieBreaking.FIRST) == [0]


class TestGreedyTieBreaking:
    def test_all_equal_gives_uniform_distribution(self):
        env, values = _make_env_and_values([0.0, 0.0, 0.0, 0.0])
        assert _probabilities(Greedy(), env, values) == pytest.approx([0.25] * 4)

    def test_two_ties_share_the_probability(self):
        env, values = _make_env_and_values([0.0, 2.0, 2.0, 1.0])
        assert _probabilities(Greedy(), env, values) == pytest.approx([0.0, 0.5, 0.5, 0.0])

    def test_first_reproduces_legacy_behaviour(self):
        env, values = _make_env_and_values([0.0, 0.0, 0.0, 0.0])
        policy = Greedy(tie_breaking=TieBreaking.FIRST)
        assert _probabilities(policy, env, values) == pytest.approx([1.0, 0.0, 0.0, 0.0])

    def test_no_tie_is_unchanged(self):
        env, values = _make_env_and_values([0.0, 3.0, 2.0, 1.0])
        assert _probabilities(Greedy(), env, values) == pytest.approx([0.0, 1.0, 0.0, 0.0])


class TestEpsilonGreedyTieBreaking:
    def test_all_equal_gives_uniform_distribution(self):
        env, values = _make_env_and_values([0.0, 0.0, 0.0, 0.0])
        policy = EpsilonGreedy(epsilon=0.1)
        assert _probabilities(policy, env, values) == pytest.approx([0.25] * 4)

    def test_two_of_four_tied(self):
        # tied: 0.1/4 + 0.9/2 = 0.475 ; others: 0.1/4 = 0.025
        env, values = _make_env_and_values([0.0, 2.0, 2.0, 1.0])
        probabilities = _probabilities(EpsilonGreedy(epsilon=0.1), env, values)
        assert probabilities == pytest.approx([0.025, 0.475, 0.475, 0.025])
        assert sum(probabilities) == pytest.approx(1.0)

    def test_first_reproduces_legacy_behaviour(self):
        env, values = _make_env_and_values([0.0, 0.0, 0.0, 0.0])
        policy = EpsilonGreedy(epsilon=0.1, tie_breaking=TieBreaking.FIRST)
        assert _probabilities(policy, env, values) == pytest.approx([0.925, 0.025, 0.025, 0.025])

    def test_sampling_breaks_ties_randomly(self):
        # With epsilon=0, sampling only ever picks one of the two tied actions, each about half
        # of the time: this is "argmax with ties broken randomly".
        seed(0)
        env, values = _make_env_and_values([0.0, 2.0, 2.0, 1.0])
        policy = EpsilonGreedy(epsilon=0.0)
        policy.init_from_environment_and_values(env, values)
        counts = Counter(policy.select_action(0) for _ in range(2000))
        assert set(counts) == {1, 2}
        assert counts[1] == pytest.approx(1000, abs=150)
