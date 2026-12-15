"""Unit tests for the UpperConfidenceBound policy (Sutton & Barto, §2.7, eq. 2.10)."""

from math import log, sqrt
from random import seed
from unittest.mock import MagicMock

import pytest
from pydantic import ValidationError

from my_rl_lib.policies.abstract import TieBreaking
from my_rl_lib.policies.greedy import Greedy
from my_rl_lib.policies.upper_confidence_bound import UpperConfidenceBound
from my_rl_lib.values.action_state import ActionStateValues
from my_rl_lib.values.initializer import Initializer, InitializerType

STATE = 0


def _make_env_and_values(number_of_actions: int = 2, q_values: dict[int, float] | None = None):
    env = MagicMock()
    env.get_terminal_states.return_value = []
    env.get_actions_per_state.return_value = {STATE: list(range(number_of_actions))}
    initializer = Initializer(
        initializer_type=InitializerType.CONSTANT,
        terminal_states_value=None,
        constant_value_non_terminal=0.0,
    )
    values = ActionStateValues()
    values.init_from_environment(env, initializer)
    for action, value in (q_values or {}).items():
        values.set_value((STATE, action), value)
    return env, values


def _record(policy: UpperConfidenceBound, counts: dict[int, int]) -> None:
    """Select each action `count` times through `select_action`.

    The probabilities are forced to put all mass on the wanted action before each draw,
    so the draw is deterministic; callers refresh them with
    `update_probabilities_for_state` afterwards.
    """
    assert policy.action_probabilities_per_state is not None
    state_probabilities = policy.action_probabilities_per_state[STATE]
    for action, count in counts.items():
        for other_action in state_probabilities:
            state_probabilities[other_action] = 1.0 if other_action == action else 0.0
        for _ in range(count):
            assert policy.select_action(STATE) == action


def _probabilities(policy: UpperConfidenceBound) -> dict[int, float]:
    return policy.get_actions_probabilities_given_state(STATE)


class TestValidation:
    def test_negative_c_raises(self):
        with pytest.raises(ValidationError):
            UpperConfidenceBound(c=-0.1)

    def test_defaults(self):
        policy = UpperConfidenceBound()
        assert policy.c == 2.0
        assert policy.tie_breaking == TieBreaking.RANDOM


class TestUntriedActions:
    def test_initial_probabilities_are_uniform(self):
        env, values = _make_env_and_values(number_of_actions=4)
        policy = UpperConfidenceBound()
        policy.init_from_environment_and_values(env, values)
        assert _probabilities(policy) == pytest.approx({a: 0.25 for a in range(4)})

    @pytest.mark.parametrize("c", [0.0, 2.0])
    def test_only_untried_actions_are_maximising(self, c):
        # Arm 0 has a much higher estimate, but untried arms are maximising whatever c.
        env, values = _make_env_and_values(number_of_actions=4, q_values={0: 10.0, 1: 5.0})
        policy = UpperConfidenceBound(c=c)
        policy.init_from_environment_and_values(env, values)
        _record(policy, {0: 1, 1: 2})
        policy.update_probabilities_for_state(STATE, values)
        assert _probabilities(policy) == pytest.approx({0: 0.0, 1: 0.0, 2: 0.5, 3: 0.5})

    def test_first_tie_breaking_picks_first_untried_action(self):
        env, values = _make_env_and_values(number_of_actions=3)
        policy = UpperConfidenceBound(tie_breaking=TieBreaking.FIRST)
        policy.init_from_environment_and_values(env, values)
        _record(policy, {0: 1})
        policy.update_probabilities_for_state(STATE, values)
        assert _probabilities(policy) == pytest.approx({0: 0.0, 1: 1.0, 2: 0.0})


class TestScores:
    def test_hand_computed_case(self):
        # Q = (1.0, 0.5), N = (3, 1), c = 2, t = 3 + 1 + 1 = 5:
        # arm 0: 1.0 + 2 sqrt(ln 5 / 3) ≈ 2.47; arm 1: 0.5 + 2 sqrt(ln 5 / 1) ≈ 3.04.
        assert 1.0 + 2 * sqrt(log(5) / 3) == pytest.approx(2.465, abs=1e-3)
        assert 0.5 + 2 * sqrt(log(5)) == pytest.approx(3.037, abs=1e-3)
        env, values = _make_env_and_values(q_values={0: 1.0, 1: 0.5})
        policy = UpperConfidenceBound(c=2)
        policy.init_from_environment_and_values(env, values)
        _record(policy, {0: 3, 1: 1})
        policy.update_probabilities_for_state(STATE, values)
        assert _probabilities(policy) == pytest.approx({0: 0.0, 1: 1.0})

    def test_small_c_favours_the_estimate(self):
        # Same counts as the hand-computed case, c = 0.1: arm 0 ≈ 1.07 beats arm 1 ≈ 0.63.
        env, values = _make_env_and_values(q_values={0: 1.0, 1: 0.5})
        policy = UpperConfidenceBound(c=0.1)
        policy.init_from_environment_and_values(env, values)
        _record(policy, {0: 3, 1: 1})
        policy.update_probabilities_for_state(STATE, values)
        assert _probabilities(policy) == pytest.approx({0: 1.0, 1: 0.0})

    def test_c_zero_with_all_arms_tried_is_greedy(self):
        q_values = {0: 0.2, 1: 0.9, 2: 0.9, 3: -1.0}
        env, values = _make_env_and_values(number_of_actions=4, q_values=q_values)
        policy = UpperConfidenceBound(c=0)
        policy.init_from_environment_and_values(env, values)
        _record(policy, {0: 1, 1: 5, 2: 2, 3: 7})
        policy.update_probabilities_for_state(STATE, values)
        greedy = Greedy()
        greedy.init_from_environment_and_values(env, values)
        assert _probabilities(policy) == pytest.approx(
            greedy.get_actions_probabilities_given_state(STATE)
        )

    def test_ties_split_under_random(self):
        env, values = _make_env_and_values(number_of_actions=3, q_values={0: 1.0, 1: 1.0})
        policy = UpperConfidenceBound(c=1)
        policy.init_from_environment_and_values(env, values)
        _record(policy, {0: 2, 1: 2, 2: 2})
        policy.update_probabilities_for_state(STATE, values)
        assert _probabilities(policy) == pytest.approx({0: 0.5, 1: 0.5, 2: 0.0})

    def test_ties_go_to_first_under_first(self):
        env, values = _make_env_and_values(number_of_actions=3, q_values={0: 1.0, 1: 1.0})
        policy = UpperConfidenceBound(c=1, tie_breaking=TieBreaking.FIRST)
        policy.init_from_environment_and_values(env, values)
        _record(policy, {0: 2, 1: 2, 2: 2})
        policy.update_probabilities_for_state(STATE, values)
        assert _probabilities(policy) == pytest.approx({0: 1.0, 1: 0.0, 2: 0.0})

    @pytest.mark.parametrize("counts", [{}, {0: 1}, {0: 3, 1: 1, 2: 4}, {0: 2, 1: 2, 2: 2}])
    def test_probabilities_sum_to_one(self, counts):
        env, values = _make_env_and_values(number_of_actions=3, q_values={0: 0.3, 1: 0.3})
        policy = UpperConfidenceBound()
        policy.init_from_environment_and_values(env, values)
        _record(policy, counts)
        policy.update_probabilities(values)
        assert sum(_probabilities(policy).values()) == pytest.approx(1.0, abs=1e-12)


class TestCounts:
    def test_select_action_increments_counts(self):
        env, values = _make_env_and_values(number_of_actions=3)
        policy = UpperConfidenceBound()
        policy.init_from_environment_and_values(env, values)
        _record(policy, {0: 2, 2: 1})
        assert policy.action_counts(STATE) == {0: 2, 1: 0, 2: 1}

    def test_each_select_action_adds_exactly_one(self):
        seed(3)
        env, values = _make_env_and_values(number_of_actions=3)
        policy = UpperConfidenceBound()
        policy.init_from_environment_and_values(env, values)
        for _ in range(7):
            counts_before = policy.action_counts(STATE)
            action = policy.select_action(STATE)
            expected = dict(counts_before)
            expected[action] += 1
            assert policy.action_counts(STATE) == expected

    def test_select_action_without_record_leaves_counts_unchanged(self):
        seed(4)
        env, values = _make_env_and_values(number_of_actions=3)
        policy = UpperConfidenceBound()
        policy.init_from_environment_and_values(env, values)
        _record(policy, {0: 1})
        policy.update_probabilities_for_state(STATE, values)
        before_counts = policy.action_counts(STATE)
        before_probabilities = dict(_probabilities(policy))
        drawn = {policy.select_action(STATE, record=False) for _ in range(50)}
        assert drawn <= {1, 2}
        assert policy.action_counts(STATE) == before_counts
        assert _probabilities(policy) == before_probabilities

    def test_record_flag_makes_no_random_draw(self):
        env, values = _make_env_and_values(number_of_actions=4)
        recorded = UpperConfidenceBound()
        not_recorded = UpperConfidenceBound()
        recorded.init_from_environment_and_values(env, values)
        not_recorded.init_from_environment_and_values(env, values)
        seed(5)
        first = [recorded.select_action(STATE) for _ in range(20)]
        seed(5)
        second = [not_recorded.select_action(STATE, record=False) for _ in range(20)]
        assert first == second

    def test_action_counts_returns_a_copy(self):
        env, values = _make_env_and_values()
        policy = UpperConfidenceBound()
        policy.init_from_environment_and_values(env, values)
        policy.action_counts(STATE)[0] = 99
        assert policy.action_counts(STATE) == {0: 0, 1: 0}

    def test_unknown_state_has_no_counts(self):
        assert UpperConfidenceBound().action_counts(42) == {}

    def test_init_resets_counts_and_probabilities(self):
        env, values = _make_env_and_values(q_values={0: 1.0, 1: 0.5})
        policy = UpperConfidenceBound()
        policy.init_from_environment_and_values(env, values)
        _record(policy, {0: 3, 1: 1})
        policy.update_probabilities_for_state(STATE, values)
        policy.init_from_environment_and_values(env, values)
        assert policy.action_counts(STATE) == {0: 0, 1: 0}
        assert _probabilities(policy) == pytest.approx({0: 0.5, 1: 0.5})

    def test_update_before_init_raises(self):
        _, values = _make_env_and_values()
        with pytest.raises(ValueError, match="initialized"):
            UpperConfidenceBound().update_probabilities_for_state(STATE, values)
        with pytest.raises(ValueError, match="initialized"):
            UpperConfidenceBound().update_probabilities(values)

    def test_state_without_actions_is_left_empty(self):
        env, values = _make_env_and_values()
        env.get_actions_per_state.return_value = {STATE: [0, 1], 1: []}
        policy = UpperConfidenceBound()
        policy.init_from_environment_and_values(env, values)
        assert policy.action_probabilities_per_state is not None
        assert policy.action_probabilities_per_state[1] == {}
        assert _probabilities(policy) == pytest.approx({0: 0.5, 1: 0.5})

    def test_unknown_state_update_raises(self):
        env, values = _make_env_and_values()
        policy = UpperConfidenceBound()
        policy.init_from_environment_and_values(env, values)
        with pytest.raises(ValueError, match="not found"):
            policy.update_probabilities_for_state(7, values)


class TestPlainLoop:
    def test_tries_every_arm_once_then_follows_equation_2_10(self):
        # A plain loop, without simple_bandit: select, update values, refresh.
        # Deterministic rewards per arm and sample averages make Q exact.
        seed(6)
        rewards = {0: 0.2, 1: 1.0, 2: 0.5}
        c = 0.5
        env, values = _make_env_and_values(number_of_actions=3)
        policy = UpperConfidenceBound(c=c, tie_breaking=TieBreaking.FIRST)
        policy.init_from_environment_and_values(env, values)

        selected = []
        for _ in range(30):
            counts_before = policy.action_counts(STATE)
            action = policy.select_action(STATE)
            selected.append(action)
            if all(count > 0 for count in counts_before.values()):
                # Independent oracle: eq. 2.10 computed here from the counts before the step.
                t = sum(counts_before.values()) + 1
                scores = {a: rewards[a] + c * sqrt(log(t) / counts_before[a]) for a in rewards}
                assert action == max(scores, key=lambda a: scores[a])
            values.set_value((STATE, action), rewards[action])
            policy.update_probabilities_for_state(STATE, values)

        assert sorted(selected[:3]) == [0, 1, 2]
        assert sum(policy.action_counts(STATE).values()) == 30
