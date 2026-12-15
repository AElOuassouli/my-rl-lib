"""Behaviour shared by every policy: the `record` keyword and states with no actions."""

from random import seed
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from my_rl_lib.policies.abstract import Policy, validate_probabilities
from my_rl_lib.policies.epsilon_greedy import EpsilonGreedy
from my_rl_lib.policies.greedy import Greedy
from my_rl_lib.policies.upper_confidence_bound import UpperConfidenceBound
from my_rl_lib.values.action_state import ActionStateValues
from my_rl_lib.values.initializer import Initializer, InitializerType

STATE = 0
EMPTY_STATE = 1


def _make_env_and_values(actions_per_state: dict[int, list[int]]):
    env = MagicMock()
    env.get_terminal_states.return_value = []
    env.get_actions_per_state.return_value = actions_per_state
    initializer = Initializer(
        initializer_type=InitializerType.CONSTANT,
        terminal_states_value=None,
        constant_value_non_terminal=0.0,
    )
    values = ActionStateValues()
    values.init_from_environment(env, initializer)
    values.set_value((STATE, 0), 1.0)
    return env, values


POLICY_FACTORIES = [
    pytest.param(Greedy, id="greedy"),
    pytest.param(lambda: EpsilonGreedy(epsilon=0.1), id="epsilon_greedy"),
    pytest.param(UpperConfidenceBound, id="upper_confidence_bound"),
]


class TestStateWithoutActions:
    @pytest.mark.parametrize("make_policy", POLICY_FACTORIES)
    def test_initialises_and_leaves_the_state_empty(self, make_policy):
        env, values = _make_env_and_values({STATE: [0, 1], EMPTY_STATE: []})
        policy: Policy[int, int] = make_policy()
        policy.init_from_environment_and_values(env, values)
        assert policy.action_probabilities_per_state is not None
        assert policy.action_probabilities_per_state[EMPTY_STATE] == {}
        probabilities = policy.get_actions_probabilities_given_state(STATE)
        assert sum(probabilities.values()) == pytest.approx(1.0, abs=1e-12)

    @pytest.mark.parametrize("make_policy", POLICY_FACTORIES)
    def test_update_for_the_state_is_skipped(self, make_policy):
        env, values = _make_env_and_values({STATE: [0, 1], EMPTY_STATE: []})
        policy: Policy[int, int] = make_policy()
        policy.init_from_environment_and_values(env, values)
        policy.update_probabilities_for_state(EMPTY_STATE, values)
        policy.update_probabilities(values)
        assert policy.action_probabilities_per_state is not None
        assert policy.action_probabilities_per_state[EMPTY_STATE] == {}

    @pytest.mark.parametrize("make_policy", POLICY_FACTORIES)
    @pytest.mark.parametrize("record", [True, False])
    def test_select_action_raises(self, make_policy, record):
        env, values = _make_env_and_values({STATE: [0, 1], EMPTY_STATE: []})
        policy: Policy[int, int] = make_policy()
        policy.init_from_environment_and_values(env, values)
        with pytest.raises(ValueError, match="No possible actions"):
            policy.select_action(EMPTY_STATE, record=record)


class TestValidateProbabilities:
    @staticmethod
    def _validated_call(probabilities: dict[int, dict[int, float]]) -> None:
        @validate_probabilities()
        def update(self: SimpleNamespace) -> None:
            pass

        update(SimpleNamespace(action_probabilities_per_state=probabilities))

    def test_empty_state_is_skipped(self):
        self._validated_call({0: {0: 0.5, 1: 0.5}, 1: {}})

    def test_other_states_are_still_checked(self):
        with pytest.raises(ValueError, match="Sum of action probabilities for state 0"):
            self._validated_call({0: {0: 0.3}, 1: {}})


class TestRecordKeyword:
    @pytest.mark.parametrize(
        "make_policy",
        [
            pytest.param(Greedy, id="greedy"),
            pytest.param(lambda: EpsilonGreedy(epsilon=0.5), id="epsilon_greedy"),
        ],
    )
    def test_stateless_policies_accept_and_ignore_record(self, make_policy):
        env, values = _make_env_and_values({STATE: [0, 1, 2]})
        policy: Policy[int, int] = make_policy()
        policy.init_from_environment_and_values(env, values)
        before = dict(policy.get_actions_probabilities_given_state(STATE))

        seed(7)
        recorded = [policy.select_action(STATE) for _ in range(20)]
        seed(7)
        not_recorded = [policy.select_action(STATE, record=False) for _ in range(20)]

        assert recorded == not_recorded
        assert policy.get_actions_probabilities_given_state(STATE) == before
