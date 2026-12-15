"""Behaviour shared by every policy: the `record` keyword and states with no actions."""

from random import seed
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from my_rl_lib.policies.abstract import Policy, validate_probabilities
from my_rl_lib.policies.epsilon_greedy import EpsilonGreedy
from my_rl_lib.policies.greedy import Greedy
from my_rl_lib.policies.softmax import Softmax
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
    pytest.param(Softmax, id="softmax"),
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


def _bad_probabilities_subclass(policy_class):
    """A subclass of `policy_class` whose per-state update, when `corrupt`, leaves the
    probabilities of a state summing to 0.5."""

    class BadProbabilities(policy_class):
        corrupt: bool = True

        def update_probabilities_for_state(self, state, values):
            super().update_probabilities_for_state(state, values)
            state_actions = self.action_probabilities_per_state[state]
            if not self.corrupt or not state_actions:
                return
            for action in state_actions:
                state_actions[action] = 0.5 / len(state_actions)

    return BadProbabilities


CONCRETE_POLICY_CLASSES = [
    pytest.param(Greedy, id="greedy"),
    pytest.param(EpsilonGreedy, id="epsilon_greedy"),
    pytest.param(UpperConfidenceBound, id="upper_confidence_bound"),
    pytest.param(Softmax, id="softmax"),
]


class TestConcretePoliciesValidateProbabilities:
    @pytest.mark.parametrize("policy_class", CONCRETE_POLICY_CLASSES)
    def test_invalid_probabilities_raise_on_init(self, policy_class):
        env, values = _make_env_and_values({STATE: [0, 1]})
        policy = _bad_probabilities_subclass(policy_class)()
        with pytest.raises(ValueError, match="Sum of action probabilities for state 0 is 0.5"):
            policy.init_from_environment_and_values(env, values)

    @pytest.mark.parametrize("policy_class", CONCRETE_POLICY_CLASSES)
    def test_invalid_probabilities_raise_on_update(self, policy_class):
        env, values = _make_env_and_values({STATE: [0, 1]})
        policy = _bad_probabilities_subclass(policy_class)(corrupt=False)
        policy.init_from_environment_and_values(env, values)
        policy.update_probabilities(values)  # valid table: no error

        policy.corrupt = True
        with pytest.raises(ValueError, match="Sum of action probabilities for state 0"):
            policy.update_probabilities(values)

    @pytest.mark.parametrize("policy_class", CONCRETE_POLICY_CLASSES)
    def test_empty_state_is_skipped(self, policy_class):
        env, values = _make_env_and_values({STATE: [0, 1], EMPTY_STATE: []})
        policy = policy_class()
        policy.init_from_environment_and_values(env, values)
        policy.update_probabilities(values)
        assert policy.action_probabilities_per_state is not None
        assert policy.action_probabilities_per_state[EMPTY_STATE] == {}

    @pytest.mark.parametrize("policy_class", CONCRETE_POLICY_CLASSES)
    def test_other_states_are_still_checked_beside_an_empty_one(self, policy_class):
        env, values = _make_env_and_values({STATE: [0, 1], EMPTY_STATE: []})
        policy = _bad_probabilities_subclass(policy_class)()
        with pytest.raises(ValueError, match="Sum of action probabilities for state 0"):
            policy.init_from_environment_and_values(env, values)

    @pytest.mark.parametrize("policy_class", CONCRETE_POLICY_CLASSES)
    def test_incremental_update_is_not_validated(self, policy_class):
        env, values = _make_env_and_values({STATE: [0, 1]})
        policy = _bad_probabilities_subclass(policy_class)()
        policy.action_probabilities_per_state = {STATE: {0: 0.0, 1: 0.0}}
        policy.update_probabilities_for_state(STATE, values)
        assert sum(policy.action_probabilities_per_state[STATE].values()) == pytest.approx(0.5)


class TestRecordKeyword:
    @pytest.mark.parametrize(
        "make_policy",
        [
            pytest.param(Greedy, id="greedy"),
            pytest.param(lambda: EpsilonGreedy(epsilon=0.5), id="epsilon_greedy"),
            pytest.param(Softmax, id="softmax"),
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
