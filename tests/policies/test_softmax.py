"""Unit tests for the Softmax policy (Sutton & Barto, §2.8, eq. 2.11)."""

import random
from math import e, exp, isfinite
from unittest.mock import MagicMock

import pytest
from pydantic import ValidationError

from my_rl_lib.environments.k_armed_bandit import KArmedBandit
from my_rl_lib.learning.bandit.simple_bandit import simple_bandit
from my_rl_lib.policies.softmax import Softmax
from my_rl_lib.values.action_state import ActionStateValues
from my_rl_lib.values.initializer import Initializer, InitializerType

STATE = 0
EMPTY_STATE = 1

# The probabilities are a few float operations away from the closed forms below.
TOLERANCE = 1e-12


def _make_env_and_values(
    q_values: dict[int, float], actions_per_state: dict[int, list[int]] | None = None
):
    env = MagicMock()
    env.get_terminal_states.return_value = []
    env.get_actions_per_state.return_value = actions_per_state or {STATE: list(q_values)}
    initializer = Initializer(
        initializer_type=InitializerType.CONSTANT,
        terminal_states_value=None,
        constant_value_non_terminal=0.0,
    )
    values = ActionStateValues()
    values.init_from_environment(env, initializer)
    for action, value in q_values.items():
        values.set_value((STATE, action), value)
    return env, values


def _probabilities_for(q_values: dict[int, float], temperature: float = 1.0) -> dict[int, float]:
    env, values = _make_env_and_values(q_values)
    policy: Softmax[int, int] = Softmax(temperature=temperature)
    policy.init_from_environment_and_values(env, values)
    return policy.get_actions_probabilities_given_state(STATE)


class TestValidation:
    def test_default_temperature(self):
        assert Softmax().temperature == 1.0

    @pytest.mark.parametrize("temperature", [0.0, -1.0])
    def test_non_positive_temperature_raises(self, temperature):
        with pytest.raises(ValidationError):
            Softmax(temperature=temperature)


class TestProbabilities:
    def test_equal_values_give_uniform_distribution(self):
        probabilities = _probabilities_for({0: 3.0, 1: 3.0, 2: 3.0, 3: 3.0})
        assert probabilities == pytest.approx({a: 0.25 for a in range(4)}, abs=TOLERANCE)

    def test_values_one_and_two_with_unit_temperature(self):
        probabilities = _probabilities_for({0: 1.0, 1: 2.0})
        assert probabilities == pytest.approx(
            {0: e / (e + e**2), 1: e**2 / (e + e**2)}, abs=TOLERANCE
        )

    def test_values_one_and_two_with_temperature_two(self):
        # exp(1/2) / (exp(1/2) + exp(1)) = 1 / (1 + exp(1/2))
        probabilities = _probabilities_for({0: 1.0, 1: 2.0}, temperature=2.0)
        expected_first = 1.0 / (1.0 + exp(0.5))
        assert probabilities == pytest.approx(
            {0: expected_first, 1: 1.0 - expected_first}, abs=TOLERANCE
        )

    def test_large_values_do_not_overflow(self):
        probabilities = _probabilities_for({0: 1000.0, 1: 1001.0})
        assert all(isfinite(probability) for probability in probabilities.values())
        assert sum(probabilities.values()) == pytest.approx(1.0, abs=TOLERANCE)
        assert probabilities == pytest.approx(_probabilities_for({0: 0.0, 1: 1.0}), abs=TOLERANCE)

    def test_update_follows_new_values(self):
        env, values = _make_env_and_values({0: 0.0, 1: 0.0})
        policy: Softmax[int, int] = Softmax()
        policy.init_from_environment_and_values(env, values)
        values.set_value((STATE, 1), 1.0)
        policy.update_probabilities_for_state(STATE, values)
        assert policy.get_actions_probabilities_given_state(STATE)[1] == pytest.approx(
            e / (1.0 + e), abs=TOLERANCE
        )


class TestTemperatureLimits:
    """The limits of `Softmax`'s docstring, on fixed values 1, 2 and 1.5 (gap Δ ≤ 1)."""

    VALUES = {0: 1.0, 1: 2.0, 2: 1.5}

    def test_low_temperature_is_almost_greedy(self):
        # τ = 1e-3: each non-greedy action gets at most exp(−0.5/τ) = exp(−500) ≈ 1e-217 of
        # the greedy one, so the greedy mass is 1 up to rounding; 1e-12 bounds both.
        probabilities = _probabilities_for(self.VALUES, temperature=1e-3)
        assert probabilities[1] == pytest.approx(1.0, abs=1e-12)
        assert probabilities[0] < 1e-12
        assert probabilities[2] < 1e-12

    def test_high_temperature_is_almost_uniform(self):
        # τ = 1e3: the weights exp(V/τ) differ by a factor at most exp(Δ/τ) = exp(1e-3), so
        # every probability is within about Δ/(n·τ) = 1/3000 ≈ 3.3e-4 of 1/n; 1e-3 bounds it.
        probabilities = _probabilities_for(self.VALUES, temperature=1e3)
        assert probabilities == pytest.approx({a: 1 / 3 for a in range(3)}, abs=1e-3)
        # Still ordered as the values: the limit is approached, not reached.
        assert probabilities[1] > probabilities[2] > probabilities[0]


class TestEdgeCases:
    def test_state_without_actions_keeps_empty_dict(self):
        env, values = _make_env_and_values(
            {0: 1.0, 1: 2.0}, actions_per_state={STATE: [0, 1], EMPTY_STATE: []}
        )
        policy: Softmax[int, int] = Softmax()
        policy.init_from_environment_and_values(env, values)
        policy.update_probabilities_for_state(EMPTY_STATE, values)
        policy.update_probabilities(values)
        assert policy.action_probabilities_per_state is not None
        assert policy.action_probabilities_per_state[EMPTY_STATE] == {}

    def test_update_before_initialisation_raises(self):
        _, values = _make_env_and_values({0: 1.0, 1: 2.0})
        with pytest.raises(ValueError, match="not been initialized"):
            Softmax().update_probabilities(values)

    def test_update_for_state_before_initialisation_raises(self):
        _, values = _make_env_and_values({0: 1.0, 1: 2.0})
        with pytest.raises(ValueError, match="not been initialized"):
            Softmax().update_probabilities_for_state(STATE, values)

    def test_unknown_state_raises(self):
        env, values = _make_env_and_values({0: 1.0, 1: 2.0})
        policy: Softmax[int, int] = Softmax()
        policy.init_from_environment_and_values(env, values)
        with pytest.raises(ValueError, match="not found"):
            policy.update_probabilities_for_state(42, values)


NON_FINITE_VALUES = [float("inf"), float("-inf"), float("nan")]


class TestNonFiniteValues:
    @pytest.mark.parametrize("bad_value", NON_FINITE_VALUES, ids=["+inf", "-inf", "nan"])
    def test_initialisation_raises(self, bad_value):
        env, values = _make_env_and_values({0: 1.0, 1: bad_value})
        policy: Softmax[int, int] = Softmax()
        with pytest.raises(ValueError, match=f"state {STATE} has non-finite values"):
            policy.init_from_environment_and_values(env, values)

    @pytest.mark.parametrize("bad_value", NON_FINITE_VALUES, ids=["+inf", "-inf", "nan"])
    def test_per_state_update_raises(self, bad_value):
        env, values = _make_env_and_values({0: 1.0, 1: 2.0})
        policy: Softmax[int, int] = Softmax()
        policy.init_from_environment_and_values(env, values)
        values.set_value((STATE, 1), bad_value)
        with pytest.raises(ValueError, match=f"state {STATE} has non-finite values"):
            policy.update_probabilities_for_state(STATE, values)


class TestSimpleBandit:
    def test_runs_as_simple_bandit_policy(self):
        policy: Softmax[int, int] = Softmax()
        result = simple_bandit(
            KArmedBandit(seed=0), num_steps=200, policy=policy, show_progress=False
        )
        assert result.policy is policy

    @pytest.mark.parametrize("temperature", [0.5, 1.0, 4.0])
    def test_final_probabilities_are_softmax_of_learned_values(self, temperature):
        # Boltzmann exploration over Q: after the run, π(· | s) is the soft-max of the
        # final Q(s, ·) at τ, computed here independently with `math.exp`.
        random.seed(0)
        policy: Softmax[int, int] = Softmax(temperature=temperature)
        result = simple_bandit(
            KArmedBandit(seed=0), num_steps=200, policy=policy, show_progress=False
        )
        assert result.values.values is not None
        for state, state_values in result.values.values.items():
            weights = {action: exp(value / temperature) for action, value in state_values.items()}
            total = sum(weights.values())
            expected = {action: weight / total for action, weight in weights.items()}
            # Q stays of order 1 on the testbed, so the stable (max-subtracted) form and
            # this direct one differ by a few ulps: 1e-12 is far above that.
            assert policy.get_actions_probabilities_given_state(state) == pytest.approx(
                expected, abs=TOLERANCE
            )
        # Learning happened, so the check is not on uniform probabilities only.
        assert max(abs(value) for value in result.values.values[0].values()) > 0.1
