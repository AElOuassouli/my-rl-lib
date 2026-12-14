"""Unit tests for the KArmedBandit environment."""

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pytest
from pydantic import ValidationError

from my_rl_lib.environments.abstract import EnvironmentType
from my_rl_lib.environments.info import OptimalActionInfo
from my_rl_lib.environments.k_armed_bandit import BANDIT_STATE, KArmedBandit
from my_rl_lib.values.action_state import ActionStateValues
from my_rl_lib.values.initializer import Initializer, InitializerType


def _rewards(bandit: KArmedBandit, action: int, number_of_steps: int) -> list[float]:
    return [bandit.step(action).reward for _ in range(number_of_steps)]


class TestGetters:
    def test_single_state(self):
        assert KArmedBandit(k=4).get_states() == [BANDIT_STATE] == [0]

    def test_actions_per_state(self):
        assert KArmedBandit(k=4).get_actions_per_state() == {0: [0, 1, 2, 3]}

    def test_no_terminal_state(self):
        assert KArmedBandit().get_terminal_states() == []

    def test_never_terminal(self):
        bandit = KArmedBandit(seed=0)
        bandit.reset()
        for _ in range(10):
            bandit.step(0)
            assert bandit.is_current_state_terminal() is False

    def test_current_possible_actions(self):
        assert KArmedBandit(k=3).get_current_possible_actions() == [0, 1, 2]

    def test_is_a_simulator(self):
        assert KArmedBandit().type == EnvironmentType.SIMULATOR


class TestReset:
    def test_returns_and_sets_the_single_state(self):
        bandit = KArmedBandit(seed=0)
        assert bandit.reset() == BANDIT_STATE
        assert bandit.current_state == BANDIT_STATE
        assert bandit.current_timestep == 0

    def test_each_reset_draws_a_new_problem(self):
        bandit = KArmedBandit(seed=0)
        bandit.reset()
        first = bandit.q_star
        bandit.reset()
        assert not np.array_equal(first, bandit.q_star)

    def test_zero_initial_standard_deviation_gives_equal_values(self):
        bandit = KArmedBandit(q_star_initial_mean=1.5, q_star_initial_standard_deviation=0.0)
        bandit.reset()
        assert np.all(bandit.q_star == 1.5)


class TestSeeding:
    def test_same_seed_same_problem_and_rewards(self):
        first, second = KArmedBandit(seed=42), KArmedBandit(seed=42)
        first.reset()
        second.reset()
        assert np.array_equal(first.q_star, second.q_star)
        assert _rewards(first, 2, 20) == _rewards(second, 2, 20)

    def test_different_seeds_differ(self):
        first, second = KArmedBandit(seed=1), KArmedBandit(seed=2)
        first.reset()
        second.reset()
        assert not np.array_equal(first.q_star, second.q_star)


class TestStep:
    def test_timestep_increments(self):
        bandit = KArmedBandit(seed=0)
        bandit.reset()
        bandit.step(0)
        bandit.step(1)
        assert bandit.current_timestep == 2

    def test_next_state_is_the_single_state(self):
        bandit = KArmedBandit(seed=0)
        bandit.reset()
        assert bandit.step(0).next_state == BANDIT_STATE

    def test_zero_reward_standard_deviation_gives_exact_value(self):
        bandit = KArmedBandit(seed=0, reward_standard_deviation=0.0)
        bandit.reset()
        for action in range(bandit.k):
            assert bandit.step(action).reward == pytest.approx(bandit.q_star[action])

    def test_mean_reward_matches_true_value(self):
        bandit = KArmedBandit(seed=0)
        bandit.reset()
        assert np.mean(_rewards(bandit, 4, 20_000)) == pytest.approx(bandit.q_star[4], abs=0.05)

    def test_invalid_action_raises(self):
        bandit = KArmedBandit(k=3, seed=0)
        bandit.reset()
        with pytest.raises(ValueError, match="not an arm"):
            bandit.step(3)
        with pytest.raises(ValueError, match="not an arm"):
            bandit.step(-1)

    def test_step_before_reset_raises(self):
        with pytest.raises(ValueError, match="reset"):
            KArmedBandit().step(0)


class TestRandomWalk:
    def test_stationary_values_do_not_move(self):
        bandit = KArmedBandit(seed=0)
        bandit.reset()
        before = bandit.q_star
        _rewards(bandit, 0, 100)
        assert np.array_equal(before, bandit.q_star)

    def test_walk_moves_every_value(self):
        bandit = KArmedBandit(seed=0, random_walk_standard_deviation=0.01)
        bandit.reset()
        before = bandit.q_star
        _rewards(bandit, 0, 100)
        assert np.all(before != bandit.q_star)

    def test_increment_standard_deviation_matches(self):
        bandit = KArmedBandit(seed=0, k=10, random_walk_standard_deviation=0.5)
        bandit.reset()
        increments = []
        for _ in range(2000):
            before = bandit.q_star
            bandit.step(0)
            increments.append(bandit.q_star - before)
        assert np.std(increments) == pytest.approx(0.5, rel=0.03)


class TestOptimalActionInfo:
    def test_info_type(self):
        bandit = KArmedBandit(seed=0)
        bandit.reset()
        assert isinstance(bandit.step(0).info, OptimalActionInfo)

    def test_flag_true_for_optimal_arm_false_for_worse_arm(self):
        bandit = KArmedBandit(seed=3, reward_standard_deviation=0.0)
        bandit.reset()
        best = bandit.optimal_actions()[0]
        worse = int(np.argmin(bandit.q_star))
        assert bandit.step(best).info.optimal_action is True
        assert bandit.step(worse).info.optimal_action is False

    def test_all_arms_optimal_when_values_start_equal(self):
        bandit = KArmedBandit(k=5, q_star_initial_standard_deviation=0.0)
        bandit.reset()
        assert bandit.optimal_actions() == [0, 1, 2, 3, 4]
        assert bandit.step(2).info.optimal_action is True


class TestQStar:
    def test_returns_a_copy(self):
        bandit = KArmedBandit(seed=0)
        bandit.reset()
        bandit.q_star[0] = 1000.0
        assert bandit.q_star[0] != 1000.0

    def test_shape(self):
        bandit = KArmedBandit(k=7, seed=0)
        bandit.reset()
        assert bandit.q_star.shape == (7,)

    def test_before_reset_raises(self):
        with pytest.raises(ValueError, match="reset"):
            _ = KArmedBandit().q_star


class TestValidation:
    @pytest.mark.parametrize(
        "arguments",
        [
            {"k": 0},
            {"q_star_initial_standard_deviation": -1.0},
            {"reward_standard_deviation": -0.1},
            {"random_walk_standard_deviation": -0.01},
        ],
    )
    def test_invalid_arguments_rejected(self, arguments):
        with pytest.raises(ValidationError):
            KArmedBandit(**arguments)


class TestRender:
    def test_writes_a_file(self, tmp_path):
        bandit = KArmedBandit(seed=0)
        bandit.reset()
        file_path = tmp_path / "bandit.png"
        bandit.render(file_path=file_path)
        assert file_path.exists()

    def test_overlays_estimates(self, tmp_path):
        bandit = KArmedBandit(k=3, seed=0)
        bandit.reset()
        values = ActionStateValues()
        values.init_from_environment(
            bandit,
            Initializer(
                initializer_type=InitializerType.CONSTANT,
                terminal_states_value=None,
                constant_value_non_terminal=0.0,
            ),
        )
        file_path = tmp_path / "bandit_with_values.png"
        bandit.render(values=values, file_path=file_path)
        assert file_path.exists()

    def test_grid_specific_methods_raise(self):
        bandit = KArmedBandit()
        with pytest.raises(NotImplementedError):
            bandit.render_policy(values=ActionStateValues(), options=[])
        with pytest.raises(NotImplementedError):
            bandit.generate_agent_animation_greedy_policy_from_values(
                values=ActionStateValues(), number_episodes=1
            )
