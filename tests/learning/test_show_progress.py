"""Every learning algorithm accepts show_progress=False and then prints no progress bar."""

from unittest.mock import patch

import pytest

from my_rl_lib.learning.off_policy.double_q_learning import double_q_learning
from my_rl_lib.learning.off_policy.n_step_q_alpha import n_step_q_alpha
from my_rl_lib.learning.off_policy.n_step_sarsa_off_policy import n_step_sarsa_off_policy
from my_rl_lib.learning.off_policy.n_step_tree_backup import n_step_tree_backup
from my_rl_lib.learning.off_policy.q_learning import q_learning
from my_rl_lib.learning.on_policy.expected_sarsa import expected_sarsa
from my_rl_lib.learning.on_policy.n_step_sarsa import n_step_sarsa
from my_rl_lib.learning.on_policy.sarsa import sarsa
from my_rl_lib.policies.abstract import TieBreaking
from my_rl_lib.policies.epsilon_greedy import EpsilonGreedy
from my_rl_lib.values.action_state import ActionStateValues


def _behavior_policy(environment, initializer):
    values = ActionStateValues()
    values.init_from_environment(environment, initializer)
    policy = EpsilonGreedy(epsilon=0.0, tie_breaking=TieBreaking.FIRST)
    policy.init_from_environment_and_values(environment, values)
    return policy


def _run(name, environment, initializer, show_progress):
    common = dict(
        num_episodes=2, alpha=0.5, gamma=1.0, initializer=initializer, show_progress=show_progress
    )
    if name == "sarsa":
        return sarsa(environment, epsilon=0.1, **common)
    if name == "expected_sarsa":
        return expected_sarsa(environment, epsilon=0.1, **common)
    if name == "n_step_sarsa":
        return n_step_sarsa(environment, n=2, epsilon=0.1, **common)
    if name == "q_learning":
        return q_learning(environment, epsilon=0.1, **common)
    if name == "double_q_learning":
        return double_q_learning(environment, epsilon=0.1, **common)
    behavior_policy = _behavior_policy(environment, initializer)
    if name == "n_step_sarsa_off_policy":
        # the mock environment's one-step episodes are too short for the importance-sampling
        # helper, so it is patched as in test_n_step_sarsa_off_policy.py
        with patch(
            "my_rl_lib.learning.off_policy.n_step_sarsa_off_policy"
            ".compute_importance_sampling_ratio_circular_buffer",
            return_value=1.0,
        ):
            return n_step_sarsa_off_policy(
                environment, behavior_policy=behavior_policy, n=1, **common
            )
    if name == "n_step_tree_backup":
        return n_step_tree_backup(environment, behavior_policy=behavior_policy, n=1, **common)
    if name == "n_step_q_alpha":
        return n_step_q_alpha(environment, behavior_policy=behavior_policy, n=1, **common)
    raise AssertionError(name)


ALGORITHMS = [
    "sarsa",
    "expected_sarsa",
    "n_step_sarsa",
    "q_learning",
    "double_q_learning",
    "n_step_sarsa_off_policy",
    "n_step_tree_backup",
    "n_step_q_alpha",
]


@pytest.mark.parametrize("name", ALGORITHMS)
def test_show_progress_false_writes_nothing(name, make_simple_env, basic_initializer, capsys):
    _run(name, make_simple_env(), basic_initializer, show_progress=False)
    assert capsys.readouterr().err == ""


@pytest.mark.parametrize("name", ALGORITHMS)
def test_show_progress_default_writes_a_progress_bar(
    name, make_simple_env, basic_initializer, capsys
):
    _run(name, make_simple_env(), basic_initializer, show_progress=True)
    assert capsys.readouterr().err != ""
