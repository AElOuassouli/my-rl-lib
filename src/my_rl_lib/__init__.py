"""my-rl-lib: a modular reinforcement learning library."""

from my_rl_lib.environments.info import OptimalActionInfo, StepInfo
from my_rl_lib.environments.k_armed_bandit import KArmedBandit
from my_rl_lib.environments.windy_grid_world import WindyGridWorld
from my_rl_lib.learning.bandit.gradient_bandit import gradient_bandit
from my_rl_lib.learning.bandit.simple_bandit import simple_bandit
from my_rl_lib.learning.off_policy.double_q_learning import double_q_learning
from my_rl_lib.learning.off_policy.n_step_sarsa_off_policy import n_step_sarsa_off_policy
from my_rl_lib.learning.off_policy.q_learning import q_learning
from my_rl_lib.learning.on_policy.expected_sarsa import expected_sarsa
from my_rl_lib.learning.on_policy.n_step_sarsa import n_step_sarsa
from my_rl_lib.learning.on_policy.sarsa import sarsa
from my_rl_lib.learning.result import DoubleQLearningResult, GradientBanditResult, LearningResult
from my_rl_lib.learning.step_size import ConstantStepSize, SampleAverageStepSize, StepSize
from my_rl_lib.metrics.collector import MetricsCollector
from my_rl_lib.metrics.metric_type import MetricType
from my_rl_lib.metrics.plots import plot_metrics
from my_rl_lib.metrics.series import MetricSeries
from my_rl_lib.policies.abstract import TieBreaking
from my_rl_lib.policies.epsilon_greedy import EpsilonGreedy
from my_rl_lib.policies.greedy import Greedy
from my_rl_lib.policies.softmax import Softmax
from my_rl_lib.policies.upper_confidence_bound import UpperConfidenceBound
from my_rl_lib.values.action_state import ActionStateValues
from my_rl_lib.values.initializer import Initializer, InitializerType

__all__ = [
    # Environments
    "WindyGridWorld",
    "KArmedBandit",
    "StepInfo",
    "OptimalActionInfo",
    # Algorithms
    "simple_bandit",
    "gradient_bandit",
    "sarsa",
    "expected_sarsa",
    "n_step_sarsa",
    "q_learning",
    "double_q_learning",
    "n_step_sarsa_off_policy",
    # Step sizes
    "StepSize",
    "ConstantStepSize",
    "SampleAverageStepSize",
    # Policies
    "EpsilonGreedy",
    "Greedy",
    "Softmax",
    "UpperConfidenceBound",
    "TieBreaking",
    # Metrics and learning curves
    "MetricsCollector",
    "MetricType",
    "MetricSeries",
    "plot_metrics",
    # Results
    "LearningResult",
    "DoubleQLearningResult",
    "GradientBanditResult",
    # Values
    "ActionStateValues",
    "Initializer",
    "InitializerType",
]
