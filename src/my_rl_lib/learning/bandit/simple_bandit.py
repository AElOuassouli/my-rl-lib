"""The simple bandit algorithm (Sutton & Barto, p. 32)."""

from my_rl_lib.environments.abstract import Environment, StepResult
from my_rl_lib.learning.bandit._loop import run_bandit_steps
from my_rl_lib.learning.result import LearningResult
from my_rl_lib.learning.step_size import SampleAverageStepSize, StepSize
from my_rl_lib.metrics.collector import MetricsCollector
from my_rl_lib.policies.abstract import Policy
from my_rl_lib.policies.epsilon_greedy import EpsilonGreedy
from my_rl_lib.types import ActionT, StateT
from my_rl_lib.values.action_state import ActionStateValues
from my_rl_lib.values.initializer import Initializer, InitializerType


def simple_bandit(
    environment: Environment[StateT, ActionT],
    num_steps: int,
    epsilon: float | None = None,
    step_size: StepSize[tuple[StateT, ActionT]] | None = None,
    initializer: Initializer | None = None,
    metrics_collector: MetricsCollector | None = None,
    show_progress: bool = True,
    policy: Policy[StateT, ActionT] | None = None,
) -> LearningResult[StateT, ActionT]:
    """A simple bandit algorithm (Sutton & Barto, p. 32), generalised to any step size and policy.

    At each step: select an action with the policy (ε-greedy with ties broken randomly
    when `epsilon` is given, or the `policy` passed, e.g. `UpperConfidenceBound` of
    §2.7, which counts its own selections), observe the reward R, and move the estimate towards it,

        Q(S, A) ← Q(S, A) + α · [R − Q(S, A)],

    where α comes from `step_size`. There is no bootstrapping: the target is R. With
    `SampleAverageStepSize` (the default) and `epsilon` this is exactly the box on p. 32;
    with `ConstantStepSize` it is the exponential recency-weighted average of §2.5.
    The policy's probabilities for the state are then updated from the new estimates.

    The algorithm suits a single-state bandit, such as `KArmedBandit`, or an
    associative-search (contextual) task whose states do not depend on the actions
    (§2.9); the environment must never terminate (a continuing task). The state is read
    from the environment, so a single-state bandit stores Q(a) as Q(0, a).

    When a `metrics_collector` is given, each step records ``MetricType.STEP_REWARD``
    and, if the environment reports `OptimalActionInfo`, ``MetricType.OPTIMAL_ACTION``
    (1.0 or 0.0), with ``collector.on_step``. Read them back with
    ``collector.get_series``; to average over runs, call ``collector.start_run()`` before
    each run.

    Args:
        environment: A never-terminating environment (single-state, or with states that
            do not depend on the actions). It is reset at the start.
        num_steps: Number of steps (actions) to run.
        epsilon: Exploration probability ε, in [0, 1], of the ε-greedy policy built by
            the algorithm. Give either `epsilon` or `policy`, not both.
        step_size: Step-size schedule, keyed by ``(state, action)``. It is reset at the
            start, so one instance can be reused across runs. ``None`` (default) uses
            `SampleAverageStepSize` (α = 1/n).
        initializer: How to set the initial estimates Q_1. ``None`` (default) sets them
            to 0, as in the book; use a constant of 5.0 for optimistic initial values (§2.6).
        metrics_collector: Optional collector for per-step metrics.
        show_progress: Whether to display a progress bar.
        policy: The action-selection policy, e.g. ``UpperConfidenceBound(c=2)``. It is
            initialised from the environment and the initial values at the start (which
            resets its counts, if any), so one instance can be reused across runs. Give
            either `epsilon` or `policy`, not both.

    Returns:
        The learned action values and the final policy (the `policy` instance given, or
        the ε-greedy policy built from `epsilon`).

    Raises:
        ValueError: If `num_steps` is not positive, both or neither of `epsilon` and
            `policy` are given, `epsilon` is not in [0, 1], or the environment reaches a
            terminal state.

    Examples:
        >>> collector = MetricsCollector(track=[MetricType.STEP_REWARD, MetricType.OPTIMAL_ACTION])
        >>> result = simple_bandit(
        ...     KArmedBandit(seed=0), num_steps=1000, epsilon=0.1,
        ...     step_size=SampleAverageStepSize(), metrics_collector=collector,
        ... )
        >>> result.values.get_value((0, 3))   # estimate of arm 3
        >>> plot_metrics({"ε = 0.1": collector}, keys=[MetricType.STEP_REWARD])
        >>> ucb_policy: UpperConfidenceBound[int, int] = UpperConfidenceBound(c=2)
        >>> ucb = simple_bandit(KArmedBandit(seed=0), num_steps=1000,
        ...                     policy=ucb_policy)   # sample averages
        >>> ucb_policy.action_counts(0)   # N(a) of each arm
    """
    if num_steps <= 0:
        raise ValueError("num_steps must be a positive integer.")
    if epsilon is not None and policy is not None:
        raise ValueError("Give exactly one of epsilon and policy, not both.")
    if policy is None:
        if epsilon is None:
            raise ValueError("Give exactly one of epsilon and policy (neither was given).")
        if not 0 <= epsilon <= 1:
            raise ValueError("epsilon must be in the range [0, 1].")
        policy = EpsilonGreedy(epsilon=epsilon)

    if step_size is None:
        step_size = SampleAverageStepSize()

    if initializer is None:
        initializer = Initializer(
            initializer_type=InitializerType.CONSTANT,
            terminal_states_value=None,
            constant_value_non_terminal=0.0,
        )

    environment.reset()
    step_size.reset()

    values: ActionStateValues[StateT, ActionT] = ActionStateValues()
    values.init_from_environment(environment, initializer)

    policy.init_from_environment_and_values(environment, values)

    def bandit_step(state: StateT) -> StepResult[StateT]:
        action = policy.select_action(state)
        step_result = environment.step(action)

        # NewEstimate ← OldEstimate + StepSize [Target − OldEstimate], with Target = R
        estimate = values.get_value((state, action))
        alpha = step_size.next((state, action))
        values.set_value((state, action), estimate + alpha * (step_result.reward - estimate))
        policy.update_probabilities_for_state(state, values)
        return step_result

    run_bandit_steps(
        environment,
        num_steps,
        bandit_step,
        algorithm_name="simple_bandit",
        progress_description="Bandit",
        metrics_collector=metrics_collector,
        show_progress=show_progress,
    )

    return LearningResult(values=values, policy=policy)
