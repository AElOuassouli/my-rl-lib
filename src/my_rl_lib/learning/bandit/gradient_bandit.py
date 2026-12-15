"""The gradient bandit algorithm (Sutton & Barto, §2.8)."""

from tqdm.auto import trange

from my_rl_lib.environments.abstract import Environment
from my_rl_lib.environments.info import OptimalActionInfo
from my_rl_lib.learning.result import GradientBanditResult
from my_rl_lib.learning.step_size import ConstantStepSize, SampleAverageStepSize, StepSize
from my_rl_lib.metrics.collector import MetricsCollector
from my_rl_lib.metrics.metric_type import MetricType
from my_rl_lib.policies.softmax import Softmax
from my_rl_lib.types import ActionT, StateT
from my_rl_lib.values.action_state import ActionStateValues
from my_rl_lib.values.initializer import Initializer, InitializerType


def gradient_bandit(
    environment: Environment[StateT, ActionT],
    num_steps: int,
    alpha: float = 0.1,
    baseline: bool = True,
    baseline_step_size: StepSize[StateT] | None = None,
    metrics_collector: MetricsCollector | None = None,
    show_progress: bool = True,
) -> GradientBanditResult[StateT, ActionT]:
    """The gradient bandit algorithm (Sutton & Barto, §2.8, eqs. 2.11 and 2.12).

    The algorithm learns a numerical preference H(a) for each action (0 at the start)
    and acts with their soft-max (eq. 2.11, a `Softmax` policy with τ = 1),

        π_t(a) = exp(H_t(a)) / Σ_b exp(H_t(b)).

    At each step it draws A from π_t, observes the reward R, and moves every preference
    by stochastic gradient ascent on the expected reward (eq. 2.12),

        H(a) ← H(a) + α · (R − R̄) · (𝟙[a = A] − π_t(a)),

    where π_t is the distribution A was drawn from (read before the update) and R̄ is the
    reward baseline. Since Σ_a (𝟙[a = A] − π_t(a)) = 0, the preferences always sum to 0.

    **Baseline convention**: R̄ is the average of the rewards *including the current
    one*. It is updated first, R̄ ← R̄ + β · (R − R̄), with β from `baseline_step_size`
    (sample averages, β = 1/n, by default), and the preferences are then updated with
    the new R̄. This follows the corrected edition of the book and ShangtongZhang's
    reference reproduction (earlier printings say "not including"). With sample
    averages the first step has R − R̄ = 0, so it leaves H unchanged. With
    ``baseline=False``, R̄ stays 0.

    **Effective step size**: since R_t − R̄_t = (1 − β_t) · (R_t − R̄_{t−1}), this update
    equals the one with the baseline *excluding* R_t and a step α · (1 − β_t). With
    `SampleAverageStepSize` the effective step is α · (1 − 1/t): 0 at t = 1, α/2 at
    t = 2, and so on towards α. With a constant β, the α of an α sweep (Figure 2.6) is
    effectively α · (1 − β), and R̄ keeps an initial bias towards 0 (§2.6). The
    unbiasedness argument of §2.8 holds up to this scale, which is deterministic since
    β_t depends only on the history. A constant β = 1 would make R − R̄ = 0 at every
    step, so it is rejected.

    The algorithm suits a single-state bandit, such as `KArmedBandit`, or an
    associative-search (contextual) task whose states do not depend on the actions
    (§2.9); the environment must never terminate (a continuing task). The state is read
    from the environment: preferences are stored as H(s, a) and R̄ is kept per state,
    so a single-state bandit stores H(a) as H(0, a). Figure 2.5 uses
    ``KArmedBandit(q_star_initial_mean=4.0)``, where the baseline matters most, with
    α = 0.1 or 0.4, with and without the baseline.

    When a `metrics_collector` is given, each step records ``MetricType.STEP_REWARD``
    and, if the environment reports `OptimalActionInfo`, ``MetricType.OPTIMAL_ACTION``
    (1.0 or 0.0), with ``collector.on_step``. To average over runs, call
    ``collector.start_run()`` before each run. Action selection draws from the `random`
    module only (no other random draws): seed it and the environment for a reproducible
    run.

    Args:
        environment: A never-terminating environment (single-state, or with states that
            do not depend on the actions). It is reset at the start.
        num_steps: Number of steps (actions) to run.
        alpha: Step size α > 0 of the preference update. A plain float rather than a
            `StepSize`, because the book also uses α > 1 (Figure 2.6).
        baseline: Whether to subtract the reward baseline R̄. Without it, R̄ = 0.
        baseline_step_size: Step-size schedule β of the baseline, keyed by the state. It
            is reset at the start, so one instance can be reused across runs. ``None``
            (default) uses `SampleAverageStepSize` (β = 1/n). Only allowed with
            ``baseline=True``.
        metrics_collector: Optional collector for per-step metrics.
        show_progress: Whether to display a progress bar.

    Returns:
        The final preferences, the soft-max policy over them, and the final baseline per
        state (0.0 everywhere when ``baseline=False``).

    Raises:
        ValueError: If `num_steps` or `alpha` is not positive, `baseline_step_size` is
            given with ``baseline=False``, `baseline_step_size` is a `ConstantStepSize`
            with β = 1 (the preferences would never change), or the environment reaches
            a terminal state.

    Examples:
        >>> collector = MetricsCollector(track=[MetricType.OPTIMAL_ACTION])
        >>> result = gradient_bandit(
        ...     KArmedBandit(seed=0, q_star_initial_mean=4.0), num_steps=1000,
        ...     alpha=0.1, metrics_collector=collector,
        ... )
        >>> result.policy.get_actions_probabilities_given_state(0)   # π(a) of each arm
        >>> result.preferences.get_value((0, 3))   # H(3), not an action value
        >>> result.baseline[0]   # R̄, the average reward
    """
    if num_steps <= 0:
        raise ValueError("num_steps must be a positive integer.")
    if alpha <= 0:
        raise ValueError("alpha must be positive.")
    if baseline_step_size is not None and not baseline:
        raise ValueError("baseline_step_size cannot be given with baseline=False.")
    if isinstance(baseline_step_size, ConstantStepSize) and baseline_step_size.alpha == 1:
        raise ValueError(
            "baseline_step_size cannot be a ConstantStepSize with alpha=1: R̄ would equal "
            "each reward, so R − R̄ = 0 and the preferences would never change."
        )

    if baseline and baseline_step_size is None:
        baseline_step_size = SampleAverageStepSize()

    initializer = Initializer(
        initializer_type=InitializerType.CONSTANT,
        terminal_states_value=None,
        constant_value_non_terminal=0.0,
    )

    environment.reset()
    if baseline_step_size is not None:
        baseline_step_size.reset()

    preferences: ActionStateValues[StateT, ActionT] = ActionStateValues()
    preferences.init_from_environment(environment, initializer)

    policy: Softmax[StateT, ActionT] = Softmax()
    policy.init_from_environment_and_values(environment, preferences)

    average_rewards: dict[StateT, float] = {state: 0.0 for state in environment.get_states()}

    for step in trange(num_steps, desc="Gradient bandit", unit="step", disable=not show_progress):
        if environment.is_current_state_terminal():
            raise ValueError(
                "gradient_bandit only supports continuing (never-terminating) environments."
            )
        state = environment.current_state
        if state is None:
            raise ValueError("Environment state is None after reset/step.")

        # π_t, copied before the update changes the policy's probabilities
        probabilities = dict(policy.get_actions_probabilities_given_state(state))
        action = policy.select_action(state)
        step_result = environment.step(action)
        reward = step_result.reward

        # R̄ includes the current reward: update it before the preferences
        average_reward = average_rewards.get(state, 0.0)
        if baseline_step_size is not None:
            beta = baseline_step_size.next(state)
            average_reward += beta * (reward - average_reward)
        average_rewards[state] = average_reward

        # Eq. 2.12: H(a) ← H(a) + α (R − R̄) (𝟙[a = A] − π_t(a)), for every action a
        advantage = reward - average_reward  # a one-sample estimate of the advantage
        for other_action, probability in probabilities.items():
            indicator = 1.0 if other_action == action else 0.0
            preference = preferences.get_value((state, other_action))
            preferences.set_value(
                (state, other_action),
                preference + alpha * advantage * (indicator - probability),
            )
        policy.update_probabilities_for_state(state, preferences)

        if metrics_collector is not None:
            step_metrics = {MetricType.STEP_REWARD.value: reward}
            if isinstance(step_result.info, OptimalActionInfo):
                step_metrics[MetricType.OPTIMAL_ACTION.value] = float(
                    step_result.info.optimal_action
                )
            metrics_collector.on_step(episode=0, step=step, **step_metrics)

    return GradientBanditResult(preferences=preferences, policy=policy, baseline=average_rewards)
