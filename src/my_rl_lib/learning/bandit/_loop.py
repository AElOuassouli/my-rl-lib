"""The step loop shared by the bandit algorithms (Sutton & Barto, chapter 2).

Private: each bandit algorithm keeps its own action selection and update rule, written
as in the book, and hands them to `run_bandit_steps`, which owns what they share (the
continuing-task guards, the progress bar and the per-step metrics).
"""

from collections.abc import Callable

from tqdm.auto import trange

from my_rl_lib.environments.abstract import Environment, StepResult
from my_rl_lib.environments.info import OptimalActionInfo
from my_rl_lib.metrics.collector import MetricsCollector
from my_rl_lib.metrics.metric_type import MetricType
from my_rl_lib.types import ActionT, StateT


def run_bandit_steps(
    environment: Environment[StateT, ActionT],
    num_steps: int,
    bandit_step: Callable[[StateT], StepResult[StateT]],
    algorithm_name: str,
    progress_description: str,
    metrics_collector: MetricsCollector | None,
    show_progress: bool,
) -> None:
    """Run `num_steps` steps of a bandit algorithm on a continuing environment.

    Before each step, the environment must not be in a terminal state and its current
    state must not be ``None``. The algorithm's `bandit_step` then selects an action in
    that state, steps the environment, updates its estimates from the reward, and returns
    the step result. When a `metrics_collector` is given, each step records
    ``MetricType.STEP_REWARD`` and, if the environment reports `OptimalActionInfo`,
    ``MetricType.OPTIMAL_ACTION`` (1.0 or 0.0), with ``collector.on_step``.

    The environment must already be reset; this loop draws no random numbers itself.

    Args:
        environment: The never-terminating environment the algorithm acts on.
        num_steps: Number of steps (actions) to run.
        bandit_step: One step of the algorithm: given the current state, select an
            action, call ``environment.step``, update, and return the `StepResult`.
        algorithm_name: The algorithm's name, used in the error messages.
        progress_description: Label of the progress bar.
        metrics_collector: Optional collector for per-step metrics.
        show_progress: Whether to display a progress bar.

    Raises:
        ValueError: If the environment reaches a terminal state or its current state is
            ``None``.
    """
    for step in trange(
        num_steps, desc=progress_description, unit="step", disable=not show_progress
    ):
        if environment.is_current_state_terminal():
            raise ValueError(
                f"{algorithm_name} only supports continuing (never-terminating) environments."
            )
        state = environment.current_state
        if state is None:
            raise ValueError("Environment state is None after reset/step.")

        step_result = bandit_step(state)

        if metrics_collector is not None:
            step_metrics = {MetricType.STEP_REWARD.value: step_result.reward}
            if isinstance(step_result.info, OptimalActionInfo):
                step_metrics[MetricType.OPTIMAL_ACTION.value] = float(
                    step_result.info.optimal_action
                )
            metrics_collector.on_step(episode=0, step=step, **step_metrics)
