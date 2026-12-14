"""The k-armed bandit testbed of Sutton & Barto, chapter 2.

A k-armed bandit is an ordinary `Environment` with a single state (`BANDIT_STATE`),
``k`` actions (the arms) and no terminal state: a continuing task. This lets bandit
algorithms reuse `ActionStateValues`, `Initializer` and the greedy policies unchanged,
storing the estimate Q(a) as Q(`BANDIT_STATE`, a).

Examples:
    >>> bandit = KArmedBandit(k=10, seed=0)                  # stationary testbed (§2.3)
    >>> bandit.reset()
    0
    >>> step_result = bandit.step(3)
    >>> step_result.reward, step_result.info.optimal_action
    >>> nonstationary = KArmedBandit(                      # Exercise 2.5
    ...     q_star_initial_standard_deviation=0.0, random_walk_standard_deviation=0.01
    ... )
"""

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from pydantic import NonNegativeFloat, PositiveInt, PrivateAttr

from my_rl_lib.environments.abstract import (
    Environment,
    EnvironmentType,
    RenderMode,
    RenderPolicyOptions,
    StepResult,
)
from my_rl_lib.environments.info import OptimalActionInfo
from my_rl_lib.values.abstract import Values

BANDIT_STATE: int = 0
"""The single state of a k-armed bandit."""

# Parametrised once: building ``StepResult[int, OptimalActionInfo]`` on every step is slow.
_BanditStepResult = StepResult[int, OptimalActionInfo]

# Number of reward samples drawn per arm to draw the violins of `KArmedBandit.render`.
_RENDER_SAMPLES_PER_ARM = 2000


class KArmedBandit(Environment[int, int, OptimalActionInfo]):
    """k-armed bandit testbed (§2.3), with an optional random walk on q* (§2.5, Exercise 2.5).

    At every `reset` a new bandit problem is drawn: each true action value q*(a) is
    sampled from N(``q_star_initial_mean``, ``q_star_initial_standard_deviation``²).
    Selecting arm a gives a reward drawn from N(q*(a), ``reward_standard_deviation``²).
    If ``random_walk_standard_deviation`` is positive, after each step an independent
    N(0, ``random_walk_standard_deviation``²) increment is added to every q*(a), which
    makes the problem nonstationary.

    Each step reports `OptimalActionInfo`: whether the arm pulled was optimal for the q*
    in effect when it was pulled (before the random walk moves q*).

    Attributes:
        type: Always `EnvironmentType.SIMULATOR`.
        k: Number of arms.
        q_star_initial_mean: Mean of the distribution q*(a) is drawn from at reset.
        q_star_initial_standard_deviation: Its standard deviation. ``0.0`` makes every
            q*(a) start equal to the mean (Exercise 2.5).
        reward_standard_deviation: Standard deviation of the reward around q*(a).
        random_walk_standard_deviation: Standard deviation of the per-step increment of
            every q*(a). ``0.0`` (default) is stationary; Exercise 2.5 uses ``0.01``.
        seed: Seed of the environment's private random generator. Successive resets
            draw new problems from the same generator, so a seeded bandit gives a
            reproducible sequence of problems and rewards.
    """

    type: EnvironmentType = EnvironmentType.SIMULATOR
    k: PositiveInt = 10
    q_star_initial_mean: float = 0.0
    q_star_initial_standard_deviation: NonNegativeFloat = 1.0
    reward_standard_deviation: NonNegativeFloat = 1.0
    random_walk_standard_deviation: NonNegativeFloat = 0.0
    seed: int | None = None

    _random_generator: np.random.Generator = PrivateAttr()
    _q_star: np.ndarray | None = PrivateAttr(default=None)

    def model_post_init(self, context: Any, /) -> None:
        """Create the private random generator from `seed`."""
        self._random_generator = np.random.default_rng(self.seed)

    #######
    # Environment information getters
    def get_states(self) -> list[int]:
        """Get the single state of the bandit: ``[BANDIT_STATE]``."""
        return [BANDIT_STATE]

    def get_actions_per_state(self) -> dict[int, list[int]]:
        """Get the arms, ``0`` to ``k - 1``, available in the single state."""
        return {BANDIT_STATE: list(range(self.k))}

    def get_terminal_states(self) -> list[int]:
        """Get the terminal states: none, a bandit is a continuing task."""
        return []

    #######
    def reset(self) -> int:
        """Draw a new bandit problem (new q*) and return the single state.

        Returns:
            `BANDIT_STATE`.
        """
        self._q_star = self._random_generator.normal(
            self.q_star_initial_mean, self.q_star_initial_standard_deviation, size=self.k
        )
        self.current_state = BANDIT_STATE
        self.current_timestep = 0
        return BANDIT_STATE

    def get_current_possible_actions(self) -> list[int]:
        """Get the arms, ``0`` to ``k - 1``."""
        return list(range(self.k))

    def is_current_state_terminal(self) -> bool:
        """Return ``False``: a bandit never terminates."""
        return False

    def step(self, action: int) -> StepResult[int, OptimalActionInfo]:
        """Pull an arm.

        The reward and the "optimal action" flag use q* at time t; the random walk then
        produces q* at time t + 1.

        Args:
            action: The arm to pull, in ``range(k)``.

        Returns:
            The next state (always `BANDIT_STATE`), the reward and `OptimalActionInfo`.

        Raises:
            ValueError: If the action is not an arm, or `reset` was never called.
        """
        # Private attributes are read once: pydantic's attribute lookup for them is slow,
        # and this method runs millions of times in a testbed experiment.
        q_star = self._require_q_star()
        random_generator = self._random_generator
        k = self.k
        if action not in range(k):
            raise ValueError(f"Action {action} is not an arm: expected an int in [0, {k}).")

        optimal = bool(q_star[action] == q_star.max())
        reward = float(random_generator.normal(q_star[action], self.reward_standard_deviation))

        if self.random_walk_standard_deviation > 0:
            q_star += random_generator.normal(0.0, self.random_walk_standard_deviation, size=k)

        self.current_timestep = (self.current_timestep or 0) + 1
        return _BanditStepResult(
            next_state=BANDIT_STATE,
            reward=reward,
            info=OptimalActionInfo(optimal_action=optimal),
        )

    @property
    def q_star(self) -> np.ndarray:
        """A copy of the current true action values q*(a), shape ``(k,)``.

        Raises:
            ValueError: If `reset` was never called.
        """
        return self._require_q_star().copy()

    def optimal_actions(self) -> list[int]:
        """The arms whose true value is currently maximal (several in case of ties).

        Raises:
            ValueError: If `reset` was never called.
        """
        q_star = self._require_q_star()
        return [int(action) for action in np.flatnonzero(q_star == q_star.max())]

    def render(
        self,
        mode: RenderMode = RenderMode.HUMAN,
        values: Values[int, int] | None = None,
        file_path: str | Path | None = None,
    ) -> None:
        """Plot the reward distribution of each arm, like Figure 2.1.

        Draws one violin per arm, sampled from N(q*(a), ``reward_standard_deviation``²),
        with q*(a) marked. If `values` is given, the estimates Q(`BANDIT_STATE`, a) are
        overlaid.

        Args:
            mode: Render mode (only `RenderMode.HUMAN`).
            values: Optional action-value estimates to overlay.
            file_path: Where to save the figure. If ``None``, the figure is shown.

        Raises:
            ValueError: If `reset` was never called.
        """
        q_star = self._require_q_star()
        arms = np.arange(self.k)
        samples = self._random_generator.normal(
            q_star[:, None], self.reward_standard_deviation, size=(self.k, _RENDER_SAMPLES_PER_ARM)
        )

        figure, axis = plt.subplots(figsize=(max(6, self.k * 0.8), 5))
        if self.reward_standard_deviation > 0:
            axis.violinplot(list(samples), positions=arms, showextrema=False)
        axis.scatter(arms, q_star, color="black", marker="_", s=400, label="q*(a)", zorder=3)
        if values is not None:
            estimates = [values.get_value((BANDIT_STATE, int(arm))) for arm in arms]
            axis.scatter(arms, estimates, color="tab:red", marker="o", label="Q(a)", zorder=4)
        axis.axhline(0.0, color="grey", linestyle="--", linewidth=0.8)
        axis.set_xticks(arms)
        axis.set_xticklabels([str(arm + 1) for arm in arms])
        axis.set_xlabel("Action")
        axis.set_ylabel("Reward distribution")
        axis.legend(loc="upper right")
        figure.tight_layout()

        if file_path is not None:
            figure.savefig(file_path)
            plt.close(figure)
        else:
            plt.show()

    def render_policy(
        self,
        values: Values[int, int],
        options: list[RenderPolicyOptions],
        file_path: str | None = None,
    ) -> None:
        """Not available: policy rendering is grid-specific."""
        raise NotImplementedError("render_policy is grid-specific; not meaningful for a bandit.")

    def generate_agent_animation_greedy_policy_from_values(
        self,
        values: Values[int, int],
        number_episodes: int,
        fps: int = 10,
        file_path: str | None = None,
    ) -> None:
        """Not available: agent animations are grid-specific."""
        raise NotImplementedError(
            "generate_agent_animation_greedy_policy_from_values is grid-specific; "
            "not meaningful for a bandit."
        )

    def _require_q_star(self) -> np.ndarray:
        if self._q_star is None:
            raise ValueError("The bandit has no problem yet: call reset() before using it.")
        return self._q_star
