"""Upper-Confidence-Bound action selection (Sutton & Barto, §2.7, equation 2.10)."""

from math import log, sqrt
from typing import TYPE_CHECKING, Generic

from pydantic import Field, PrivateAttr

from my_rl_lib.policies.abstract import Policy, TieBreaking
from my_rl_lib.types import ActionT, StateT
from my_rl_lib.values.abstract import Values

if TYPE_CHECKING:
    from my_rl_lib.environments.abstract import Environment


class UpperConfidenceBound(Policy[StateT, ActionT], Generic[StateT, ActionT]):
    """Upper-Confidence-Bound (UCB) action selection (Sutton & Barto, §2.7, eq. 2.10).

    The policy selects

        A_t = argmax_a [ Q_t(a) + c · sqrt( ln t / N_t(a) ) ],

    where N_t(a) is the number of times action a has been selected before step t.
    Conventions, per state s:

    - N(s, a) counts the calls to `select_action(s)` with ``record=True`` (the default)
      that returned a, since the last `init_from_environment_and_values`, which resets
      every count to 0 (so one instance can be reused across runs).
    - t = Σ_a N(s, a) + 1 is the 1-based index of the step about to be taken. For a
      single-state bandit it is the book's t (and the reference reproduction's
      ``log(time + 1)``).
    - An action with N(s, a) = 0 is "considered to be a maximizing action" (book,
      p. 36): while some actions are untried, only they are maximising, whatever c.
      No infinity is used.

    Maximising actions are found by exact equality of their scores. With
    `TieBreaking.RANDOM` they share probability 1 equally; with `TieBreaking.FIRST` the
    first one (dictionary order) gets probability 1. Every other action gets 0.

    With c = 0, each action is selected once, then the policy is greedy.

    The policy counts its own selections, so it works under any algorithm that selects
    with `select_action` and then refreshes the probabilities with
    `update_probabilities_for_state`. Draws with ``record=False`` are not counted.
    A state with no actions keeps an empty probability dict.

    Attributes:
        c: Degree of exploration c ≥ 0 (the confidence level of eq. 2.10).
        tie_breaking: How maximising actions share the probability.

    Examples:
        >>> policy = UpperConfidenceBound(c=2)
        >>> result = simple_bandit(KArmedBandit(seed=0), num_steps=1000, policy=policy)
        >>> policy.action_counts(0)   # N(a) of each arm after the run
    """

    c: float = Field(default=2.0, ge=0)
    tie_breaking: TieBreaking = TieBreaking.RANDOM

    _action_counts: dict[StateT, dict[ActionT, int]] = PrivateAttr(default_factory=dict)

    def init_from_environment_and_values(
        self,
        environment: "Environment[StateT, ActionT]",
        values: Values[StateT, ActionT],
    ) -> None:
        """Reset every count N(s, a) to 0, then initialise the probabilities.

        Args:
            environment: Provides the states and their actions.
            values: The action values Q(s, a).
        """
        self._action_counts = {
            state: {action: 0 for action in actions}
            for state, actions in environment.get_actions_per_state().items()
        }
        super().init_from_environment_and_values(environment, values)

    def select_action(self, state: StateT, *, record: bool = True) -> ActionT:
        """Draw an action from the current probabilities, then count it if `record`.

        Counting, N(s, a) ← N(s, a) + 1, makes no random draw. The probabilities are not
        refreshed here: call `update_probabilities_for_state` after updating the values.

        Args:
            state: The state in which to select an action.
            record: Whether to count the selection. When False, the action is drawn
                without changing any state of the policy (for evaluation or look-ahead
                draws).

        Returns:
            The selected action.

        Raises:
            ValueError: If the probabilities have not been initialised, the state is
                unknown, or the state has no actions.
        """
        action = super().select_action(state, record=record)
        if record:
            state_counts = self._action_counts.setdefault(state, {})
            state_counts[action] = state_counts.get(action, 0) + 1
        return action

    def action_counts(self, state: StateT) -> dict[ActionT, int]:
        """Return a copy of the counts N(s, a) of a state.

        Args:
            state: The state whose counts are wanted.

        Returns:
            The number of recorded selections of each action of `state` (empty if the
            state is unknown).
        """
        return dict(self._action_counts.get(state, {}))

    def update_probabilities(self, values: Values[StateT, ActionT]) -> None:
        """Update action probabilities for all states using UCB scores.

        States with no actions keep an empty probability dict.

        Args:
            values: The action values Q(s, a).

        Raises:
            ValueError: If the probabilities have not been initialised.
        """
        if self.action_probabilities_per_state is None:
            raise ValueError("Action probabilities have not been initialized.")

        for state in self.action_probabilities_per_state.keys():
            self.update_probabilities_for_state(state, values)

    def update_probabilities_for_state(
        self, state: StateT, values: Values[StateT, ActionT]
    ) -> None:
        """Update action probabilities for a single state using UCB scores.

        A state with no actions is skipped: its probability dict stays empty.

        Args:
            state: The state to update.
            values: The action values Q(s, a).

        Raises:
            ValueError: If the probabilities have not been initialised or the state is
                unknown.
        """
        if self.action_probabilities_per_state is None:
            raise ValueError("Action probabilities have not been initialized.")

        if state not in self.action_probabilities_per_state:
            raise ValueError(f"State {state} not found in action probabilities.")

        state_actions = self.action_probabilities_per_state[state]
        if not state_actions:
            return

        maximising_actions = self._get_maximising_actions(state, list(state_actions), values)
        if self.tie_breaking == TieBreaking.FIRST:
            maximising_actions = maximising_actions[:1]

        maximising_probability = 1.0 / len(maximising_actions)
        for action in state_actions:
            state_actions[action] = maximising_probability if action in maximising_actions else 0.0

    def _get_maximising_actions(
        self, state: StateT, actions: list[ActionT], values: Values[StateT, ActionT]
    ) -> list[ActionT]:
        """Return the actions maximising eq. 2.10, in dictionary order.

        Untried actions (N = 0) are the maximising ones when there are any.
        """
        state_counts = self._action_counts.get(state, {})
        counts = {action: state_counts.get(action, 0) for action in actions}

        untried_actions = [action for action in actions if counts[action] == 0]
        if untried_actions:
            return untried_actions

        step_index = sum(counts.values()) + 1  # t, 1-based
        log_step_index = log(step_index)
        scores = {
            action: values.get_value((state, action))
            + self.c * sqrt(log_step_index / counts[action])
            for action in actions
        }
        max_score = max(scores.values())
        return [action for action in actions if scores[action] == max_score]
