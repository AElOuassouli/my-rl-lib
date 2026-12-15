from typing import Generic

from my_rl_lib.policies.abstract import Policy, TieBreaking, get_greedy_actions
from my_rl_lib.types import ActionT, StateT
from my_rl_lib.values.abstract import Values


class EpsilonGreedy(Policy[StateT, ActionT], Generic[StateT, ActionT]):
    """Epsilon-greedy policy for reinforcement learning.

    Every action gets ``epsilon / |A|``; each greedy action additionally gets
    ``(1 - epsilon) / |greedy actions|``.

    Attributes:
        epsilon: Exploration probability, in [0, 1].
        tie_breaking: How actions sharing the maximal value are treated. With
            `TieBreaking.RANDOM` (default) the greedy probability is split equally among
            them, as in Sutton & Barto (p. 27, p. 32); with `TieBreaking.FIRST` the first
            maximal action gets all of it.

    Examples:
        >>> policy = EpsilonGreedy(epsilon=0.1)
        >>> legacy_policy = EpsilonGreedy(epsilon=0.1, tie_breaking=TieBreaking.FIRST)
    """

    # specific to epsilon-greedy
    epsilon: float = 0.1
    tie_breaking: TieBreaking = TieBreaking.RANDOM

    def update_probabilities(self, values: Values[StateT, ActionT]) -> None:
        """Update action probabilities for all states using epsilon-greedy strategy.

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
        """Update action probabilities for a single state using epsilon-greedy strategy.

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

        greedy_actions = get_greedy_actions(values, state, self.tie_breaking)
        exploration_probability = self.epsilon / len(state_actions)
        greedy_probability = (1 - self.epsilon) / len(greedy_actions)

        for action in state_actions:
            if action in greedy_actions:
                state_actions[action] = exploration_probability + greedy_probability
            else:
                state_actions[action] = exploration_probability
