from typing import Generic

from my_rl_lib.policies.abstract import Policy, TieBreaking, get_greedy_actions
from my_rl_lib.types import ActionT, StateT
from my_rl_lib.values.abstract import Values


class Greedy(Policy[StateT, ActionT], Generic[StateT, ActionT]):
    """Greedy policy for reinforcement learning.

    Every greedy action of a state gets probability ``1 / |greedy actions|``, every other
    action gets 0.

    Attributes:
        tie_breaking: How actions sharing the maximal value are treated. With
            `TieBreaking.RANDOM` (default) the probability is split equally among them;
            with `TieBreaking.FIRST` the first maximal action gets probability 1.

    Examples:
        >>> policy = Greedy()  # ties broken randomly
        >>> legacy_policy = Greedy(tie_breaking=TieBreaking.FIRST)
    """

    tie_breaking: TieBreaking = TieBreaking.RANDOM

    def update_probabilities(self, values: Values[StateT, ActionT]) -> None:
        """Update action probabilities for all states using greedy strategy.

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
        """Update action probabilities for a single state using greedy strategy.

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
        greedy_probability = 1.0 / len(greedy_actions)

        for action in state_actions:
            state_actions[action] = greedy_probability if action in greedy_actions else 0.0
