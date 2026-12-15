"""Soft-max (Boltzmann) action selection (Sutton & Barto, §2.8, equation 2.11)."""

from math import exp, isfinite
from typing import Generic

from pydantic import Field

from my_rl_lib.policies.abstract import Policy
from my_rl_lib.types import ActionT, StateT
from my_rl_lib.values.abstract import Values


class Softmax(Policy[StateT, ActionT], Generic[StateT, ActionT]):
    """Soft-max (Boltzmann) policy over any values (Sutton & Barto, §2.8, eq. 2.11).

    Each action of a state s gets

        π(a | s) = exp(V(s, a) / τ) / Σ_b exp(V(s, b) / τ),

    where the sum runs over the actions of s and V is the `Values` passed in: the
    preferences H_t(a) of the gradient bandit algorithm (eq. 2.11), or the action values
    Q(s, a) for Boltzmann exploration. The temperature τ controls exploration: as
    τ → 0 the policy tends to greedy (all mass on the maximising actions), and as τ
    grows it tends to uniform. τ = 1 is the book's eq. 2.11.

    The state's maximum value is subtracted before ``exp``, which leaves the
    probabilities unchanged but avoids overflow (values of 1000 and 1001 give the same
    probabilities as 0 and 1). Equal values give equal probabilities, so no tie-breaking
    rule is needed. The policy keeps no selection state: `select_action` draws from the
    current probabilities. A state with no actions keeps an empty probability dict.
    Values must be finite: a NaN or infinite value of a state raises a `ValueError`
    when that state's probabilities are computed (a +inf value would otherwise turn
    every probability into NaN).

    Attributes:
        temperature: The temperature τ > 0.

    Examples:
        >>> policy: Softmax[int, int] = Softmax(temperature=0.5)
        >>> result = simple_bandit(KArmedBandit(seed=0), num_steps=1000, policy=policy)
    """

    temperature: float = Field(default=1.0, gt=0)

    def update_probabilities_for_state(
        self, state: StateT, values: Values[StateT, ActionT]
    ) -> None:
        """Update the action probabilities of a single state with the soft-max of its values.

        A state with no actions is skipped: its probability dict stays empty.

        Args:
            state: The state to update.
            values: The values V(s, a) (preferences or action values).

        Raises:
            ValueError: If the probabilities have not been initialised, the state is
                unknown, or a value of the state is NaN or infinite.
        """
        if self.action_probabilities_per_state is None:
            raise ValueError("Action probabilities have not been initialized.")

        if state not in self.action_probabilities_per_state:
            raise ValueError(f"State {state} not found in action probabilities.")

        state_actions = self.action_probabilities_per_state[state]
        if not state_actions:
            return

        state_values = {action: values.get_value((state, action)) for action in state_actions}
        non_finite = {
            action: value for action, value in state_values.items() if not isfinite(value)
        }
        if non_finite:
            raise ValueError(
                f"Softmax needs finite values, but state {state} has non-finite values "
                f"{non_finite}."
            )
        max_value = max(state_values.values())
        weights = {
            action: exp((value - max_value) / self.temperature)
            for action, value in state_values.items()
        }
        total_weight = sum(weights.values())
        for action in state_actions:
            state_actions[action] = weights[action] / total_weight
