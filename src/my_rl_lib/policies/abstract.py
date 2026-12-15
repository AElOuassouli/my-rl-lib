from abc import ABC, abstractmethod
from enum import Enum
from functools import wraps
from random import choices
from typing import TYPE_CHECKING, Any, Callable, Generic

from pydantic import BaseModel

from my_rl_lib.types import ActionT, StateT
from my_rl_lib.values.abstract import Values

if TYPE_CHECKING:
    from my_rl_lib.environments.abstract import Environment

# Default tolerance for probability validation
PROBABILITY_VALIDATION_TOLERANCE = 1e-6


class TieBreaking(str, Enum):
    """How a greedy policy treats several actions that share the maximal value.

    Attributes:
        RANDOM: The greedy probability is split equally among all tied actions. Sampling
            from the policy is then "argmax with ties broken randomly", as in Sutton & Barto
            (p. 27 and p. 32). This is the default.
        FIRST: The first maximal action (dictionary order) receives all the greedy
            probability. This was the library's behaviour before tie-breaking was added;
            use it to reproduce earlier results.
    """

    RANDOM = "random"
    FIRST = "first"


def get_greedy_actions(
    values: Values[StateT, ActionT], state: StateT, tie_breaking: TieBreaking
) -> list[ActionT]:
    """Get the greedy actions of a state, according to a tie-breaking rule.

    Args:
        values: The action values to be greedy with respect to.
        state: The state whose greedy actions are wanted.
        tie_breaking: `TieBreaking.RANDOM` returns every maximal action,
            `TieBreaking.FIRST` returns only the first one.

    Returns:
        The non-empty list of greedy actions.
    """
    if tie_breaking == TieBreaking.FIRST:
        first_max_action, _ = values.get_max_action_and_value(state)
        return [first_max_action]

    max_actions, _ = values.get_max_actions_and_value(state)
    return max_actions


def validate_probabilities(
    tolerance: float = PROBABILITY_VALIDATION_TOLERANCE,
) -> Callable[..., Any]:
    """
    Decorator that validates action probabilities sum to 1 after the decorated method executes.

    States with no actions (an empty probability dict) are skipped: they have nothing to
    sum and cannot be selected from.

    Args:
        tolerance: The tolerance for floating-point comparison (default: 1e-6)

    Returns:
        Decorated function that validates probabilities after execution

    Raises:
        ValueError: If the sum of probabilities for any state is not approximately 1
    """

    def decorator(func: Callable[..., Any]) -> Callable[..., Any]:
        @wraps(func)
        def wrapper(self: "Policy[Any, Any]", *args: Any, **kwargs: Any) -> Any:
            result = func(self, *args, **kwargs)

            if self.action_probabilities_per_state is not None:
                # Check if sum is approximately 1 for each state
                for state, action_probs in self.action_probabilities_per_state.items():
                    if not action_probs:
                        continue
                    total_prob = sum(action_probs.values())
                    if abs(total_prob - 1.0) > tolerance:
                        raise ValueError(
                            f"Sum of action probabilities for state {state} is {total_prob}, "
                            f"which is not within tolerance {tolerance} of 1.0"
                        )

            return result

        return wrapper

    return decorator


class Policy(BaseModel, ABC, Generic[StateT, ActionT]):
    """Abstract base class for policies in reinforcement learning.

    A policy keeps π(a | s) for every state in `action_probabilities_per_state`. A
    concrete policy implements only `update_probabilities_for_state`: the template method
    `update_probabilities` calls it on every state and then checks that each state's
    probabilities sum to 1. A policy that learns from its own choices (such as
    `UpperConfidenceBound`) also overrides `select_action` to record the drawn action.

    Attributes:
        action_probabilities_per_state: π(a | s) per state, or None before
            `init_from_environment_and_values`. States with no actions map to an empty dict.
    """

    action_probabilities_per_state: dict[StateT, dict[ActionT, float]] | None = None

    def init_from_environment_and_values(
        self,
        environment: "Environment[StateT, ActionT]",
        values: Values[StateT, ActionT],
    ) -> None:
        """Initialize the policy from the environment and values."""
        actions_per_state = environment.get_actions_per_state()
        self.action_probabilities_per_state = {
            state: {action: 0.0 for action in actions}
            for state, actions in actions_per_state.items()
        }

        self.update_probabilities(values)

    def get_action_probability_given_state(self, state: StateT, action: ActionT) -> float:
        """Get the probability of selecting a given action in a given state."""
        if self.action_probabilities_per_state is None:
            raise ValueError("Action probabilities have not been initialized.")

        if state not in self.action_probabilities_per_state:
            return 0.0

        return self.action_probabilities_per_state[state].get(action, 0.0)

    def select_action(self, state: StateT, *, record: bool = True) -> ActionT:
        """Draw an action from the policy's action probabilities for the given state.

        Policies whose probabilities depend on their own selections, such as
        `UpperConfidenceBound`, count the drawn action here when `record` is True. The
        base implementation, `Greedy` and `EpsilonGreedy` keep no such state and ignore
        `record`.

        Args:
            state: The state in which to select an action.
            record: Whether the selection counts as taken. When False, the action is drawn
                without changing any state of the policy (for evaluation or look-ahead
                draws). It makes no extra random draw either way.

        Returns:
            The selected action.

        Raises:
            ValueError: If the probabilities have not been initialised, the state is
                unknown, or the state has no actions.
        """
        if self.action_probabilities_per_state is None:
            raise ValueError("Action probabilities has not been initialized.")

        if state not in self.action_probabilities_per_state:
            raise ValueError(f"No possible actions found for state {state}.")

        state_actions = self.action_probabilities_per_state[state]

        if not state_actions:
            raise ValueError(f"No possible actions found for state {state}.")

        possible_actions = list(state_actions.keys())
        action_weights = list(state_actions.values())

        return choices(possible_actions, weights=action_weights, k=1)[0]

    def get_actions_probabilities_given_state(self, state: StateT) -> dict[ActionT, float]:
        if self.action_probabilities_per_state is None:
            raise ValueError("Action probabilities has not been initialiazed")

        if state not in self.action_probabilities_per_state:
            raise ValueError(f"No possible actions found for state {state}")

        return self.action_probabilities_per_state[state]

    @validate_probabilities()
    def update_probabilities(self, values: Values[StateT, ActionT]) -> None:
        """Update probabilities for all states, then check that each state's sum to 1.

        A template method: it calls `update_probabilities_for_state` on every state, so
        subclasses implement only that method, and the check runs for every policy. States
        with no actions keep an empty probability dict and are not checked. The
        incremental `update_probabilities_for_state` is not checked.

        Args:
            values: The action values Q(s, a).

        Raises:
            ValueError: If the probabilities have not been initialised, or if a state's
                probabilities do not sum to 1 (within `PROBABILITY_VALIDATION_TOLERANCE`).
        """
        if self.action_probabilities_per_state is None:
            raise ValueError("Action probabilities have not been initialized.")

        for state in self.action_probabilities_per_state:
            self.update_probabilities_for_state(state, values)

    @abstractmethod
    def update_probabilities_for_state(
        self, state: StateT, values: Values[StateT, ActionT]
    ) -> None:
        """Update probabilities for a single state only (incremental update).

        A state with no actions is skipped: its probability dict stays empty.
        """
        pass
