"""Assertion helpers shared by the learning tests."""

from typing import Any

from my_rl_lib.values.action_state import ActionStateValues


def get_single_updated_action_value(
    values: ActionStateValues[Any, Any], state: Any = 0, initial_value: float = 0.0
) -> tuple[Any, float]:
    """Return the only action of `state` whose value moved away from `initial_value`.

    Greedy policies break ties randomly, so from zero-initialised values the first action
    taken is any of the tied actions. Tests that check the arithmetic of one update use
    this helper instead of assuming which action was taken. It also asserts that every
    other action of the state kept its initial value.
    """
    assert values.values is not None
    updated = {
        action: value for action, value in values.values[state].items() if value != initial_value
    }
    assert len(updated) == 1, f"expected exactly one updated action, got {updated}"
    return next(iter(updated.items()))
