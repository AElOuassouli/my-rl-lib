"""Typed per-step information that an environment reports alongside a transition.

Step information holds *diagnostics*: facts only the environment knows (for example
whether the action just taken was optimal), used to evaluate a learning algorithm and
never to learn. It plays the role of Gymnasium's ``info`` dictionary, but is typed: each
environment declares which information model it returns, and algorithms read it by
narrowing with ``isinstance``.

Examples:
    >>> step_result = bandit.step(3)
    >>> if isinstance(step_result.info, OptimalActionInfo):
    ...     print(step_result.info.optimal_action)
"""

from typing import Any

from pydantic import BaseModel, ConfigDict
from typing_extensions import TypeVar


class StepInfo(BaseModel):
    """Base class for per-step diagnostics. Never used for learning.

    Environments with nothing to report use it as it is (it has no fields). To add a new
    kind of diagnostic, subclass it.
    """

    model_config = ConfigDict(frozen=True)


class OptimalActionInfo(StepInfo):
    """Reported by environments that know the optimal action, such as bandits with known q*.

    Attributes:
        optimal_action: Whether the action just taken was optimal *when it was taken*.
            In a nonstationary environment the optimum can move during the step, so this
            cannot be asked of the environment afterwards.
    """

    optimal_action: bool


def empty_step_info() -> Any:
    """Default factory for `StepResult.info`: an empty `StepInfo`.

    Typed ``Any`` so that it can serve as the default of a field typed with the
    `InfoT` type variable.
    """
    return StepInfo()


# Type of the step information an environment reports. Covariant: an environment that
# reports `OptimalActionInfo` is a valid `Environment[StateT, ActionT]` (whose information
# type defaults to `StepInfo`), so it can be passed to every algorithm.
InfoT = TypeVar("InfoT", bound=StepInfo, default=StepInfo, covariant=True)
