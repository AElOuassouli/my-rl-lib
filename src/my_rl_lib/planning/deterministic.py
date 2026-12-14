from typing import Generic
from my_rl_lib.types import StateT, ActionT
import random


class PlanningModel(Generic[StateT, ActionT]):
    # describes a model of an environment. Provides for each state-action pair, the reward and
    # the next state.

    def __init__(self) -> None:
        self.model: dict[tuple[StateT, ActionT], tuple[StateT, float]] = {}
        self.predecessor_cache: dict[StateT, set[tuple[StateT, ActionT]]] = {}

    def get_random_previously_taken_state_action_pair(self) -> tuple[StateT, ActionT] | None:
        return random.choice(list(self.model.keys())) if len(self.model) > 0 else None

    def get_reward_and_next_state(self, state: StateT, action: ActionT) -> tuple[StateT, float]:
        if (state, action) not in self.model:
            raise ValueError(f"State-Action pair {(state, action)} does not exist in this model")

        return self.model[(state, action)]

    def update_model(
        self, state: StateT, action: ActionT, reward: float, next_state: StateT
    ) -> None:
        old = self.model.get((state, action))
        self.model[(state, action)] = (next_state, reward)

        if old is not None and old[0] != next_state:
            self.predecessor_cache[old[0]].discard((state, action))

        self.predecessor_cache.setdefault(next_state, set()).add((state, action))

    def get_predecessors(self, state: StateT) -> list[tuple[StateT, ActionT]]:
        return list(self.predecessor_cache[state]) if state in self.predecessor_cache else []
