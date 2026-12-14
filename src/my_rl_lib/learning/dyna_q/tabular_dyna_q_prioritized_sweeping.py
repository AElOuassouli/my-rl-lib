from my_rl_lib.values import ActionStateValues
from typing import Generic
from my_rl_lib.types import StateT, ActionT
from my_rl_lib.environments.abstract import Environment
from my_rl_lib.values.initializer import Initializer
from my_rl_lib.planning.deterministic import PlanningModel
from my_rl_lib.policies.epsilon_greedy import EpsilonGreedy
import heapq
import itertools


class StateActionPriorityQueue(Generic[StateT, ActionT]):
    def __init__(self) -> None:
        self._heap: list[tuple[float, int, StateT, ActionT]] = []
        self._best: dict[tuple[StateT, ActionT], float] = {}
        self._counter = itertools.count()

    def push(self, state: StateT, action: ActionT, priority: float) -> None:
        key = (state, action)
        if priority <= self._best.get(key, float("-inf")):
            return  # already queued at >= priority
        self._best[key] = priority
        heapq.heappush(self._heap, (-priority, next(self._counter), state, action))

    def pop(self) -> tuple[StateT, ActionT]:
        while self._heap:
            neg_p, _, s, a = heapq.heappop(self._heap)
            if self._best.get((s, a)) == -neg_p:  # live entry
                del self._best[(s, a)]
                return s, a
        raise IndexError("pop from empty priority queue")

    def __len__(self) -> int:
        return len(self._best)


class DynaQPrioritzedSweeping(Generic[StateT, ActionT]):
    def __init__(
        self,
        environment: Environment[StateT, ActionT],
        initializer: Initializer,
        epsilon: float,
        gamma: float,
        alpha: float,  # learning rate
        theta: float,  # priority threshold
        max_n: int,  # max number of planning steps at each iterations
    ) -> None:
        self.environment: Environment[StateT, ActionT] = environment

        self.values: ActionStateValues[StateT, ActionT] = ActionStateValues()
        self.values.init_from_environment(environment, initializer)

        self.planning_model: PlanningModel[StateT, ActionT] = PlanningModel()

        assert 0 < epsilon < 1
        self.epsilon: float = epsilon

        self.epsilon_greedy_policy: EpsilonGreedy[StateT, ActionT] = EpsilonGreedy(epsilon=epsilon)
        self.epsilon_greedy_policy.init_from_environment_and_values(self.environment, self.values)

        self.gamma: float = gamma

        self.alpha: float = alpha

        self.theta: float = theta

        if max_n < 0:
            raise ValueError("The maximum number of planning steps can't be negative")
        self.max_n: int = max_n

    def run(self, run_time: int = 1000) -> None:
        P_queue: list[tuple[float, StateT, ActionT]] = []

        iterations = 0

        while True:
            # ensure the environment is not in a terminal state
            if self.environment.is_current_state_terminal():
                self.environment.reset()

            state_t = self.environment.current_state

            assert state_t is not None

            # selects an action according to an epsilon-greedy policy
            action_t = self.epsilon_greedy_policy.select_action(state_t)

            step_result = self.environment.step(action_t)

            reward_t = step_result.reward
            state_t1 = step_result.next_state

            # updates the model
            self.planning_model.update_model(state_t, action_t, reward_t, state_t1)

            _, max_value = self.values.get_max_action_and_value(state_t1)
            P = abs(reward_t + self.gamma * max_value - self.values.get_value((state_t, action_t)))

            if P > self.theta:
                heapq.heappush(
                    P_queue, (-P, state_t, action_t)
                )  # -P to make highest priority pairs have the smallest number (heapq)

            n = 0
            while len(P_queue) > 0 and n < self.max_n:
                _, s_t, a_t = heapq.heappop(P_queue)

                s_t1, r_t = self.planning_model.get_reward_and_next_state(s_t, a_t)

                # update of the value funcion
                _, max_value = self.values.get_max_action_and_value(s_t1)
                update = r_t + self.gamma * max_value - self.values.get_value((s_t, a_t))
                new_value = self.values.get_value((s_t, a_t)) + self.alpha * update
                self.values.set_value((s_t, a_t), new_value)

                # update the epsilon greedy policy according to the value update
                self.epsilon_greedy_policy.update_probabilities_for_state(s_t, self.values)

                # loop for all S_bar, A_bar predicted to lead to S
                leading_to_state_t = self.planning_model.get_predecessors(s_t)

                for previous_state, previous_action in leading_to_state_t:
                    predicted_state, predicted_reward = (
                        self.planning_model.get_reward_and_next_state(
                            previous_state, previous_action
                        )
                    )

                    # verifies that state_t is indeed the next state of the presumed predecessor pair
                    assert predicted_state == s_t

                    _, max_value = self.values.get_max_action_and_value(s_t)
                    P = abs(
                        predicted_reward
                        + self.gamma * max_value
                        - self.values.get_value((previous_state, previous_action))
                    )

                    if P > self.theta:
                        heapq.heappush(P_queue, (-P, previous_state, previous_action))

                n += 1

            iterations += 1
            if iterations > run_time:
                break
