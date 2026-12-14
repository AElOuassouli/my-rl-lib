"""Typed step information: StepResult[StateT, InfoT], StepInfo, OptimalActionInfo."""

import pytest
from pydantic import ValidationError

from my_rl_lib.environments.abstract import StepResult
from my_rl_lib.environments.info import OptimalActionInfo, StepInfo


class TestStepResultDefaultInfo:
    def test_default_info_is_empty_step_info(self):
        assert StepResult(next_state=0, reward=1.0).info == StepInfo()

    def test_default_info_is_a_step_info_instance(self):
        assert type(StepResult(next_state=0, reward=1.0).info) is StepInfo


class TestOptimalActionInfo:
    def test_parametrised_step_result_carries_typed_info(self):
        step_result = StepResult[int, OptimalActionInfo](
            next_state=0, reward=1.0, info=OptimalActionInfo(optimal_action=True)
        )
        assert step_result.info.optimal_action is True

    def test_info_validated_from_dict(self):
        step_result = StepResult[int, OptimalActionInfo](
            next_state=0, reward=1.0, info={"optimal_action": False}
        )
        assert isinstance(step_result.info, OptimalActionInfo)
        assert step_result.info.optimal_action is False

    def test_missing_field_rejected(self):
        with pytest.raises(ValidationError):
            OptimalActionInfo()

    def test_wrong_type_rejected(self):
        with pytest.raises(ValidationError):
            StepResult[int, OptimalActionInfo](
                next_state=0, reward=1.0, info={"optimal_action": "not a boolean"}
            )

    def test_is_a_step_info(self):
        assert isinstance(OptimalActionInfo(optimal_action=True), StepInfo)

    def test_info_is_frozen(self):
        info = OptimalActionInfo(optimal_action=True)
        with pytest.raises(ValidationError):
            info.optimal_action = False
