"""Unit tests for step-size schedules."""

import numpy as np
import pytest
from pydantic import ValidationError

from my_rl_lib.learning.step_size import ConstantStepSize, SampleAverageStepSize


class TestConstantStepSize:
    def test_always_returns_alpha(self):
        step_size = ConstantStepSize(alpha=0.1)
        assert [step_size.next((0, 0)) for _ in range(3)] == [0.1, 0.1, 0.1]
        assert step_size.next((0, 1)) == 0.1

    def test_reset_keeps_alpha(self):
        step_size = ConstantStepSize(alpha=0.3)
        step_size.reset()
        assert step_size.next("a") == 0.3

    def test_alpha_one_allowed(self):
        assert ConstantStepSize(alpha=1.0).next("a") == 1.0

    @pytest.mark.parametrize("alpha", [0.0, -0.1, 1.01])
    def test_invalid_alpha_rejected(self, alpha):
        with pytest.raises(ValidationError):
            ConstantStepSize(alpha=alpha)


class TestSampleAverageStepSize:
    def test_one_over_n(self):
        step_size = SampleAverageStepSize()
        assert [step_size.next("a") for _ in range(3)] == pytest.approx([1.0, 1 / 2, 1 / 3])

    def test_keys_are_independent(self):
        step_size = SampleAverageStepSize()
        step_size.next("a")
        step_size.next("a")
        assert step_size.next("b") == 1.0
        assert step_size.next("a") == pytest.approx(1 / 3)

    def test_reset_starts_again(self):
        step_size = SampleAverageStepSize()
        step_size.next("a")
        step_size.next("a")
        step_size.reset()
        assert step_size.next("a") == 1.0

    def test_instances_do_not_share_counts(self):
        first, second = SampleAverageStepSize(), SampleAverageStepSize()
        first.next("a")
        assert second.next("a") == 1.0

    @pytest.mark.parametrize("initial_estimate", [0.0, 5.0, -3.0])
    def test_incremental_update_gives_the_sample_mean(self, initial_estimate):
        rewards = np.random.default_rng(0).normal(size=50)
        step_size = SampleAverageStepSize()
        estimate = initial_estimate
        for reward in rewards:
            estimate += step_size.next((0, 0)) * (reward - estimate)
        assert estimate == pytest.approx(rewards.mean())
