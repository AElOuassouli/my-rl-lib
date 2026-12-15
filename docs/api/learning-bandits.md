# Bandit Algorithms

Algorithms of Sutton & Barto's chapter 2 (multi-armed bandits). A bandit is an ordinary
[`Environment`](environments.md) with a single state, so these algorithms reuse the same
values, policies and metrics as the TD methods.

## Simple bandit algorithm

::: my_rl_lib.learning.bandit.simple_bandit

## Gradient bandit algorithm

::: my_rl_lib.learning.bandit.gradient_bandit

It returns a `GradientBanditResult`, documented with the other result types under
[Shared Utilities](learning-off-policy.md#shared-utilities).

## Step sizes

::: my_rl_lib.learning.step_size
