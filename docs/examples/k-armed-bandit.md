# k-Armed Bandits

Chapter 2 of Sutton & Barto, with the library's ordinary building blocks:

- `KArmedBandit` is an `Environment` with a single state (`BANDIT_STATE = 0`), `k`
  actions and no terminal state. The estimate Q(a) is stored as Q(0, a) in an
  `ActionStateValues`.
- `simple_bandit` is the algorithm of p. 32: ε-greedy selection (ties broken randomly) and
  the incremental update Q ← Q + α [R − Q], where α comes from a step-size schedule
  (`SampleAverageStepSize` for α = 1/n, the default, or `ConstantStepSize` for a fixed α).
  Instead of `epsilon`, pass a `policy`, such as `UpperConfidenceBound(c=2)` (§2.7).
- Learning curves go through the metrics system: the algorithm records the reward and
  whether the action was optimal at every step, a `MetricsCollector` averages them over
  runs, and `plot_metrics` draws them.

The workflow is the same for every algorithm of the library: **run → collect → plot**.

## One run

```python
from my_rl_lib import (KArmedBandit, simple_bandit, SampleAverageStepSize,
                       MetricsCollector, MetricType, plot_metrics)

keys = [MetricType.STEP_REWARD, MetricType.OPTIMAL_ACTION]

collector = MetricsCollector(track=keys)
result = simple_bandit(
    KArmedBandit(seed=0),          # 10-armed stationary testbed (§2.3)
    num_steps=1000,
    epsilon=0.1,
    step_size=SampleAverageStepSize(),
    metrics_collector=collector,
)

result.values.get_value((0, 3))                     # estimate Q(3)
plot_metrics({"ε = 0.1": collector}, keys=keys, smoothing_window=20)
```

A single run is noisy: `smoothing_window` draws a moving average.

## Averaging over runs: Figure 2.2

The book averages 2000 independent bandit problems. Call `collector.start_run()` before
each run: the collector keeps running sums, so memory does not grow with the number of
runs, and `get_series` / `plot_metrics` return the mean at each step.

```python
import random

from my_rl_lib import (KArmedBandit, simple_bandit, SampleAverageStepSize,
                       MetricsCollector, MetricType, plot_metrics)

keys = [MetricType.STEP_REWARD, MetricType.OPTIMAL_ACTION]
collectors = {}
for epsilon in (0.0, 0.01, 0.1):
    collector = MetricsCollector(track=keys)
    for seed in range(2000):
        random.seed(seed)          # action selection uses the `random` module
        collector.start_run()
        simple_bandit(KArmedBandit(seed=seed), num_steps=1000, epsilon=epsilon,
                      step_size=SampleAverageStepSize(), metrics_collector=collector,
                      show_progress=False)
    collectors[f"ε = {epsilon}"] = collector

plot_metrics(collectors, keys=keys, file_path="figure_2_2.png", title="10-armed testbed")
```

`collector.get_series(MetricType.STEP_REWARD).mean_over_last(100)` summarises a method with
one number, as in the parameter study of Exercise 2.11.

## Nonstationary testbed: Exercise 2.5

All q*(a) start equal and take independent random walks (standard deviation 0.01 per
step). Compare sample averages with a constant step size α = 0.1:

```python
import random

from my_rl_lib import (KArmedBandit, simple_bandit, SampleAverageStepSize, ConstantStepSize,
                       MetricsCollector, MetricType, plot_metrics)

keys = [MetricType.STEP_REWARD, MetricType.OPTIMAL_ACTION]
step_sizes = {"sample average": SampleAverageStepSize(), "constant α = 0.1": ConstantStepSize(alpha=0.1)}
collectors = {}
for label, step_size in step_sizes.items():
    collector = MetricsCollector(track=keys)
    for seed in range(2000):
        random.seed(seed)
        collector.start_run()
        simple_bandit(
            KArmedBandit(seed=seed, q_star_initial_standard_deviation=0.0,
                         random_walk_standard_deviation=0.01),
            num_steps=10_000, epsilon=0.1, step_size=step_size,
            metrics_collector=collector, show_progress=False,
        )
    collectors[label] = collector

plot_metrics(collectors, keys=keys, file_path="exercise_2_5.png", title="Nonstationary testbed")
```

The step size is reset by `simple_bandit` at the start of every run, so one instance can be
reused. Expect sample averages to fall behind: 1/n becomes too small to follow the
drifting q*, while a constant α keeps tracking it.

!!! note "Run time"
    The library favours readability over speed: one 10,000-step run takes 0.4–1 s
    depending on the machine, so 2000 runs take roughly 15–30 minutes per method.
    300–500 runs already show the effect clearly.

## Upper-Confidence-Bound action selection: Figure 2.4

`UpperConfidenceBound` selects argmax_a [Q(a) + c · sqrt(ln t / N(a))] (eq. 2.10), where
N(a) counts the selections of arm a; an arm never selected is a maximising action. Pass it
as `policy` instead of `epsilon`; `simple_bandit` resets its counts at the start of each
run, so one instance can be reused:

```python
import random

from my_rl_lib import (KArmedBandit, simple_bandit, EpsilonGreedy, UpperConfidenceBound,
                       MetricsCollector, MetricType, plot_metrics)

keys = [MetricType.STEP_REWARD, MetricType.OPTIMAL_ACTION]
policies = {"UCB c = 2": UpperConfidenceBound(c=2), "ε-greedy ε = 0.1": EpsilonGreedy(epsilon=0.1)}
collectors = {}
for label, policy in policies.items():
    collector = MetricsCollector(track=keys)
    for seed in range(2000):
        random.seed(seed)
        collector.start_run()
        simple_bandit(KArmedBandit(seed=seed), num_steps=1000, policy=policy,
                      metrics_collector=collector, show_progress=False)   # sample averages
    collectors[label] = collector

plot_metrics(collectors, keys=keys, file_path="figure_2_4.png", title="UCB vs ε-greedy")
```

Expect a spike in the average reward at step 11: every arm has been tried once in the
first 10 steps, and UCB then picks the best estimate. Afterwards UCB stays above
ε-greedy. With c = 1 the spike is smaller.

## Optimistic initial values (§2.6)

Pass an `Initializer` to start every estimate at 5:

```python
from my_rl_lib import ConstantStepSize, Initializer, InitializerType

optimistic = Initializer(initializer_type=InitializerType.CONSTANT,
                         terminal_states_value=None, constant_value_non_terminal=5.0)
simple_bandit(KArmedBandit(seed=0), num_steps=1000, epsilon=0.0,
              step_size=ConstantStepSize(alpha=0.1), initializer=optimistic)
```

## Gradient bandit (§2.8)

`gradient_bandit` learns a preference H(a) for each arm, acts with their soft-max
(eq. 2.11) and updates the preferences by stochastic gradient ascent with a reward
baseline R̄ (eq. 2.12). R̄ is the average of the rewards including the current one. Figure
2.5 shifts the true values up by 4, where the baseline matters:

```python
from my_rl_lib import KArmedBandit, gradient_bandit

result = gradient_bandit(KArmedBandit(seed=0, q_star_initial_mean=4.0), num_steps=1000,
                         alpha=0.1)

result.policy.get_actions_probabilities_given_state(0)   # π(a) of each arm
result.preferences.get_value((0, 3))                     # H(3): a preference, not an estimate of q*(3)
result.baseline[0]                                       # R̄, the average reward
```

With `baseline=False`, R̄ stays 0: every reward, all around 4 here, then raises the
preference of the arm just taken, and the algorithm learns much more slowly.

## The bandit's reward distributions (Figure 2.1)

```python
bandit = KArmedBandit(seed=0)
bandit.reset()
bandit.render(values=result.values)   # violins of N(q*(a), 1), with the estimates Q(a)
```
