# Metrics Tracking

A minimal example showing n-step SARSA with a `MetricsCollector`. It
contrasts training with no metrics collector (fastest) against training with
a collector configured via the `track=` dict, which maps each `MetricType` to
how often (in episodes) it should be logged — e.g. `{MetricType.EPISODE_REWARD: 1}`
logs every episode, while a larger value logs periodically to keep overhead low.

Run it with:

```bash
uv run python examples/metrics_example.py
```

## Source

```python
--8<-- "examples/metrics_example.py"
```

## Averaging runs and plotting

With in-memory storage (the default without a backend), a collector can average learning
curves over independent runs, and `plot_metrics` draws any tracked metric by key. This works
for every algorithm; for example, the steps per episode of Q-learning on Windy Grid World,
averaged over 50 seeds:

```python
import random

from my_rl_lib import (Initializer, InitializerType, MetricsCollector, MetricType,
                       WindyGridWorld, plot_metrics, q_learning)

initializer = Initializer(initializer_type=InitializerType.CONSTANT,
                          terminal_states_value=0.0, constant_value_non_terminal=0.0)
collector = MetricsCollector(track=[MetricType.EPISODE_STEPS])
for seed in range(50):
    random.seed(seed)
    collector.start_run()
    q_learning(WindyGridWorld(), num_episodes=200, alpha=0.5, gamma=1.0, epsilon=0.1,
               initializer=initializer, metrics_collector=collector, show_progress=False)

plot_metrics({"Q-learning": collector}, keys=[MetricType.EPISODE_STEPS],
             show_standard_deviation=True)
```

`collector.get_series(key)` returns the curve itself (`x`, the mean `y`, the
`standard_deviation` across runs and the `number_of_runs`).
