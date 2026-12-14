# Examples

Runnable, standalone scripts under [`examples/`](https://github.com/AElOuassouli/my-rl-lib/tree/main/examples)
in the repository. Each page below embeds the actual script source, so what
you read here is exactly what you can run with `uv run python examples/<script>.py`.

- [SARSA with MLflow](sarsa-mlflow.md) — train SARSA on Windy Grid World with MLflow visualization.
- [Q-Learning Windy Grid World with MLflow](q-learning-windy-gridworld.md) — off-policy Q-Learning with full MLflow artifact logging (heatmaps, animations, registered model).
- [N-Step Tree Backup Windy Grid World with MLflow](n-step-tree-backup-mlflow.md) — off-policy N-Step Tree Backup with an explicit epsilon-greedy behavior policy and full MLflow artifact logging.
- [Metrics Tracking](metrics-tracking.md) — n-step SARSA with a metrics collector, and averaging learning curves over runs.
- [k-Armed Bandits](k-armed-bandit.md) — the simple bandit algorithm on the 10-armed testbed: one run, many runs, and Figure 2.2 / Exercise 2.5.
