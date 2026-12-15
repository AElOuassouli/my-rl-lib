# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- `UpperConfidenceBound` policy: Upper-Confidence-Bound action selection (Sutton & Barto, §2.7, eq. 2.10), with a degree of exploration `c`, untried actions treated as maximising, and per-state selection counts readable with `action_counts(state)`. The policy counts N(s, a) itself in `select_action` (N_t(a) is the number of times a was selected), so it works under any algorithm that selects with `select_action` and then calls `update_probabilities_for_state`.
- `Softmax` policy: soft-max (Boltzmann) action selection over any values (Sutton & Barto, §2.8, eq. 2.11), π(a | s) ∝ exp(V(s, a)/τ) with a temperature τ > 0 (default 1), computed stably by subtracting the state's maximum value; a NaN or infinite value of a state raises a `ValueError` naming the state. It serves the gradient bandit algorithm's preferences and Boltzmann exploration over Q, for example `simple_bandit(..., policy=Softmax(temperature=0.5))`.
- `gradient_bandit`: the gradient bandit algorithm (Sutton & Barto, §2.8). It learns preferences H(s, a), acts with their soft-max (eq. 2.11, a `Softmax` policy with τ = 1) and updates every preference by stochastic gradient ascent (eq. 2.12) with the probabilities π_t the action was drawn from. The reward baseline R̄ includes the current reward (it is updated before the preferences, as in the corrected edition of the book and ShangtongZhang's reproduction), with sample averages by default or any `baseline_step_size`; `baseline=False` keeps R̄ at 0. Including R_t scales the step to α(1 − β_t), so a `ConstantStepSize(alpha=1)` baseline, which would leave the preferences unchanged, raises a `ValueError`. α is a plain positive float, so values above 1 (Figure 2.6) are accepted.
- `GradientBanditResult`: the result of `gradient_bandit`, with the final `preferences` (not action values), the soft-max `policy` (typed `Softmax`, so `result.policy.temperature` type-checks) and the final `baseline` R̄ per state.
- A keyword-only `record` flag on `Policy.select_action(state, *, record=True)`: with `record=False` the action is drawn without changing the policy (for evaluation or look-ahead draws). `Greedy` and `EpsilonGreedy` accept and ignore it.

### Changed

- Dependencies (lock file): `mlflow` 3.14.0 → 3.18.0, `pillow` 12.0.0 → 13.0.0 (major), `cryptography` 48.0.1 → 50.0.0 (major) and other transitive updates from Dependabot; no code change needed.
- `simple_bandit` takes a `policy` argument (for example `policy=UpperConfidenceBound(c=2)`), as an alternative to `epsilon`: exactly one of the two must be given. `epsilon` and `step_size` are now optional; without `step_size`, sample averages are used. Calls with `epsilon=` behave and seed exactly as before. The progress bar reads "Bandit".
- Internal refactor, no API change: `simple_bandit` and `gradient_bandit` run through a shared private step loop (`my_rl_lib.learning.bandit._loop.run_bandit_steps`), which owns the continuing-task guards, the progress bar and the per-step metrics; each algorithm keeps its action selection and update rule in its own function. Signatures, metric keys, error messages, progress-bar labels and the order of random draws are unchanged.
- `simple_bandit` docs: scope stated as single-state or associative-search tasks (§2.9).
- States with no actions: `Greedy`, `EpsilonGreedy` and `UpperConfidenceBound` keep an empty probability dict for them and skip them when updating probabilities (`Greedy` and `EpsilonGreedy` used to fail on such a state); the probability validation skips them too. `select_action` on such a state still raises `ValueError`.

### Fixed

- The probability validation (each state's action probabilities sum to 1) now runs on every concrete policy. `Policy.update_probabilities` is a template method that calls `update_probabilities_for_state` on each state and then validates, so `Greedy`, `EpsilonGreedy`, `UpperConfidenceBound` and any new policy implement only `update_probabilities_for_state`; before, only the abstract method was decorated and the check never ran. The incremental `update_probabilities_for_state` is not validated.
- The `simple_bandit` docstring example reads `action_counts` from the (annotated) `UpperConfidenceBound` instance it passes as `policy=`, not from `result.policy` (typed `Policy`, so the example failed mypy strict). Likewise, the docstring examples of `Greedy`, `EpsilonGreedy` and `UpperConfidenceBound` annotate their policy variables (for example `policy: Greedy[int, int] = Greedy()`), so they pass mypy strict too.

## [0.2.0] - 2026-12-14

### Added

- k-armed bandits (Sutton & Barto, chapter 2):
  - `KArmedBandit` environment: the 10-armed testbed (§2.3), with an optional random walk on q* for nonstationary problems (§2.5, Exercise 2.5), seeded reproducibly, with a Figure 2.1-style `render`.
  - `simple_bandit` algorithm (p. 32), generalised to any step size and initializer, returning the usual `LearningResult`.
  - Step-size schedules `StepSize`, `SampleAverageStepSize` (α = 1/n) and `ConstantStepSize` (`learning/step_size.py`), keyed by `(state, action)`.
- Typed step information: `StepResult[StateT, InfoT]` carries an `info` model (`StepInfo`, or `OptimalActionInfo` for environments that know the optimal action). `Environment` gains a third, covariant type parameter `InfoT` that defaults to `StepInfo`, so `Environment[StateT, ActionT]` and existing environments are unchanged.
- `TieBreaking` option on `Greedy` and `EpsilonGreedy`, and `Values.get_max_actions_and_value` (all maximal actions of a state).
- Learning curves for every algorithm:
  - step-level metrics `MetricType.STEP_REWARD` and `MetricType.OPTIMAL_ACTION` (and the matching `ContextKey`s);
  - `MetricsCollector.start_run()` averages curves over independent runs with running sums; `MetricsCollector.get_series(key)` returns a `MetricSeries` (x, mean, standard deviation, number of runs); `MetricsCollector.number_of_runs`;
  - `plot_metrics(sources, keys)` plots any tracked metric by key, one subplot per metric and one line per collector (`metrics/plots.py`, with `PlotStyle` / `PLOT_STYLES` defaults).
- `show_progress` argument on every learning algorithm, to silence progress bars when running many seeds.
- Top-level exports for the new API, plus `EpsilonGreedy`, `Greedy`, `MetricsCollector` and `MetricType`.
- Documentation: bandit API page, learning curves in the metrics API page, a "k-Armed Bandits" example page, and an "Averaging runs and plotting" section in the metrics example.
- Off-policy algorithm: n-step Q(σ) (`n_step_q_alpha`), mixing sampled and expected backups; no metrics collection yet.
- Planning (Sutton & Barto, chapter 8), for deterministic environments:
  - `PlanningModel` (`planning/deterministic.py`): a tabular model storing the last observed reward and next state of each state-action pair, with predecessor lookup.
  - Tabular Dyna-Q (`DynaQ`) and Dyna-Q with prioritized sweeping (`learning/dyna_q/`).
- Off-policy algorithm: n-step tree backup, with metrics collector support (episode reward/steps, TD error, value change).
- Auto-generated API documentation (MkDocs + Material + mkdocstrings).
- Example script demonstrating n-step tree backup + MLflow on Windy Grid World.

### Fixed

- `n_step_q_alpha`: the function in `learning/off_policy/n_step_q_alpha.py` was named `n_step_tree_backup`, clashing with the real tree-backup algorithm; it is now `n_step_q_alpha`, and its progress bar reads "N-Step Q(σ) Episodes".
- `n_step_tree_backup`: the training loop never advanced its time step, causing an infinite loop for episodes longer than one step.
- `Policy.get_actions_probabilities_given_state`: fixed a state/action key mix-up that raised a spurious mypy type error and could mask a missing-state lookup.
- `compute_n_step_tree_backup_return`: guarded against `None` rewards and fixed action-probability dicts being iterated as `(key, value)` pairs instead of via `.items()`.
- `compute_n_step_tree_backup_return`: the backward recursion's loop index `k` was never decremented, so every iteration reused the same step instead of walking backward from `min(t, T-1)` to `tau+1`. This produced incorrect returns for any `n > 1`. Also removed a leftover debug `print` that flooded stdout on multi-step returns.

### Changed

- Greedy policies break ties randomly by default (`TieBreaking.RANDOM`, as in the book, p. 27 and p. 32): when several actions share the maximal value, the greedy probability is split equally among them instead of going entirely to the first one. This affects action selection from equal initial values, and the targets of Expected SARSA and n-step tree backup. Pass `tie_breaking=TieBreaking.FIRST` to reproduce earlier results.
- Double Q-learning picks the argmax of the updated estimate uniformly among tied actions.
- `MetricsCollector` stores every tracked scalar `MetricType` in memory from `on_episode_end`, instead of a fixed list of six keys.
- Tests that checked one update from zero-initialised values no longer assume action 0 is taken first (`tests/helpers.py`).
- Dependencies: `typing-extensions` is now a direct dependency (for `TypeVar` defaults on Python 3.12).
- `n_step_tree_backup`: `behavior_policy` is now updated in-place from the same learned action-values as the target policy at every `tau` step. Previously it stayed frozen at its initial values for the whole run, so a fixed, uninformed policy kept exploring the environment even late in training — on Windy Grid World this could make every episode take tens of thousands of steps. Correctness is unaffected: the tree-backup return only ever reads from the target policy.
- `n_step_tree_backup`: now tracks per-episode state visits and forwards `ContextKey.STATE_VISITS`/`VALUE_FUNCTION`/`ENVIRONMENT` to the metrics collector (matching `q_learning`), so state/value heatmaps, the greedy-agent animation, and the registered-model artifact are actually produced instead of being silently skipped.

### Removed

- Unused `WebDashboardVisualizer` hook from the n-step SARSA training loops (on-policy and off-policy); it was never implemented and is superseded by the MLflow metrics backend.

## [0.1.0] - 2026-07-02

### Added

- On-policy algorithms: SARSA, Expected SARSA, n-step SARSA.
- Off-policy algorithms: Q-Learning, Double Q-Learning, n-step off-policy SARSA (with importance sampling).
- Windy Grid World environment (abstract `Environment` base class + concrete implementation).
- Epsilon-greedy and Greedy policies.
- Action-state value function `Q(s, a)` storage with configurable initialisation strategies.
- Modular metrics system with an in-memory backend and an optional MLflow backend for asynchronous metric and artifact logging (scalars, heatmaps, GIF animations).
- Example scripts demonstrating SARSA + MLflow, Q-Learning + MLflow, and metrics tracking.
