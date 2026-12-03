# hex-maze-rl

Reinforcement learning models of rats' behavior in the hex maze task developed by the Berke Lab at UCSF:

- **Port value learning**: how the rat learns each reward port's value from the outcomes of its choices
  (Rescorla-Wagner, Bayesian, and hidden state models)
- **Hex value learning**: how the rat learns a value for each hex of the maze from the paths it runs (TD(λ), a
  model-based memory trace, learning from SWR replay, and reading values through theta sweeps), and a persistence
  bias toward repeating past choices
- **Fitting**: fitting models to the rat's choices (or rewards), and hierarchically across many sessions (EM with a
  Laplace approximation, replicating the Daw lab's em package), with iBIC and leave-one-session-out cross validation

The maze itself (maze configurations, distances, plotting) comes from
[hexmaze](https://github.com/calderast/Hex-maze) (on PyPI as [hex-maze-neuro](https://pypi.org/project/hex-maze-neuro/)). This code used to be `hexmaze.rl`,
and was split out of that repo with its history.

**The models are still in progress.**

## Installation

```bash
pip install hex-maze-rl
```

For development (from a checkout of this repo):

```bash
pip install -e ".[test]"
pytest tests/
```

See the tests [README](tests/README.md) for what each test checks.

## Quick start

```python
from hexmaze import plot_hex_maze
from hexmaze_rl import KrauszDualLearner, RescorlaWagner, port_values_per_trial

# Hex learning: trajectories, rewards, mazes and trials_per_block from a session
# (see Tutorials/50_Hex_Value_Learning.ipynb)
session_data = dict(trajectories=trajectories, rewards=rewards, mazes=mazes, trials_per_block=trials_per_block)
learner = KrauszDualLearner.fit_choices(maze=mazes[0], **session_data, lam=0.0, score_at="junctions")
print(learner.choice_bic_)

# fit_choices gives back an untrained learner, so learn the session to get its values
learner.learn(**session_data)
plot_hex_maze(learner.graph, color_by=learner.get_state_values(start_port="A"), colormap="viridis")

# Port learning: ports (A/B/C) and rewards (0/1) from a session
# (see Tutorials/40_Port_Value_Learning.ipynb)
rw = RescorlaWagner.fit_choices(ports, rewards)
values = port_values_per_trial(rw, ports, rewards)  # each port's value at the start of every trial
```

## Contents

```text
hex-maze-rl/
├── src/hexmaze_rl/
│   ├── port_learning/          # learns values over ports, from reward outcomes
│   │   ├── base.py                  # PortLearner (what every port learner shares), port_values_per_trial
│   │   ├── rescorla_wagner.py       # RescorlaWagner
│   │   ├── bayesian.py              # BayesianPortLearner
│   │   ├── hidden_state.py          # HiddenStatePortLearner
│   │   └── bayesian_hidden_state.py # BayesianHiddenStatePortLearner (in progress)
│   ├── hex_learning/           # learns values over hexes, from the paths the rat runs
│   │   ├── base_learner.py          # BaseHexLearner
│   │   ├── td_learner.py            # HexMazeTDLearner
│   │   ├── dual_learner.py          # KrauszDualLearner
│   │   ├── swr_learner.py           # SWRDualLearner
│   │   ├── persistence_learner.py   # PersistenceLearner
│   │   ├── update_rules.py          # TDLambdaRule, ModelBasedRule, SWRRule
│   │   ├── retrieval_rules.py       # LocalRetrieval, BestSweptRetrieval, ...
│   │   └── choice_rules.py          # PersistenceRule
│   └── fitting/
│       ├── optimize.py              # fit_from_starts (how every learner fits its parameters), bic, fit_many
│       ├── hierarchical.py          # fit_hierarchical (fit many sessions at once, hierarchically)
│       └── saving.py                # save_hierarchical_fit, load_hierarchical_fit
├── Tutorials/                  # notebooks walking through the models, and the example sessions they use
└── tests/                      # tests, including checks against the em package's reference answers
```

Docs:

- [Port value learning](src/hexmaze_rl/port_learning/README.md): each model's update rule, the methods every port
  learner shares, and comparing models
- [Hex value learning](src/hexmaze_rl/hex_learning/README.md): the learners and their update, retrieval and choice
  rules, the data format, fitting (one session at a time, or hierarchically), and saving fits
- [Tutorials](Tutorials/README.md): which notebook covers what
- [Tests](tests/README.md): what each test checks
