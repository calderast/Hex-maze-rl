# hex-maze-rl

Reinforcement learning agents fit to animal behavior. The agents learn values from experience, they're built from
swappable parts, and we fit them to rats' choices to test which learning rules explain what the rats actually do.

- **Agents built from composable rules.** A learner holds a value table and steps through the rat's own paths.
  *Update rules* decide how experience changes values (TD(λ), a model-based memory trace, and learning from replay).
  *Retrieval rules* decide how values turn into the value of each possible move (from the next state, or from the
  states the rat represented during hippocampal theta sweeps). *Choice rules* add biases that don't come from value
  (e.g. a habit of repeating past choices). A new mechanism is a new rule, and its parameters get fit like any other.
- **Neural data inside the model.** The states the rat represented during theta sweeps and sharp-wave ripple replay
  go straight into the agents' choices and learning, so the models can test what those representations do.
- **Fitting to behavior.** Each model's parameters are fit by maximum likelihood of the rat's choices, in unbounded
  space, from several starting points in parallel.
- **Hierarchical fitting and model comparison.** Many sessions are fit at once with EM and a Laplace approximation
  ([Huys et al. 2011](https://doi.org/10.1371/journal.pcbi.1002028)), reimplementing the Daw lab's em package and
  tested against its reference answers. It gives each animal its own group distribution, tests covariates, and
  compares models by integrated BIC and leave-one-session-out cross validation.
- **Bandit-style models** of the three reward ports: Rescorla-Wagner, Bayesian, and a hidden-state model that infers
  which port has which reward probability.
- **Reproducible fits.** Fits are saved as plain files that record the git commit, the package versions, and which
  data files they came from (with a hash of each).

The task: rats run a hex maze between three reward ports whose reward probabilities and barriers change across
blocks (developed by the Berke Lab at UCSF). The maze itself comes from [hexmaze](https://github.com/calderast/Hex-maze)
(on PyPI as [hex-maze-neuro](https://pypi.org/project/hex-maze-neuro/)), which this code was split out of.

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
│   │   └── bayesian_hidden_state.py # BayesianHiddenStatePortLearner (experimental)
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
