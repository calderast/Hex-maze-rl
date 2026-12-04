# Tutorials

These notebooks cover reinforcement learning models of the rat's behavior in the hex maze. The models are still in
progress. They use `hexmaze` for the maze itself, and import `hexmaze_rl` from this repo's `src/` (see
[Installation](../README.md#installation)).

Port values (reward expectation at each port, from port choices and reward outcomes):
- [Port Value Learning](./40_Port_Value_Learning.ipynb): How to fit a model to a session and get each port's value at the start of every trial (start here)
- [Port Value Models](./41_Port_Value_Models.ipynb): The equations for each model, which one best explains the rat's choices, and the port values each one learns
- [Port Value Models Extended](./42_Port_Value_Models_Extended.ipynb): Fitting to rewards vs choices, cross-evaluation, uncertainty in the port values, what each parameter does, and other methods

Hex values (a value for each hex, learned from the paths the rat runs):
- [Hex Value Learning](./50_Hex_Value_Learning.ipynb): How to fit a model to a session, look at the learned hex values (and how they change after each trial), and animate learning

`example_data/` has the sessions these notebooks use, and `tutorial_utils.py` loads them (`load_session`) and draws
each session's blocks (`draw_blocks`).

See the port learning [README](../src/hexmaze_rl/port_learning/README.md) and the hex learning
[README](../src/hexmaze_rl/hex_learning/README.md) for full docs.
