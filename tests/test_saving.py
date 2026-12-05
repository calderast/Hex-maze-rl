"""
Check saving a hierarchical fit as plain files and loading it back (src/hexmaze_rl/fitting/saving.py):
    test_saved_fit_matches_the_fit    every table we load back says the same thing as the fit itself (each group's
                                      iBIC, each session's parameters and NLL, the starting points, and the
                                      probability of every scored choice), and fit.json has which data each session
                                      came from
    test_saved_dopamine_fit_matches_the_fit
                                      the same for a fit to dopamine: each session's NLL and hexes scored, and the
                                      value and dopamine at every scored hex add up to each session's NLL

Run with: pytest tests/
"""

import hashlib
import math

import numpy as np
import pytest

from hexmaze import create_empty_hex_maze
from hexmaze_rl import HexMazeTDLearner, load_hierarchical_fit, save_hierarchical_fit


def test_saved_fit_matches_the_fit(tmp_path):
    # Simulate 4 sessions from 2 rats (no_backtrack=False, since a fit assumes the agent could take any move), and
    # fit them with each rat its own group
    maze = create_empty_hex_maze()
    sessions = {}
    for i in range(4):
        trials = HexMazeTDLearner(maze, alpha=0.3, gamma=0.9, beta=5.0, reward_probs=[0.9, 0.5, 0.1],
                                  no_backtrack=False).simulate(start_state=1, n_trials=8)
        sessions[(f"rat {i % 2}", f"session {i}")] = dict(
            maze=maze, trajectories=[trial["path"] for trial in trials], rewards=[trial["reward"] for trial in trials],
        )
    fits = HexMazeTDLearner.fit_choices_hierarchical(
        sessions, groups={key: key[0] for key in sessions}, lam=0.0, n_starts=2, max_iterations=2, max_workers=1,
    )

    # A file for each session, to check fit.json records which one it came from
    data_files = {}
    for _, label in sessions:
        path = tmp_path / "data" / f"{label}.csv"
        path.parent.mkdir(exist_ok=True)
        path.write_text(f"made up data for {label}")
        data_files[label] = path

    folder = tmp_path / "fit"
    save_hierarchical_fit(folder, fits, sessions=sessions, learner_class=HexMazeTDLearner, model_args=dict(lam=0.0),
                          data_files=data_files, group_name="rat", info={"condition": "test"}, max_workers=1)
    saved = load_hierarchical_fit(folder)

    # fit.json: what was fit, and which data each session came from
    assert saved["fit"]["condition"] == "test"
    assert saved["fit"]["learner"] == "HexMazeTDLearner"
    assert saved["fit"]["fit to"] == "choices"
    assert saved["fit"]["parameters"] == {"gamma": "unit", "beta": "positive", "alpha": "unit"}
    for label, path in data_files.items():
        assert saved["fit"]["data"]["files"][label]["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()

    # Each rat's iBIC
    rats = saved["rats"].set_index("rat")
    for rat, fit in fits.items():
        assert rats.loc[rat, "iBIC"] == pytest.approx(fit.ibic)

    # Each session's parameters and NLL
    session_params = saved["session_params"].set_index("session")
    for fit in fits.values():
        for key, values in fit.session_values.items():
            label = key[1]
            np.testing.assert_allclose(session_params.loc[label, fit.param_names].to_numpy(dtype=float), values)
            assert session_params.loc[label, "NLL"] == pytest.approx(fit.session_nll[key])

    # The starting points: 2 per session, and the best one is marked
    starts = saved["starts"]
    assert (starts.groupby("session").size() == 2).all()
    assert (starts.groupby("session")["best"].sum() == 1).all()

    # The probability of every scored choice adds up to each session's NLL
    choices = saved["choices"]
    for fit in fits.values():
        for (rat, label), nll in fit.session_nll.items():
            probabilities = choices[choices["session"] == label]["probability"]
            assert -sum(math.log(p) for p in probabilities) == pytest.approx(nll)
            assert len(probabilities) == session_params.loc[label, "choices scored"]


def test_saved_dopamine_fit_matches_the_fit(tmp_path):
    # Simulate 4 sessions from 2 rats, make up dopamine from a TD(0) learner's values with a known regression, and
    # fit them to the dopamine with each rat its own group
    rng = np.random.default_rng(0)
    maze = create_empty_hex_maze()
    sessions = {}
    for i in range(4):
        trials = HexMazeTDLearner(maze, alpha=0.3, gamma=0.9, beta=5.0, reward_probs=[0.9, 0.5, 0.1],
                                  no_backtrack=False).simulate(start_state=1, n_trials=8)
        trajectories, rewards = [trial["path"] for trial in trials], [trial["reward"] for trial in trials]
        values = HexMazeTDLearner(maze, alpha=0.3, gamma=0.9).dopamine_values(trajectories, rewards)
        dopamine = [0.5 + 2.0 * np.array(trial_values) + rng.normal(0, 0.3, len(trial_values))
                    for trial_values in values]
        sessions[(f"rat {i % 2}", f"session {i}")] = dict(maze=maze, trajectories=trajectories, rewards=rewards,
                                                          dopamine=dopamine)
    fits = HexMazeTDLearner.fit_dopamine_hierarchical(
        sessions, groups={key: key[0] for key in sessions}, lam=0.0, n_starts=1, max_iterations=2, max_workers=1,
    )

    folder = tmp_path / "fit"
    save_hierarchical_fit(folder, fits, sessions=sessions, learner_class=HexMazeTDLearner, model_args=dict(lam=0.0),
                          group_name="rat", max_workers=1)
    saved = load_hierarchical_fit(folder)

    # fit.json says it was fit to dopamine, and there's a dopamine table instead of a choices table
    assert saved["fit"]["fit to"] == "dopamine"
    assert "choices" not in saved

    # Each session's NLL and hexes scored, and the value and dopamine at every scored hex add up to its NLL (the
    # normal density of each hex's dopamine around the predicted dopamine, with the session's own da_sd)
    session_params = saved["session_params"].set_index("session")
    hexes = saved["dopamine"]
    for fit in fits.values():
        for key, nll in fit.session_nll.items():
            label = key[1]
            assert session_params.loc[label, "NLL"] == pytest.approx(nll)
            session_hexes = hexes[hexes["session"] == label]
            assert len(session_hexes) == session_params.loc[label, "hexes scored"]
            residuals = session_hexes["dopamine"] - session_hexes["predicted"]
            sd = session_params.loc[label, "da_sd"]
            assert np.sum(residuals**2 / (2 * sd**2) + np.log(2 * np.pi * sd**2) / 2) == pytest.approx(nll)

    # Each rat's hexes scored is the sum over its sessions
    rats = saved["rats"].set_index("rat")
    for rat, fit in fits.items():
        assert rats.loc[rat, "hexes scored"] == sum(fit.learners[key].hexes_scored_ for key in fit.session_values)
