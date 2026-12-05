"""
saving.py

Save a hierarchical fit (from fit_hierarchical, or a learner's fit_choices_hierarchical or fit_dopamine_hierarchical)
as plain files (CSV and JSON), and load it back. Plain files still open after the code changes (a pickle of the fit
doesn't), and they say which code and data made the fit, so we can tell when a fit is out of date.

save_hierarchical_fit writes one folder per fit:
    fit.json                what was fit: the learner and its model arguments (as text), what it was fit to (choices or
                            dopamine, for a hex learner), each fitted parameter and its kind ("unit", "positive" or
                            "real", see optimize.py), whether it was cross validated, the git commit (and whether src/
                            had changes that weren't committed yet), the versions of Python, hexmaze_rl, hexmaze and the
                            other packages it ran with, the file each session came from with a hash of its contents (so
                            we can tell if a file changed later), and anything else we pass in `info` (e.g. the fit
                            settings)
    {group_name}s.csv       one row per group (e.g. rats.csv, one row per rat): iBIC, log marginal likelihood,
                            held-out NLL (with cross validation), sessions, whether it converged, and how many EM
                            iterations it took. With the sessions, also the choices scored and p(choice) (or for a
                            fit to dopamine, the hexes scored)
    group_params.csv        one row per group and parameter: the group median, 5th and 95th percentiles (normal
                            units), and the group mean and sd (unbounded numbers, see HierarchicalFit.group_params)
    session_params.csv      one row per session: each parameter, the NLL, the held-out NLL (with cross validation),
                            and how well the session pins down each parameter: its posterior sd (unbounded numbers)
                            and the 95% interval that gives (normal units), and whether its Hessian had to be
                            clipped (see _fit_session in hierarchical.py). With the sessions, also the choices
                            scored and p(choice) (or for a fit to dopamine, the hexes scored)
    session_posteriors.csv  one row per session and pair of parameters: the Hessian, the posterior covariance (its
                            inverse), and the posterior correlation, all in unbounded numbers. The diagonal says how
                            well the session pins down each parameter, and a strong correlation means two
                            parameters trade off (raising one and moving the other fits about as well)
    starts.csv              one row per session and starting point on the first EM iteration (the only one with
                            several): where it started and ended up, the objective it reached, whether the optimizer
                            converged, how many times it evaluated the objective, and whether it was the best (the
                            one the fit kept). Starting points that end up at different objectives mean the
                            likelihood has local optima
    history.csv             one row per group and EM iteration: the log marginal likelihood, how much the group
                            parameters changed (to check that EM converged), and each parameter's group mean and sd
                            after that iteration (unbounded numbers, to see which parameters are still moving)
    choices.csv             (only with the sessions, for hex learners) one row per scored choice: the trial (counting
                            from 0), the hex the rat came from, the hex it chose from, the hex it moved to, and the
                            probability the model gave that move (with the session at its own fitted parameters)
    dopamine.csv            (only with the sessions, for a fit to dopamine) one row per scored hex: the trial and step
                            (counting from 0), the hex, the value of the state the rat was in there, the dopamine,
                            and the dopamine the regression predicts (with the session at its own fitted parameters)

p(choice) = exp(-NLL / choices scored), the geometric mean of the probability of each choice.

"Unbounded numbers" are the numbers the optimizer and the group distribution work in: the logit of a parameter
between 0 and 1, the log of a parameter above 0, and a parameter that can be any number as it is (see optimize.py).
Each session's posterior is approximately normal in these numbers (the Laplace approximation), centered on its fitted
parameters with covariance inverse(Hessian).

Each session is written by its label: the last part of its key if the key is a tuple (e.g. the epoch name, for keys
like (rat, epoch name)), or the key itself.
"""

import datetime
import hashlib
import json
import os
import platform
import subprocess
import warnings
from concurrent.futures import ProcessPoolExecutor
from importlib import metadata
from pathlib import Path

import numpy as np
import pandas as pd
import scipy

from .optimize import _FROM_UNBOUNDED, _TO_UNBOUNDED

__all__ = ["save_hierarchical_fit", "load_hierarchical_fit"]

# The repo this package lives in (if it's a git checkout), to save which commit made a fit
_REPO = Path(__file__).resolve().parents[3]

# The parts of a session a hex learner's choice_nll and dopamine_nll use
_SESSION_FIELDS = {
    "choices": ["trajectories", "rewards", "replayed_hexes", "swept_hexes", "mazes", "trials_per_block"],
    "dopamine": ["trajectories", "rewards", "dopamine", "replayed_hexes", "mazes", "trials_per_block"],
}


def _session_label(key):
    """Get the label a session is written as: the last part of its key if it's a tuple, or the key itself."""
    return key[-1] if isinstance(key, tuple) else key


def _describe(model_args):
    """Get model arguments as text: each rule (or other object) as its class name."""
    def as_text(value):
        if isinstance(value, (list, tuple)):
            return [as_text(item) for item in value]
        if value is None or isinstance(value, (bool, int, float, str)):
            return value
        return type(value).__name__
    return {name: as_text(value) for name, value in model_args.items()}


def _code():
    """
    Get which code is running: the git commit and whether src/ has changes that aren't committed yet (if this
    package is a git checkout), and the versions of this package and of hexmaze.
    """
    code = {"commit": None, "src changed since commit": None}
    if (_REPO / ".git").exists():
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=_REPO, capture_output=True, text=True)
        changed = subprocess.run(["git", "status", "--porcelain", "src"], cwd=_REPO, capture_output=True, text=True)
        code = {"commit": commit.stdout.strip() or None, "src changed since commit": bool(changed.stdout.strip())}
    # The versions of this package and of hexmaze (installed as hex-maze-rl and hex-maze-neuro)
    for name, package in [("hexmaze_rl version", "hex-maze-rl"), ("hexmaze version", "hex-maze-neuro")]:
        try:
            code[name] = metadata.version(package)
        except metadata.PackageNotFoundError:
            code[name] = None
    return code


def _environment():
    """Get the versions of Python and the packages the fit ran with."""
    return {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
            "pandas": pd.__version__, "platform": platform.platform()}


def _data(data_files):
    """
    Get the folder the session files are in (relative to the repo if it's in it) and, for each session, its file
    (relative to that folder) and the sha256 hash of its contents.
    """
    paths = {label: Path(path).resolve() for label, path in data_files.items()}
    folder = Path(os.path.commonpath([path.parent for path in paths.values()]))
    files = {}
    # Loop through sessions to hash each one's file
    for label, path in paths.items():
        files[label] = {"file": str(path.relative_to(folder)),
                        "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    shown_folder = folder.relative_to(_REPO) if folder.is_relative_to(_REPO) else folder
    return {"folder": str(shown_folder), "files": files}


def _replay_session(job):
    """
    Replay one session at its fitted parameters (run in its own process): get the probability of each scored choice
    for a fit to choices, or the value, dopamine and predicted dopamine at each scored hex for a fit to dopamine.
    """
    learner, data, fit_to, score_at, fit_nll = job
    # Don't show the warnings from the data (e.g. tracking errors) again (the fit already did)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if fit_to == "dopamine":
            nll, rows = learner.dopamine_nll(**data, record=True)
        else:
            nll, rows = learner.choice_nll(**data, record=True, score_at=score_at)
    # Replaying the session should give the same NLL as the fit
    if not np.isclose(nll, fit_nll):
        raise ValueError(f"Replaying the session gave an NLL of {nll}, but the fit found {fit_nll}")
    if fit_to == "dopamine":
        return rows
    return [{"trial": choice["trial"], "entry": choice["entry"], "hex": choice["hex"], "choice": choice["choice"],
             "probability": choice["probability"]} for choice in rows]


def save_hierarchical_fit(folder, fits, sessions=None, learner_class=None, model_args=None, data_files=None,
                          group_name="group", info=None, code=True, max_workers=None):
    """
    Save a hierarchical fit as plain files (see the module docstring), in its own folder.

    Parameters:
        folder (str or Path): Where to save it (made if it doesn't exist)
        fits (dict or HierarchicalFit): {group: HierarchicalFit} from a fit with groups, or one HierarchicalFit
        sessions (dict, optional): {session key: session}, the data the fit was fit to (the same dict passed to
            fit_choices_hierarchical or fit_dopamine_hierarchical). With these, we also save each session's choices
            scored and p(choice), and the probability of every scored choice (choices.csv), or for a fit to dopamine,
            each session's hexes scored and the value and dopamine at every scored hex (dopamine.csv). This replays
            every session, so it takes a while
        learner_class (type, optional): The learner that was fit, saved by name to fit.json
        model_args (dict, optional): The arguments the learner was fit with (e.g. lam, score_at, choice_rules),
            saved to fit.json as text. score_at is also how the choices are scored
        data_files (dict, optional): {session label: the file it came from}, to save which file each session came
            from and a hash of its contents
        group_name (str): What to call the group column (e.g. "rat"). The table with one row per group is named
            after it (e.g. rats.csv)
        info (dict, optional): Anything else to save to fit.json (e.g. the fit settings)
        code (bool): Whether to save the git commit and package version that's running. Leave this False for a fit
            made earlier (e.g. picked up from a checkpoint), since we don't know which code made it
        max_workers (int or None): How many sessions to replay at once (with the sessions).
            1 replays them one at a time, and None uses one process per core
    """
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    # A fit without groups is one group
    if hasattr(fits, "session_values"):
        fits = {"all": fits}
    model_args = model_args or {}
    first = next(iter(fits.values()))
    names, kinds = first.param_names, first.kinds
    cross_validated = first.held_out_nll is not None

    # What a hex learner was fit to: its fitted learners have hexes_scored_ from fit_dopamine_hierarchical, or
    # choices_scored_ from fit_choices_hierarchical (a fit from fit_hierarchical has no learners)
    learners = [learner for fit in fits.values() for learner in fit.learners.values()]
    fit_to = None
    if learners:
        fit_to = "dopamine" if hasattr(learners[0], "hexes_scored_") else "choices"

    # How many choices (or hexes, for a fit to dopamine) each session scored (with the sessions, from its fitted
    # learner)
    scored = {}
    if sessions is not None:
        scored = {key: learner.hexes_scored_ if fit_to == "dopamine" else learner.choices_scored_
                  for fit in fits.values() for key, learner in fit.learners.items()}

    groups, group_params, session_params, session_posteriors, starts, history = [], [], [], [], [], []
    # Loop through groups to get the rows for each one
    for group, result in fits.items():
        held_out = result.held_out_nll or {}
        row = {group_name: group, "iBIC": result.ibic, "log marginal likelihood": result.log_marginal_likelihood,
               "held-out NLL": sum(held_out.values()) if cross_validated else np.nan,
               "sessions": len(result.session_values)}
        if scored and fit_to == "dopamine":
            row["hexes scored"] = sum(scored[key] for key in result.session_values)
        elif scored:
            n_choices = sum(scored[key] for key in result.session_values)
            row["choices scored"] = n_choices
            row["p(choice)"] = np.exp(-sum(result.session_nll.values()) / n_choices)
        groups.append({**row, "converged": result.converged, "iterations": result.n_iterations})
        group_params.append(result.group_params().rename_axis("parameter").reset_index().assign(**{group_name: group}))

        # Loop through sessions to get each one's parameters and posterior
        for key, values in result.session_params().iterrows():
            label = _session_label(key)
            # The session's posterior covariance and sd (unbounded numbers), from its Hessian
            covariance = np.linalg.inv(result.session_hessian[key])
            sd = np.sqrt(np.diag(covariance))
            uncertainty = {}
            # Loop through parameters to get each one's posterior sd and 95% interval
            for name, kind, spread in zip(names, kinds, sd):
                center = _TO_UNBOUNDED[kind](values[name])
                uncertainty[f"{name} sd (unbounded)"] = spread
                uncertainty[f"{name} 95% low"] = _FROM_UNBOUNDED[kind](center - 1.96 * spread)
                uncertainty[f"{name} 95% high"] = _FROM_UNBOUNDED[kind](center + 1.96 * spread)
            row = {group_name: group, "session": label, **values.to_dict(), "NLL": result.session_nll[key]}
            if scored and fit_to == "dopamine":
                row["hexes scored"] = scored[key]
            elif scored:
                row["choices scored"] = scored[key]
                row["p(choice)"] = np.exp(-result.session_nll[key] / scored[key])
            row["held-out NLL"] = held_out.get(key, np.nan)
            session_params.append({**row, **uncertainty, "Hessian clipped": result.hessian_clipped[key]})

            correlation = covariance / np.outer(sd, sd)
            # Loop through every pair of parameters to save the Hessian and what it says about the posterior
            for i, name in enumerate(names):
                for j, other in enumerate(names):
                    session_posteriors.append({
                        group_name: group, "session": label, "parameter": name, "other parameter": other,
                        "Hessian": result.session_hessian[key][i, j], "covariance": covariance[i, j],
                        "correlation": correlation[i, j],
                    })

        # Loop through sessions and their starting points on the first EM iteration to save each one
        for key, session_starts in (result.first_iteration_starts or {}).items():
            best = min(range(len(session_starts)), key=lambda i: session_starts[i]["objective"])
            for i, start in enumerate(session_starts):
                starts.append({
                    group_name: group, "session": _session_label(key), "start": i, "best": i == best,
                    "objective": start["objective"], "converged": start["converged"],
                    "evaluations": start["evaluations"],
                    **{f"{name} start": value for name, value in zip(names, start["start"])},
                    **{f"{name} end": value for name, value in zip(names, start["values"])},
                })

        # Loop through EM iterations to save how the group distribution moved (its mean is the first row of the
        # effects, the intercept)
        for step in result.history:
            history.append({
                group_name: group, "iteration": step["iteration"],
                "log marginal likelihood": step["log_marginal_likelihood"], "change": step["change"],
                **{f"{name} mean (unbounded)": mean for name, mean in zip(names, step["group_effects"][0])},
                **{f"{name} sd (unbounded)": spread for name, spread in zip(names, step["group_sd"])},
            })

    def write(rows, file, first_columns):
        """Write a table, with the columns that say what each row is first."""
        table = pd.DataFrame(rows) if isinstance(rows, list) else rows
        columns = first_columns + [column for column in table.columns if column not in first_columns]
        table[columns].to_csv(folder / file, index=False)

    write(groups, f"{group_name}s.csv", [group_name])
    write(pd.concat(group_params), "group_params.csv", [group_name, "parameter"])
    write(session_params, "session_params.csv", [group_name, "session"])
    write(session_posteriors, "session_posteriors.csv", [group_name, "session", "parameter", "other parameter"])
    write(history, "history.csv", [group_name, "iteration"])
    if starts:
        write(starts, "starts.csv", [group_name, "session", "start"])

    # Replay each session at its own parameters to get the probability of each choice (or the value and dopamine at
    # each hex, for a fit to dopamine)
    if sessions is not None:
        score_at = model_args.get("score_at", "steps")
        keys = [(group, key) for group, result in fits.items() for key in result.learners]
        jobs = [(fits[group].learners[key], {field: sessions[key].get(field) for field in _SESSION_FIELDS[fit_to]},
                 fit_to, score_at, fits[group].session_nll[key]) for group, key in keys]
        if max_workers == 1:
            replays = [_replay_session(job) for job in jobs]
        else:
            with ProcessPoolExecutor(max_workers=max_workers) as pool:
                replays = list(pool.map(_replay_session, jobs))
        rows = pd.concat([pd.DataFrame(rows).assign(**{group_name: group, "session": _session_label(key)})
                          for (group, key), rows in zip(keys, replays)])
        if fit_to == "dopamine":
            write(rows, "dopamine.csv", [group_name, "session"])
        else:
            # The first step of a trial has no hex the rat came from, so keep entry as whole numbers with blanks
            write(rows.astype({"entry": "Int64"}), "choices.csv", [group_name, "session"])

    fit_info = {
        **(info or {}),
        "learner": learner_class.__name__ if learner_class is not None else None,
        "model args": _describe(model_args), "fit to": fit_to, "parameters": dict(zip(names, kinds)),
        "group name": group_name, "cross validated": cross_validated,
        "code": _code() if code else None, "environment": _environment(),
        "saved": datetime.datetime.now().isoformat(timespec="seconds"),
        "data": _data(data_files) if data_files else None,
    }
    with open(folder / "fit.json", "w") as f:
        json.dump(fit_info, f, indent=2)


def load_hierarchical_fit(folder):
    """
    Load a fit saved by save_hierarchical_fit.

    Returns:
        dict: {"fit": what's in fit.json, and one DataFrame per table, named after its file (e.g.
            "session_params")}
    """
    folder = Path(folder)
    with open(folder / "fit.json") as f:
        fit = {"fit": json.load(f)}
    # Loop through the tables to load each one
    for path in sorted(folder.glob("*.csv")):
        fit[path.stem] = pd.read_csv(path)
    # The first step of a trial has no hex the rat came from, so keep entry as whole numbers with blanks
    if "choices" in fit:
        fit["choices"]["entry"] = fit["choices"]["entry"].astype("Int64")
    return fit
