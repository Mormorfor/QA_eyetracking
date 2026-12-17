"""Cross-validation of the aDDM and GLAM fits: fit on four fifths of each person's trials, then
predict the fifth that was left out.

    python -m src.explorations.drift_diffusion.cv knowqa     # Study 2
    python -m src.explorations.drift_diffusion.cv l1         # Study 1

Run from the repo root. Every aDDM fit is made once per fold, so a run takes about five times as
long as `addm.run_variants`: hours on Study 2, most of a day on Study 1. The fits are saved under
`reports/_cache/drift_diffusion/addm/`, so a stopped run picks up where it left off.

**The folds.** Each person's trials of each group or regime are taken in trial order and dealt out
to the folds in turn, every person starting one fold further on. So every fold holds about a fifth
of every person's trials, and consecutive trials sit in different folds, as with the odd/even split
of Krajbich et al. (2010) and the GLAM paper (Thomas et al. 2019). Each trial is left out once.

**What a fit is allowed to see.** Only the training trials of its fold: the reading habit the
pretend reader's eyes follow, the decision-time bins the score uses, the per-person speed and
noise, and GLAM's worths all come from them. As in `addm.py`, one aDDM fit covers all of a
study's groups or regimes, with one reading habit; GLAM is fitted per group or regime. The held-out trials enter only as settings to
simulate (which letter sat where, the texts' lengths, the question's ease, the values) and as the
real choices and times the simulations are scored against.

**The score** is the one the fits use, on held-out trials: the log-likelihood of each held-out
trial's chosen letter and decision-time decile (deciles of the training trials) under the
simulated copies of the held-out trials of that fold, pooled. Summed over the five folds, every
trial is scored once. Higher is better. Two references make the numbers readable:

* `chance`: every letter and every decile equally likely, `log(1/40)` per trial;
* `training data`: no model, the training trials' own share of trials in each letter-and-decile
  cell, smoothed as the model scores are. A model that gets near it reproduces the group's choices
  and times as well as the data themselves can.

GLAM is scored the same way, from its simulated choices and times, and also on its exact
likelihood (`loglik_exact`, choice and decision time in seconds), which compares GLAM models with
each other but not with the aDDM.

**What some models are handed** (`given`). Cross-validation does not stop a model being told the
answer by its inputs:

* the aDDM values in Study 1 and partial knowledge are built from each trial's own response (the
  chosen answer is worth the most), held out or not, except in `fixed_order`;
* `replay` and `replay_trim` replay each trial's own eye movements, which end at its press;
* GLAM uses each trial's own gaze shares, which include the looking that goes with the choice.

Their scores are kept and marked; they do not measure prediction in the same sense.

`kr_eyes` and `kr_eyes_theta_fit` are left out: their eyes are learned inside `addm.make_sims`
from the very trials being simulated, so held-out trials would teach the model their own gaze.

The score compares each held-out trial with the pooled simulations of its fold, not with its own
simulated copies; the same holds for the in-sample scores in `addm.py`.
"""

from __future__ import annotations

import sys
import time
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import columns as Con
from src.lib.plotting.output import save_output
from src.explorations.drift_diffusion import addm as A
from src.explorations.drift_diffusion import gaze_process as G
from src.explorations.drift_diffusion import glam
from src.explorations.drift_diffusion.data import (
    CONDITION, CONDITION_ORDER, GAZE_COLS, KEYS, LABELS, load_fixations, load_layout, load_trials, usable,
)
from src.explorations.drift_diffusion.signatures import ANALYSIS

N_FOLDS = 5
TEST_SEED = 700_000  # held-out trials are simulated with seeds of their own
GLAM_DRAWS = 20      # simulated copies of every held-out trial for GLAM's binned score
SKIP = {"kr_eyes", "kr_eyes_theta_fit"}  # see the module docstring
REPLAYS = {"replay", "replay_trim"}
PID = Con.PARTICIPANT_ID
LABEL_INDEX = {l: i for i, l in enumerate(LABELS)}


# --- Folds, targets and references -----------------------------------------------------------------

def assign_folds(tr: pd.DataFrame, n_folds: int = N_FOLDS) -> np.ndarray:
    """The fold (0 to `n_folds - 1`) of every row of `tr`: each person's trials of each group or
    regime, in trial order, dealt out to the folds in turn, each person starting one fold further
    on than the one before."""
    pid, tid = KEYS
    order = tr.sort_values([CONDITION, pid, tid], kind="stable")
    rank = order.groupby([CONDITION, pid], sort=False).cumcount().to_numpy()
    person = order.groupby([CONDITION, pid], sort=True).ngroup().to_numpy()
    fold = pd.Series((rank + person) % n_folds, index=order.index)
    return fold.reindex(tr.index).to_numpy()


def held_out_target(train: pd.DataFrame, test: pd.DataFrame, objective: str = "choice") -> dict:
    """The cells of the held-out trials `test` for the score `objective` (`addm.OBJECTIVES`), on
    the bins of the training trials `train`: the decision-time bins, and where the score uses them
    the quartiles of the chosen answer's share of looking and of the number of answer visits. The
    held-out trials' numbers are read as `addm._target` reads them."""
    t = A._target(train, objective)
    _, use_share, use_last, use_visits = A.OBJECTIVES[objective]
    label = test["chosen"].map(LABEL_INDEX).to_numpy()
    share = test[GAZE_COLS].to_numpy()[np.arange(len(test)), label] if use_share else None
    last = (test["last_answer"] == test["chosen"]).to_numpy().astype(int) if use_last else None
    visits = test["n_answer_visits"].to_numpy() if use_visits else None
    return {**t, "cells": A._cells(label, test["decision_ms"].to_numpy(float), share, last, t, visits)}


def reference_scores(train: pd.DataFrame, test: pd.DataFrame, objective: str = "choice") -> dict:
    """The two references on the held-out trials, for the score `objective`: chance (every cell
    a trial with a decision can fall in equally likely), and the training trials' own cell
    frequencies, smoothed as `addm._loglik` smooths the simulated ones."""
    t_train, t_test = A._target(train, objective), held_out_target(train, test, objective)
    counts = np.bincount(t_train["cells"], minlength=t_train["n_cells"])
    p = (counts + 0.5) / (counts.sum() + 0.5 * t_train["n_cells"])
    return {"chance": len(test) * np.log(1 / (t_test["n_cells"] - 1)),
            "training data": float(np.log(p[t_test["cells"]]).sum())}


def _score_sims(t: dict, label: np.ndarray, rt_ms: np.ndarray) -> float:
    """`t`'s held-out trials scored against simulated choices (`label`, -1 for none) and times."""
    return A._loglik(t, A._cells(label, rt_ms, None, None, t))


# --- The aDDM ----------------------------------------------------------------------------------------

def _given_addm(spec: dict, cond: str) -> str:
    given = []
    if cond in A.KNOWS and spec["values"] != "fixed_order":
        given.append("the choice (values built from it)")
    if spec["gaze"] == "replay":
        given.append("the real eyes")
    return "; ".join(given)


def addm_cv(fix: pd.DataFrame, trials: pd.DataFrame, layout: pd.DataFrame, dataset_key: str, *,
            variants=None, n_folds: int = N_FOLDS, n_reps: Optional[int] = None, n_reps_person: int = 30,
            seed: int = 0, rerun: bool = False, verbose: bool = True) -> pd.DataFrame:
    """Every aDDM variation, fitted on the training trials of each fold and scored on its held-out
    trials, with the two references. One row per fold, group or regime, and model. The fits are
    cached as in `addm.run_variants`, under names that carry the fold."""
    conds = CONDITION_ORDER[dataset_key]
    n_reps = n_reps or (2 if dataset_key == "l1" else 20)
    visits = G.load_visits(fix, trials, layout)
    tr = A.trial_items(usable(trials), dataset_key)
    # A question's ease comes from Study 1's accuracy at it, never from the trial's own answer, so
    # it is worked out once over all of the study's trials.
    tr = tr.assign(ease=A.item_ease(tr, dataset_key))
    per = {c: tr[tr[CONDITION] == c].reset_index(drop=True) for c in conds}
    per = {c: per[c].assign(fold=assign_folds(per[c], n_folds)) for c in conds}
    vis_c = {c: visits.merge(per[c][KEYS], on=KEYS) for c in conds}
    data_c = {c: A.with_visit_dwell(per[c], vis_c[c]).reset_index(drop=True) for c in conds}
    for c in conds:
        assert (data_c[c][KEYS].to_numpy() == per[c][KEYS].to_numpy()).all(), f"{c}: the trial tables fell out of order"
    layout_digest = A._table_digest(layout)
    names =[v for v in (variants or list(A.VARIANTS)) if v not in SKIP]
    if verbose and SKIP & set(variants or A.VARIANTS):
        print(f"  left out, their eyes are learned from the trials they simulate: {', '.join(sorted(SKIP))}")

    rows = []
    for k in range(n_folds):
        start = time.perf_counter()
        train = {c: per[c][per[c]["fold"] != k].reset_index(drop=True) for c in conds}
        test = {c: per[c][per[c]["fold"] == k].reset_index(drop=True) for c in conds}
        train_d = {c: data_c[c][data_c[c]["fold"] != k].reset_index(drop=True) for c in conds}
        test_d = {c: data_c[c][data_c[c]["fold"] == k].reset_index(drop=True) for c in conds}
        train_vis = {c: vis_c[c].merge(train[c][KEYS], on=KEYS) for c in conds}
        habit = G.fit_habit(pd.concat(train_vis.values(), ignore_index=True))
        targets = {c: held_out_target(train_d[c], test_d[c]) for c in conds}
        for c in conds:
            for ref, ll in reference_scores(train_d[c], test_d[c]).items():
                rows.append({"fold": k, CONDITION: c, "family": "reference", "model": ref, "loglik": ll,
                             "n_trials": len(test_d[c]), "n_free": 0, "given": ""})

        def inputs(name, spec):
            return {"dataset": dataset_key, "variant": name, "spec": spec, "group": list(conds), "n_reps": n_reps,
                    "seed": seed, "code": A._CODE_DIGEST[spec["gaze"] == "active"], "layout": layout_digest,
                    "fold": k, "n_folds": n_folds,
                    "data": {c: A._table_digest(train_d[c]) for c in conds},
                    "visits": {c: A._table_digest(train_vis[c]) for c in conds},
                    # Read only where the values come from the guesses (`addm._guess_counts` keeps it).
                    "guess": A._table_digest(A._guess_counts().reset_index()) if spec["values"] == "guess" else None}

        def cache_name(name):
            return f"{dataset_key}__cv{k + 1}of{n_folds}__{name}__{'+'.join(c.replace(' ', '-') for c in conds)}"

        fold_fits = {}
        for name in names:
            spec = A.spec_of(name)
            if spec["values"] == "fixed_order" and not any(c in A.KNOWS for c in conds):
                continue
            if spec["values"] == "low_none" and "no knowledge" not in conds:
                continue
            spec = {**spec, "free": [p for p in spec["free"] if p not in A.R_KEYS or any(c in A.KNOWS for c in conds)]}
            if spec["per_person"]:
                if spec["per_person"] not in fold_fits:
                    raise ValueError(f"{name} builds on {spec['per_person']!r}: include that variation, before it")
                group_fit = fold_fits[spec["per_person"]]
                p_inputs = {**inputs(name, spec), "n_reps_person": n_reps_person,
                            "group_fit": {p: float(group_fit[p]) for p in ["d", "sigma", *A.DEFAULTS]}}
                people = A._cached(cache_name(name), p_inputs,
                                   lambda: A.fit_per_person(spec, group_fit, train_d, visits, layout, habit,
                                                            n_reps=n_reps_person,
                                                            seed=seed + 10_000 + 1_000_000 * (k + 1)),
                                   rerun=rerun, verbose=verbose)
                ll = _per_person_held_out(spec, group_fit, people, test_d, visits, layout, habit, targets,
                                          n_reps=n_reps_person, seed=TEST_SEED + 50_000 + 1_000_000 * k)
                for c in conds:
                    rows.append({"fold": k, CONDITION: c, "family": "aDDM", "model": name, "loglik": ll[c],
                                 "n_trials": len(test_d[c]),
                                 "n_free": group_fit["n_free"] - 2 + 2 * people[PID].nunique(),
                                 "given": _given_addm(spec, c)})
                continue
            sims = {c: A.make_sims(train[c], visits, layout, habit, n_reps=n_reps, gaze=spec["gaze"],
                                   cut_ms=spec["cut_ms"], values=spec["values"], seed=seed + 101 * ci + 1_000 * (k + 1))
                    for ci, c in enumerate(conds)}
            starts = []
            if spec["start_from"]:
                if spec["start_from"] not in fold_fits:
                    raise ValueError(f"{name} starts from {spec['start_from']!r}: include that variation, before it")
                starts = A.starts_of(spec, fold_fits[spec["start_from"]])
            f = A._cached(cache_name(name), {**inputs(name, spec), "starts": starts},
                          lambda: A.fit(spec, sims, train_d, starts), rerun=rerun, verbose=verbose)
            fold_fits[name] = f
            for ci, c in enumerate(conds):
                test_sims = A.make_sims(test[c], visits, layout, habit, n_reps=n_reps, gaze=spec["gaze"],
                                        cut_ms=spec["cut_ms"], values=spec["values"],
                                        seed=TEST_SEED + 101 * ci + 1_000 * k)
                out = A.simulate(test_sims, f, spec)
                rows.append({"fold": k, CONDITION: c, "family": "aDDM", "model": name,
                             "loglik": _score_sims(targets[c], out["choice"], out["rt_ms"]),
                             "n_trials": len(test_d[c]), "n_free": f["n_free"], "given": _given_addm(spec, c)})
        if verbose:
            print(f"  fold {k + 1} of {n_folds}: {len(names)} variations in {time.perf_counter() - start:.0f} s")
    return pd.DataFrame(rows)


def _per_person_held_out(spec: dict, group_fit: dict, people: pd.DataFrame, test: dict, visits: pd.DataFrame,
                         layout: pd.DataFrame, habit: dict, targets: dict, *, n_reps: int, seed: int) -> dict:
    """A per-person variation on the held-out trials (`test`, one table per group or regime), per
    group or regime: each person's held-out trials simulated at the speed and noise fitted to their
    own training trials, and scored against those simulations, as `addm.loglik_fresh_per_person`
    scores them."""
    person_spec = A._person_spec(spec, group_fit)
    fitted = people.drop_duplicates(PID).set_index(PID)
    for c, test_c in test.items():
        assert test_c[PID].isin(fitted.index).all(), f"{c}: a held-out trial's person has no fit on the training trials"
    total = {c: 0.0 for c in test}
    for pid, _, sims in A._person_sims(spec, test, visits, layout, habit, n_reps=n_reps, seed=seed):
        p = {**person_spec["fixed"], "d": fitted.at[pid, "d"], "sigma": fitted.at[pid, "sigma"]}
        for c in sims:
            out = A.simulate(sims[c], p, person_spec)
            t = targets[c]
            mine = {**t, "cells": t["cells"][(test[c][PID] == pid).to_numpy()]}
            total[c] += _score_sims(mine, out["choice"], out["rt_ms"])
    return total


# --- GLAM --------------------------------------------------------------------------------------------

def glam_cv(trials: pd.DataFrame, dataset_key: str, *, n_folds: int = N_FOLDS, n_draws: int = GLAM_DRAWS,
            seed: int = 0, verbose: bool = True) -> pd.DataFrame:
    """GLAM with and without gaze, pooled and per person, fitted on the training trials of each
    fold and scored on its held-out trials: on the binned score the aDDM uses (`loglik`) and on
    GLAM's exact likelihood (`loglik_exact`). As in `glam.fit_people`, a person's fit holds the
    worths at the pooled fit of the same fold."""
    rows = []
    for ci, c in enumerate(CONDITION_ORDER[dataset_key]):
        d = usable(trials[trials[CONDITION] == c]).reset_index(drop=True)
        d = d.assign(fold=assign_folds(d, n_folds))
        for k in range(n_folds):
            train, test = d[d["fold"] != k].reset_index(drop=True), d[d["fold"] == k].reset_index(drop=True)
            t = held_out_target(train, test)
            for model, fixed in glam.MODELS.items():
                f = glam.fit_glam(train, fixed, verbose=False)
                p = {q: f[q] for q in glam.PARAMS}
                sim = glam.simulate(test, p, n_draws=n_draws, seed=seed + 101 * ci + 1_000 * k)
                rows.append({"fold": k, CONDITION: c, "family": "GLAM", "model": model,
                             "loglik": _score_sims(t, sim["sim_choice"].map(LABEL_INDEX).to_numpy(),
                                                   sim["sim_rt_s"].to_numpy() * 1000),
                             "loglik_exact": glam.trial_loglik(p, *glam._arrays(test)).sum(),
                             "n_trials": len(test), "n_free": f["n_free"], "given": "the real gaze shares"})
                worths = {r: f[r] for r in ["r_B", "r_C", "r_D"]}
                binned, exact, n_people = 0.0, 0.0, 0
                for j, (pid, tp) in enumerate(test.groupby(PID, sort=True)):
                    try:
                        fp = glam.fit_glam(train[train[PID] == pid], {**worths, **fixed}, verbose=False)
                    except RuntimeError as e:
                        raise RuntimeError(f"{c} / {model} / fold {k + 1} / participant {pid}: {e}") from e
                    pp = {q: fp[q] for q in glam.PARAMS}
                    sim = glam.simulate(tp, pp, n_draws=n_draws, seed=seed + 50_000 + 101 * ci + 1_000 * k + j)
                    mine = {**t, "cells": t["cells"][(test[PID] == pid).to_numpy()]}
                    binned += _score_sims(mine, sim["sim_choice"].map(LABEL_INDEX).to_numpy(), sim["sim_rt_s"].to_numpy() * 1000)
                    exact += glam.trial_loglik(pp, *glam._arrays(tp)).sum()
                    n_people += 1
                rows.append({"fold": k, CONDITION: c, "family": "GLAM", "model": f"{model}, per person",
                             "loglik": binned, "loglik_exact": exact, "n_trials": len(test),
                             "n_free": 3 + (f["n_free"] - 3) * n_people, "given": "the real gaze shares"})
            if verbose:
                print(f"  GLAM / {c}: fold {k + 1} of {n_folds} done")
    return pd.DataFrame(rows)


# --- Summary, figure, run ----------------------------------------------------------------------------

def summarise(folds: pd.DataFrame) -> pd.DataFrame:
    """One row per group or regime and model: the held-out log-likelihood summed over the folds,
    per trial, and per trial above chance and against the training-data reference."""
    keys = [CONDITION, "family", "model", "given"]
    agg = {"loglik": "sum", "n_trials": "sum", "n_free": "mean"}
    if "loglik_exact" in folds:
        agg["loglik_exact"] = lambda s: s.sum(min_count=1)
    s = folds.groupby(keys, sort=False, dropna=False).agg(agg).reset_index()
    n_folds = folds.groupby(keys, sort=False, dropna=False)["fold"].nunique().to_numpy()
    assert (n_folds == folds["fold"].nunique()).all(), "a model is missing a fold"
    s["per_trial"] = s["loglik"] / s["n_trials"]
    ref = s[s["family"] == "reference"].pivot(index=CONDITION, columns="model", values="per_trial")
    s["above_chance_per_trial"] = s["per_trial"] - s[CONDITION].map(ref["chance"])
    s["vs_training_data_per_trial"] = s["per_trial"] - s[CONDITION].map(ref["training data"])
    return s


def plot_cv(scores: pd.DataFrame, folds: pd.DataFrame, *, dataset_key: str, save: Optional[bool] = None) -> pd.DataFrame:
    """Held-out log-likelihood per trial above chance, one panel per group or regime: a dot per
    model (aDDM blue, GLAM orange; hollow where the model is handed the choice or the real eyes),
    the training-data reference as a dashed line, chance at 0."""
    conds = CONDITION_ORDER[dataset_key]
    models = scores[scores["family"] != "reference"]
    order = (models.groupby(["family", "model"], sort=False)["above_chance_per_trial"].mean()
             .sort_values().index.tolist())
    fig, axes = plt.subplots(1, len(conds), figsize=(5.2 * len(conds), 0.24 * len(order) + 1.6), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, c in zip(axes, conds):
        sc = models[models[CONDITION] == c].set_index(["family", "model"])
        for y, key in enumerate(order):
            if key not in sc.index:
                continue
            r = sc.loc[key]
            colour = "#1f5fa8" if key[0] == "aDDM" else "#e0782b"
            ax.scatter(r["above_chance_per_trial"], y, s=36, zorder=3, edgecolor=colour,
                       facecolor="none" if r["given"] else colour, linewidth=1.5)
        ref = scores[(scores[CONDITION] == c) & (scores["model"] == "training data")]["above_chance_per_trial"].iloc[0]
        ax.axvline(ref, color="0.35", ls="--", lw=1.2)
        ax.axvline(0, color="0.6", lw=1)
        ax.set_title(f"{c} (dashed: training data)", fontsize=11)
        ax.set_xlabel("held-out log-likelihood per trial, above chance")
        ax.grid(axis="x", color="0.92")
    axes[0].set_yticks(range(len(order)), [f"{m} ({fam})" for fam, m in order], fontsize=8)
    fig.suptitle(f"{dataset_key}: {folds['fold'].nunique()}-fold cross-validation, each trial scored once "
                 f"(hollow: handed the choice or the real eyes)", fontsize=11)
    fig.tight_layout()
    save_output(fig, analysis=ANALYSIS, plot="model_cv", tables={"scores": scores, "folds": folds}, save=save,
                dataset=dataset_key)
    return scores


def run(dataset_key: str, *, variants=None, save: Optional[bool] = True, rerun: bool = False) -> dict:
    """GLAM, then every aDDM variation, cross-validated on one study; the table and the figure."""
    print(f"\n=== {dataset_key}: {N_FOLDS}-fold cross-validation ===")
    fix = load_fixations(dataset_key)
    trials = load_trials(dataset_key, fix)
    layout = load_layout(dataset_key)
    print("GLAM:")
    g = glam_cv(trials, dataset_key)
    print("aDDM:")
    a = addm_cv(fix, trials, layout, dataset_key, variants=variants, rerun=rerun)
    folds = pd.concat([a, g], ignore_index=True)
    scores = summarise(folds)
    plot_cv(scores, folds, dataset_key=dataset_key, save=save)
    with pd.option_context("display.width", 200, "display.max_rows", 200):
        print(scores[[CONDITION, "family", "model", "per_trial", "above_chance_per_trial",
                      "vs_training_data_per_trial", "n_free", "given"]].round(3).to_string(index=False))
    return {"folds": folds, "scores": scores}


if __name__ == "__main__":
    for key in sys.argv[1:] or ["knowqa", "l1"]:
        run(key)
