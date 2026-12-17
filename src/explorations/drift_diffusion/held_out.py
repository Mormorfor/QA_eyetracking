"""The aDDM fitted on part of each person's trials and judged on trials it never saw, and the
answers' values read off those trials.

    python -m src.explorations.drift_diffusion.held_out knowqa     # Study 2
    python -m src.explorations.drift_diffusion.held_out l1         # Study 1

Run from the repo root. The fits take about half an hour per study and are saved under
`reports/_cache/drift_diffusion/addm/`, as in `addm.py`.

**Three parts.** Each person's trials of each group or regime are taken in trial order and dealt
out in turn: three to training, one to validation, one to test, each person starting one place
further on (`cv.assign_folds` with five folds). So every person has about 60% of their trials in
training and 20% in each of the other two parts, in every group or regime, and consecutive trials
sit in different parts.

* **Training** trials are all the fit sees: the reading habit the pretend reader's eyes follow,
  the bins of the score, the shared parameters, each person's speed and noise. On Study 1 a
  question's ease comes from the other group's answers on their training trials only
  (`question_ease`); on Study 2 it comes from Study 1, as in `addm.py`.
* **Validation** trials are what everything here is judged on.
* **Test** trials are not read by anything here. They are kept for one final check.

**What is judged on the validation trials.**

* The scores the fits use (`SCORES`): how likely each validation trial's chosen letter and
  decision-time bin are under simulated copies of the validation trials (`choice`), and the same
  with the chosen answer's share of looking, whether it was the last answer looked at and the
  number of answer visits added (`full_visits`). The bins come from the training trials. Each is
  averaged over the simulated draws at `addm.FRESH_SEEDS`, each with `REPS_FACTOR` times as many
  copies as the fit used. Beside them, the two references of `cv.py`: chance, and the training
  trials' own pattern with no model.
* The behaviour, model against data: accuracy, decision times, number of visits and more
  (`addm.metrics`, `addm.plot_check`).
* The values read off the validation trials (`value_recovery.recover`): trees trained on trials
  simulated from the training fit of `VALUES_FROM`, copying the settings of the training trials,
  with values drawn at random.

**What the score is handed.** In Study 1 and under partial knowledge the values are built from
each trial's own choice, the chosen answer worth the most (`addm.value_parts`). On those trials
the validation score is handed the choice: it compares the models with each other, but it does
not measure how well they predict the choice. The `given` column says so, as in `cv.py`.
"""

from __future__ import annotations

import sys
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import columns as Con
from src.config.datasets import dataset
from src.lib.plotting.output import save_output
from src.explorations.drift_diffusion import addm as A
from src.explorations.drift_diffusion import cv
from src.explorations.drift_diffusion import gaze_process as G
from src.explorations.drift_diffusion import value_recovery as VR
from src.explorations.drift_diffusion.data import (
    CONDITION, CONDITION_ORDER, KEYS, load_fixations, load_layout, load_trials, usable,
)
from src.explorations.drift_diffusion.signatures import ANALYSIS

PID = Con.PARTICIPANT_ID
PARTS = ["train", "train", "train", "validation", "test"]  # the part each of five places in turn goes to
# The variations fitted: the best on the score with the visits, what it builds on, and the fit
# their searches start from.
VARIANTS = ["combined_active", "combined_active_visits", "combined_active_visits_per_person",
            "settle_text_visits", "settle_text_visits_per_person"]
VALUES_FROM = "settle_text_visits"  # the fit the values are read with; its per-person version gives `d` and `sigma`
SCORES = {"choice": "choice and decision time", "full_visits": "with gaze share, last look and visits"}
REPS_FACTOR = 5  # simulated copies of each validation trial, as a multiple of the fit's
# Simulated trials per training trial, to train the trees and to score them: about as many in all
# as `value_recovery.run` simulates from all of a study's trials.
N_REPS_VALUES = {"knowqa": (135, 17), "l1": (17, 3)}


def split(tr: pd.DataFrame) -> np.ndarray:
    """The part of every row of `tr` (a study's usable trials): "train", "validation" or "test"."""
    return np.array(PARTS)[cv.assign_folds(tr, len(PARTS))]


def question_ease(tr: pd.DataFrame, part: np.ndarray, dataset_key: str) -> np.ndarray:
    """How easy each trial's question was (`tr`: all of a study's usable trials, with `item`; `part`
    from `split`), worked out as `addm.item_ease` works it out, with two differences: on Study 1
    the answers of the validation and test trials are left out of the accuracy it comes from, and
    it is divided by its mean over the training trials only. On Study 2 the accuracy comes from
    Study 1, so nothing needs leaving out."""
    l1 = pd.read_csv(dataset("l1").trials, usecols=[*KEYS, Con.TEXT_ID_WITH_Q_COLUMN, Con.QUESTION_PREVIEW_COLUMN,
                                                    Con.IS_CORRECT_COLUMN], dtype={PID: str})
    l1 = l1.rename(columns={Con.TEXT_ID_WITH_Q_COLUMN: "item"})
    if dataset_key == "l1":
        held = tr.loc[part != "train", KEYS].assign(_held=True)
        l1 = l1.merge(held, on=KEYS, how="left", validate="one_to_one")
        assert l1["_held"].notna().sum() == len(held), "a validation or test trial missing from Study 1's trial table"
        l1 = l1[l1["_held"].isna()]
        acc = l1.groupby(["item", Con.QUESTION_PREVIEW_COLUMN])[Con.IS_CORRECT_COLUMN].agg(["sum", "size"]).reset_index()
        own = tr[CONDITION].map({"hunters": True, "gatherers": False})
        assert own.notna().all(), "a Study 1 trial outside hunters and gatherers"
        key = pd.DataFrame({"item": tr["item"], Con.QUESTION_PREVIEW_COLUMN: ~own.astype(bool)})
        m = key.merge(acc, on=["item", Con.QUESTION_PREVIEW_COLUMN], how="left")
    else:
        acc = l1.groupby("item")[Con.IS_CORRECT_COLUMN].agg(["sum", "size"]).reset_index()
        m = tr[["item"]].merge(acc, on="item", how="left")
    # On Study 1 a few questions were answered by the other group on no training trial. With no
    # answers to count, the formula gives (0 + 1) / (0 + 2) = 1/2. On Study 2 every question has
    # Study 1's answers, so a missing one is an error.
    missing = m["size"].isna().to_numpy()
    assert dataset_key == "l1" or not missing.any(), f"{dataset_key}: a question nobody in Study 1 answered"
    if missing.any():
        print(f"  {missing.sum()} trials ({pd.Series(part[missing]).value_counts().to_dict()}): the other group "
              "answered their question on no training trial, so their ease is (0 + 1) / (0 + 2)")
    k, n = np.where(missing, 0, m["sum"]), np.where(missing, 0, m["size"])
    ease = (k + 1) / (n + 2)
    return ease / ease[part == "train"].mean()


def validation_scores(res: dict, train_d: dict, val_d: dict, visits: pd.DataFrame, layout: pd.DataFrame,
                      dataset_key: str, *, variants, n_reps: int, n_reps_person: int):
    """Each variation fitted on the training trials (`res`, from `addm.run_variants`), scored on the
    validation trials (`val_d`, one table per group or regime, as `addm.with_visit_dwell` builds
    them) on the bins of the training trials (`train_d`), on each score in `SCORES`, averaged over
    the draws at `addm.FRESH_SEEDS`; with the references. Returns the score table (one row per
    group or regime, model and score) and each variation's simulated validation trials of the
    first draw, as `addm.sim_tables` builds them."""
    conds = CONDITION_ORDER[dataset_key]
    habit, fits = res["habit"], res["fits"]
    targets = {s: {c: cv.held_out_target(train_d[c], val_d[c], s) for c in conds} for s in SCORES}
    rows = []
    for c in conds:
        for s in SCORES:
            for ref, ll in cv.reference_scores(train_d[c], val_d[c], s).items():
                rows.append({CONDITION: c, "score": s, "family": "reference", "model": ref, "loglik": ll,
                             "loglik_spread": 0.0, "n_trials": len(val_d[c]), "n_free": 0, "given": ""})
    sims_out = {}
    for name in variants:
        spec = A.spec_of(name)
        mine = fits[fits["variant"] == name].set_index(CONDITION)
        ll = {s: {c: [] for c in conds} for s in SCORES}
        tables = []
        for j, draw in enumerate(A.FRESH_SEEDS):
            keep = j == 0  # the first draw's simulated trials are kept, for the behaviour
            if spec["per_person"]:
                group_fit = fits[fits["variant"] == spec["per_person"]].iloc[0]
                person_spec = A._person_spec(spec, group_fit)
                fitted = res["people"][res["people"]["variant"] == name].drop_duplicates(PID).set_index(PID)
                total = {s: {c: 0.0 for c in conds} for s in SCORES}
                for pid, _, sims in A._person_sims(spec, val_d, visits, layout, habit, n_reps=n_reps_person,
                                                   seed=cv.TEST_SEED + 50_000 + draw):
                    p = {**person_spec["fixed"], "d": fitted.at[pid, "d"], "sigma": fitted.at[pid, "sigma"]}
                    for c in sims:
                        out = A.simulate(sims[c], p, person_spec, visits=keep)
                        rows_of = (val_d[c][PID] == pid).to_numpy()
                        for s in SCORES:
                            t = targets[s][c]
                            total[s][c] += A._loglik({**t, "cells": t["cells"][rows_of]}, A._sim_cells(out, t, s))
                        if keep:
                            tables.append(A.sim_tables(sims[c], out, c))
                for s in SCORES:
                    for c in conds:
                        ll[s][c].append(total[s][c])
            else:
                p = {k: mine.iloc[0][k] for k in ["d", "sigma", *A.DEFAULTS]}
                for ci, c in enumerate(conds):
                    sims = A.make_sims(val_d[c], visits, layout, habit, n_reps=n_reps, gaze=spec["gaze"],
                                       cut_ms=spec["cut_ms"], values=spec["values"], seed=cv.TEST_SEED + draw + 101 * ci)
                    out = A.simulate(sims, p, spec, visits=keep)
                    for s in SCORES:
                        ll[s][c].append(A._loglik(targets[s][c], A._sim_cells(out, targets[s][c], s)))
                    if keep:
                        tables.append(A.sim_tables(sims, out, c))
        sims_out[name] = {"trials": pd.concat([t["trials"] for t in tables], ignore_index=True),
                          "visits": pd.concat([t["visits"] for t in tables], ignore_index=True)}
        for c in conds:
            for s in SCORES:
                rows.append({CONDITION: c, "score": s, "family": "aDDM", "model": name,
                             "loglik": np.mean(ll[s][c]), "loglik_spread": np.ptp(ll[s][c]),
                             "n_trials": len(val_d[c]), "n_free": mine.at[c, "n_free"],
                             "given": cv._given_addm(spec, c),
                             # On the training trials, for comparison: the fit's choice-and-time
                             # score on fresh draws, per trial.
                             "training_fresh_per_trial": (mine.at[c, "loglik_fresh"] / mine.at[c, "n_trials"]
                                                          if s == "choice" else np.nan)})
    scores = pd.DataFrame(rows)
    scores["per_trial"] = scores["loglik"] / scores["n_trials"]
    ref = scores[scores["family"] == "reference"].set_index([CONDITION, "score", "model"])["per_trial"]
    at = lambda model: [ref[(c, s, model)] for c, s in zip(scores[CONDITION], scores["score"])]
    scores["above_chance_per_trial"] = scores["per_trial"] - at("chance")
    scores["vs_training_data_per_trial"] = scores["per_trial"] - at("training data")
    return scores, sims_out


def plot_validation(scores: pd.DataFrame, behaviour: pd.DataFrame, parts: pd.DataFrame, fits: pd.DataFrame,
                    people: pd.DataFrame, training_behaviour: pd.DataFrame, *, dataset_key: str,
                    save: Optional[bool] = None) -> None:
    """The validation score per trial above chance, one panel per score (rows) and group or regime
    (columns): a dot per variation, hollow where the variation is handed the choice; the training
    trials' own pattern as a dashed line; chance at 0. Saved with the behaviour, data and each
    variation (`addm.metrics` on the validation trials), the part every trial is in, and the fits
    on the training trials (`fits`, `people` and the behaviour on the training trials, as
    `addm.run_variants` returns them)."""
    conds = CONDITION_ORDER[dataset_key]
    names = list(dict.fromkeys(scores.loc[scores["family"] == "aDDM", "model"]))
    fig, axes = plt.subplots(len(SCORES), len(conds), figsize=(4.8 * len(conds), 1.4 + 0.5 * len(names) * len(SCORES)),
                             sharey=True, squeeze=False)
    for row, s in zip(axes, SCORES):
        for ax, c in zip(row, conds):
            d = scores[(scores["score"] == s) & (scores[CONDITION] == c)].set_index("model")
            for y, name in enumerate(names):
                x = d.at[name, "above_chance_per_trial"]
                ax.plot(x, y, "o", color="#1f5fa8", mfc="none" if d.at[name, "given"] else "#1f5fa8")
            ax.axvline(d.at["training data", "above_chance_per_trial"], color="0.4", ls="--", lw=1)
            ax.axvline(0, color="0.6", lw=1)
            ax.set_yticks(range(len(names)), names)
            ax.set(title=f"{c}\n{SCORES[s]}", xlabel="log-likelihood per trial above chance")
    fig.suptitle(f"{dataset_key}: fitted on training trials, scored on validation trials "
                 "(dashed: the training trials' own pattern; hollow: handed the choice)")
    fig.tight_layout()
    save_output(fig, analysis=ANALYSIS, plot="addm_validation",
                tables={"scores": scores, "behaviour": behaviour, "split": parts, "training_fits": fits,
                        "training_people": people, "training_behaviour": training_behaviour},
                save=save, dataset=dataset_key)


def run(dataset_key: str, *, variants=VARIANTS, values_from: str = VALUES_FROM, save: Optional[bool] = True,
        rerun: bool = False) -> dict:
    """Split one study's trials, fit `variants` on the training trials, score them on the
    validation trials, and read the answers' values off the validation trials with the fit of
    `values_from` and its per-person version. Saves the scores, the checks against the data and
    the values, each with its tables."""
    print(f"\n=== {dataset_key}: fitted on training trials, judged on validation trials ===")
    conds = CONDITION_ORDER[dataset_key]
    fix = load_fixations(dataset_key)
    trials = load_trials(dataset_key, fix)
    layout = load_layout(dataset_key)
    tr = A.trial_items(usable(trials), dataset_key)
    part = split(tr)
    tr = tr.assign(part=part, ease=question_ease(tr, part, dataset_key))
    parts = tr[[*KEYS, CONDITION, "part"]]
    print("  trials per part: " + ", ".join(f"{k} {v}" for k, v in parts["part"].value_counts().items()))

    def rows_of(name):
        # The rows of `trials`, as `load_trials` gives them, of one part.
        return trials.merge(tr.loc[tr["part"] == name, KEYS], on=KEYS)

    res = A.run_variants(fix, rows_of("train"), layout, dataset_key, variants=variants,
                         ease=tr.loc[tr["part"] == "train", [*KEYS, "ease"]], rerun=rerun)
    visits = G.load_visits(fix, rows_of("validation"), layout)
    per = {(k, c): tr[(tr["part"] == k) & (tr[CONDITION] == c)].reset_index(drop=True)
           for k in ["train", "validation"] for c in conds}
    vis_of = {"train": res["visits"], "validation": visits}
    data_d = {(k, c): A.with_visit_dwell(t, vis_of[k].merge(t[KEYS], on=KEYS)).reset_index(drop=True)
              for (k, c), t in per.items()}
    for key, t in per.items():
        assert (data_d[key][KEYS].to_numpy() == t[KEYS].to_numpy()).all(), f"{key}: the trial tables fell out of order"
    train_d = {c: data_d[("train", c)] for c in conds}
    val_d = {c: data_d[("validation", c)] for c in conds}

    n_reps = REPS_FACTOR * (2 if dataset_key == "l1" else 20)  # `addm.run_variants`'s defaults, times the factor
    scores, sims = validation_scores(res, train_d, val_d, visits, layout, dataset_key, variants=variants,
                                     n_reps=n_reps, n_reps_person=REPS_FACTOR * 30)
    data = A.data_tables(rows_of("validation"), visits, layout)
    behaviour = pd.concat([A.metrics(data, conds).assign(variant="data")]
                          + [A.metrics(t, conds).assign(variant=name) for name, t in sims.items()], ignore_index=True)
    plot_validation(scores, behaviour, parts, res["fits"], res["people"], res["summary"], dataset_key=dataset_key,
                    save=save)
    for name, t in sims.items():
        A.plot_check(data, t, dataset_key=dataset_key, variant=name, trials="validation", save=save)
    with pd.option_context("display.width", 220, "display.max_rows", 200, "display.max_columns", 30):
        print(scores[[CONDITION, "score", "model", "per_trial", "above_chance_per_trial", "vs_training_data_per_trial",
                      "training_fresh_per_trial", "loglik_spread", "given"]].round(4).to_string(index=False))
        print(behaviour.round(3).to_string(index=False))

    per_person = [v for v in variants if A.spec_of(v)["per_person"] == values_from]
    assert len(per_person) == 1, f"the values need {values_from!r} and its per-person version among the variations"
    fit = res["fits"][res["fits"]["variant"] == values_from].iloc[0].to_dict()
    people = res["people"][res["people"]["variant"] == per_person[0]]
    n_train, n_test = N_REPS_VALUES[dataset_key]
    values = VR.recover(tr[tr["part"] == "train"].reset_index(drop=True),
                        tr[tr["part"] == "validation"].reset_index(drop=True), fit, people, res["habit"], visits,
                        layout, variant=values_from, dataset_key=dataset_key, n_reps_train=n_train, n_reps_test=n_test,
                        facets={"variant": values_from, "trials": "validation"}, save=save)
    print(values["scores"].round(3).to_string(index=False))
    return {"parts": parts, "fits": res, "scores": scores, "behaviour": behaviour, "sims": sims, "data": data,
            "values": values}


if __name__ == "__main__":
    for key in sys.argv[1:] or ["knowqa", "l1"]:
        run(key)
