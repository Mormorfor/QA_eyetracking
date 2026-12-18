"""What is left of the right-minus-wrong difference once something else is accounted for.

Two methods, because they can disagree:

* **participant averages** -- the paper's analysis (a repeated-measures ANCOVA). Each participant
  gives two numbers, their average on right trials and on wrong trials, and the averages of time
  and confidence on the same trials are the covariates. With two rows per person this is the same
  as a regression of each person's right-minus-wrong difference in looking on their right-minus-wrong
  differences in time and confidence: the constant is the effect left when those are zero. It has
  one data point per participant, so with Study 2's 18 people it is imprecise.
* **trial by trial** -- every trial, compared with the same participant's other trials. Time goes in
  as a smooth curve, because the share falls steeply over the first seconds and then levels off.
  Confidence goes in as five separate levels. Intervals allow for trials of one person being alike
  (standard errors clustered by participant).
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd
import statsmodels.api as sm
from patsy import dmatrix
from scipy import stats

from src.explorations.drift_diffusion.data import CONDITION
from src.explorations.selected_gaze_gap_urgolites_2018.data import EVERYONE, PID, RIGHT, groups
from src.explorations.selected_gaze_gap_urgolites_2018.effect import right_vs_wrong

BY_PARTICIPANT = "participant averages"
BY_TRIAL = "trial by trial"

# What each method accounts for, per study. Study 1 has no confidence ratings.
COVARIATES = {"time": "decision_s", "log time": "log_decision", "confidence": "confidence"}
PARTICIPANT_SETS = {
    "l1": [[], ["time"], ["log time"]],
    "knowqa": [[], ["time"], ["log time"], ["confidence"], ["time", "confidence"], ["log time", "confidence"]],
}
TRIAL_SETS = {
    "l1": [[], ["time"], ["length"], ["time", "length"]],
    "knowqa": [[], ["time"], ["confidence"], ["time", "confidence"], ["length"], ["time", "length"],
               ["time", "confidence", "length"]],
}
# The regime can only be accounted for where the regimes are pooled.
REGIME_SETS = [["regime"], ["regime", "time"], ["regime", "confidence"], ["regime", "time", "confidence"]]

TIME_CURVE_DF = 6  # how flexible the time curve is
N_TIME_BINS = {"l1": 10, "knowqa": 5}  # equal numbers of trials per bin; Study 2 has fewer trials


def _named(covariates: Sequence[str]) -> str:
    return " + ".join(covariates) or "nothing"


# --- The two methods --------------------------------------------------------------------------------

def participant_differences(trials: pd.DataFrame) -> pd.DataFrame:
    """Each participant's right-minus-wrong difference in looking (`share`), time and confidence,
    and their accuracy. Participants with both kinds of trial only."""
    columns = ["share", *(c for c in COVARIATES.values() if c in trials)]
    per = trials.groupby([PID, RIGHT])[columns].mean().unstack().dropna()
    d = pd.DataFrame({c: per[(c, 1)] - per[(c, 0)] for c in columns})
    return d.assign(accuracy=trials.groupby(PID)[RIGHT].mean())


def participant_model(trials: pd.DataFrame, covariates: Sequence[str]) -> dict:
    """The effect left by the paper's analysis."""
    d = participant_differences(trials)
    X = pd.DataFrame({"effect": 1.0}, index=d.index).join(d[[COVARIATES[c] for c in covariates]])
    fit = sm.OLS(d["share"], X).fit()
    low, high = fit.conf_int().loc["effect"]
    return {"difference": fit.params["effect"], "ci_low": low, "ci_high": high, "p": fit.pvalues["effect"],
            "n_participants": len(d), "n_trials": len(trials)}


def _controls(trials: pd.DataFrame, covariates: Sequence[str]) -> np.ndarray:
    """One column per participant, plus the columns of each covariate."""
    def dummies(column, drop_first=True):
        return pd.get_dummies(trials[column], drop_first=drop_first, dtype=float).to_numpy()

    blocks = [dummies(PID, drop_first=False)]
    for c in covariates:
        if c == "time":
            curve = dmatrix(f"cr(t, df={TIME_CURVE_DF}) - 1", {"t": trials["log_decision"].to_numpy()})
            blocks.append(np.asarray(curve)[:, 1:])  # its columns sum to 1, as the participants' do
        elif c == "length":
            blocks.append(trials[["length_share"]].to_numpy())
        else:
            blocks.append(dummies({"confidence": "confidence", "regime": CONDITION}[c]))
    return np.hstack(blocks)


def trial_model(trials: pd.DataFrame, covariates: Sequence[str], predictor: str = RIGHT) -> dict:
    """How much `share` changes with `predictor` (by default, right against wrong), comparing trials
    of the same participant that are alike on the covariates."""
    # Taking the controls out of both sides first gives the same slope as one big regression.
    controls = _controls(trials, covariates)
    both = trials[["share", predictor]].to_numpy(float)
    share, x = (both - controls @ np.linalg.lstsq(controls, both, rcond=None)[0]).T
    people = pd.factorize(trials[PID])[0]
    fit = sm.OLS(share, x).fit(cov_type="cluster", cov_kwds={"groups": people})
    n = people.max() + 1
    slope, se = fit.params[0], fit.bse[0]
    half = stats.t.ppf(0.975, n - 1) * se
    return {"difference": slope, "ci_low": slope - half, "ci_high": slope + half,
            "p": 2 * stats.t.sf(abs(slope / se), n - 1), "n_participants": n, "n_trials": len(trials)}


def adjusted_table(trials: pd.DataFrame, dataset_key: str) -> pd.DataFrame:
    """The right-minus-wrong difference per group, method and set of covariates."""
    rows = []
    for name, g in groups(trials, dataset_key):
        for covariates in PARTICIPANT_SETS[dataset_key]:
            rows.append({"group": name, "method": BY_PARTICIPANT, "accounting_for": _named(covariates),
                         **participant_model(g, covariates)})
        pooled = dataset_key == "knowqa" and name == EVERYONE[dataset_key]
        for covariates in TRIAL_SETS[dataset_key] + (REGIME_SETS if pooled else []):
            rows.append({"group": name, "method": BY_TRIAL, "accounting_for": _named(covariates),
                         **trial_model(g, covariates)})
    return pd.DataFrame(rows)


# --- Trials that took equally long -------------------------------------------------------------------

def with_time_bins(trials: pd.DataFrame, dataset_key: str) -> pd.DataFrame:
    """The trials with `time_bin`, from the fastest (0) up: equal numbers of the study's trials in each."""
    return trials.assign(time_bin=pd.qcut(trials["decision_s"], N_TIME_BINS[dataset_key], labels=False))


def time_bin_table(trials: pd.DataFrame, dataset_key: str) -> pd.DataFrame:
    """The share on the chosen answer on right and on wrong trials in each time bin, as means over
    trials. The whole study only."""
    t = with_time_bins(trials, dataset_key)
    out = t.groupby("time_bin").agg(decision_s_median=("decision_s", "median"), decision_s_min=("decision_s", "min"),
                                    decision_s_max=("decision_s", "max"))
    for value, name in [(1, "right"), (0, "wrong")]:
        s = t[t[RIGHT] == value].groupby("time_bin")["share"]
        out = out.assign(**{name: s.mean(), f"se_{name}": s.sem(), f"n_{name}": s.size()})
    return out.assign(difference=out["right"] - out["wrong"]).reset_index()


def matched_time_table(trials: pd.DataFrame, dataset_key: str) -> pd.DataFrame:
    """Right minus wrong among trials of the same participant in the same time bin.

    A participant's bins are averaged with more weight on bins that hold many trials of both
    kinds; bins with only one kind say nothing and drop out.
    """
    rows = []
    for name, g in groups(with_time_bins(trials, dataset_key), dataset_key):
        per = g.groupby([PID, "time_bin", RIGHT])["share"].agg(["mean", "size"]).unstack().dropna()
        n1, n0 = per[("size", 1)], per[("size", 0)]
        weight = n1 * n0 / (n1 + n0)
        d = (weight * (per[("mean", 1)] - per[("mean", 0)])).groupby(PID).sum() / weight.groupby(PID).sum()
        half = stats.t.ppf(0.975, len(d) - 1) * stats.sem(d)
        rows.append({"group": name, "difference": d.mean(), "ci_low": d.mean() - half, "ci_high": d.mean() + half,
                     "p": stats.ttest_1samp(d, 0).pvalue, "n_participants": len(d)})
    return pd.DataFrame(rows)


# --- Confidence (Study 2) ------------------------------------------------------------------------------

def confidence_level_table(trials: pd.DataFrame) -> pd.DataFrame:
    """The main comparison at each confidence rating, regimes pooled. A rating of 1 is the paper's
    "pure guess"."""
    return pd.DataFrame([
        {"confidence": level, "accuracy": g[RIGHT].mean(),
         "decision_s_median_right": g.loc[g[RIGHT] == 1, "decision_s"].median(),
         "decision_s_median_wrong": g.loc[g[RIGHT] == 0, "decision_s"].median(), **right_vs_wrong(g)}
        for level, g in trials.groupby("confidence")
    ])


def confidence_slope_table(trials: pd.DataFrame, dataset_key: str) -> pd.DataFrame:
    """How many points more of the looking time the chosen answer gets per step of confidence, right
    and wrong trials together, before and after accounting for time (trial by trial)."""
    return pd.DataFrame([
        {"group": name, "accounting_for": _named(covariates), **trial_model(g, covariates, predictor="confidence")}
        for name, g in groups(trials, dataset_key) for covariates in ([], ["time"])
    ]).rename(columns={"difference": "points_per_step"})


# --- Who shows the effect -------------------------------------------------------------------------------

def across_people(trials: pd.DataFrame, dataset_key: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Does a person with a larger effect also save more time on right trials, gain more confidence
    on them, or answer more accurately? Returns one row per participant, and the correlations.

    Both time columns count how much *faster* right trials were, so a positive correlation means
    the same as in the paper: a bigger effect in people whose right and wrong trials differ more.
    """
    d = participant_differences(trials)
    people = pd.DataFrame({"effect": d["share"], "time": -d["decision_s"], "log time": -d["log_decision"]})
    if "confidence" in d:
        people["confidence"] = d["confidence"]
    people["accuracy"] = d["accuracy"]
    rows = []
    for c in people.columns.drop("effect"):
        r = stats.pearsonr(people["effect"], people[c])
        ci = r.confidence_interval()
        rows.append({"with": c, "r": r.statistic, "ci_low": ci.low, "ci_high": ci.high, "p": r.pvalue,
                     "n_participants": len(people)})
    study = {"dataset": dataset_key}
    return people.reset_index().assign(**study), pd.DataFrame(rows).assign(**study)
