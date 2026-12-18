"""Right against wrong trials: does the chosen answer get more of the looking time when it is right?

Every comparison works as in the paper. Each participant's average is taken over their right trials
and over their wrong trials, and the two are compared across participants with a paired t-test. A
participant without both kinds of trial cannot be compared and is left out; `n_participants` says
how many are in each comparison.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from src.explorations.selected_gaze_gap_urgolites_2018.data import PID, RIGHT, WINDOWS, groups

# What the paper reports for experiment 1 (30 people, three options), pages 7600-7601: % of looking
# time on right and on wrong trials, their standard errors, and t. In the last two rows `right` and
# `wrong` are the two things named in `measure`.
# The interval of a difference is worked out from the reported t where there is one.
_PAPER = [
    ("chosen option, right vs wrong trials", 49.7, 44.4, 0.5, 0.7, 8.78),
    ("chosen option, pure guesses only", 42.7, 42.7, 0.6, 0.7, np.nan),
    ("wrong trials: correct option vs the other one not chosen", 27.9, 27.7, 0.3, 0.3, 0.49),
    ("whatever was chosen: correct option vs each other option", 40.7, 29.6, 1.1, 1.1, np.nan),
]
PAPER_N = 30
PAPER_CORRELATIONS = {"confidence": 0.61, "time": 0.65, "accuracy": 0.70}
PAPER_ADJUSTED_P = 0.808  # right vs wrong with response time and confidence accounted for


def paper_table() -> pd.DataFrame:
    """The paper's numbers, in the same columns as ours."""
    t = pd.DataFrame(_PAPER, columns=["measure", "right", "wrong", "se_right", "se_wrong", "t"])
    t["difference"] = t["right"] - t["wrong"]
    half = stats.t.ppf(0.975, PAPER_N - 1) * (t["difference"] / t["t"]).abs()
    return t.assign(ci_low=t["difference"] - half, ci_high=t["difference"] + half,
                    p=2 * stats.t.sf(t["t"].abs(), PAPER_N - 1), n_participants=PAPER_N)


def compare(first: pd.Series, second: pd.Series) -> dict:
    """Paired comparison of two values per participant: both means with their standard errors, the
    difference with its 95% interval, and the paired t-test."""
    d = first - second
    half = stats.t.ppf(0.975, len(d) - 1) * stats.sem(d)
    test = stats.ttest_rel(first, second)
    return {
        "right": first.mean(), "wrong": second.mean(), "se_right": stats.sem(first), "se_wrong": stats.sem(second),
        "difference": d.mean(), "ci_low": d.mean() - half, "ci_high": d.mean() + half,
        "t": test.statistic, "p": test.pvalue, "cohens_dz": d.mean() / d.std(), "n_participants": len(d),
    }


def right_vs_wrong(df: pd.DataFrame, value: str = "share") -> dict:
    """`value` on right against wrong trials. Trials where it is missing are not counted."""
    df = df.dropna(subset=[value])
    per = df.groupby([PID, RIGHT])[value].mean().unstack().dropna()
    return compare(per[1], per[0]) | {"n_right": int((df[RIGHT] == 1).sum()), "n_wrong": int((df[RIGHT] == 0).sum())}


def effect_table(trials: pd.DataFrame, dataset_key: str) -> pd.DataFrame:
    """The main comparison, per group, until the choice and until the confirming press."""
    until = {"choice": "share", "confirming press": "share_to_confirm"}
    return pd.DataFrame([
        {"group": name, "until": label, **right_vs_wrong(g, value)}
        for label, value in until.items() for name, g in groups(trials, dataset_key)
    ])


def window_table(windows: pd.DataFrame, dataset_key: str) -> pd.DataFrame:
    """The same comparison inside each time window before the choice."""
    return pd.DataFrame([
        {"group": name, "window": window, "from_ms": a, "to_ms": b, **right_vs_wrong(g[g["window"] == window])}
        for name, g in groups(windows, dataset_key) for window, (a, b) in WINDOWS.items()
    ])


def correct_answer_table(trials: pd.DataFrame, dataset_key: str) -> pd.DataFrame:
    """Looking time on the correct answer against the wrong ones.

    * on wrong trials: the correct answer against each wrong answer that was not chosen either.
      More time on the correct one would mean the eyes show something the choice does not;
    * on all trials, whatever was chosen: the correct answer against each of the other three.
    """
    rows = []
    for name, g in groups(trials, dataset_key):
        wrong = g[g[RIGHT] == 0].groupby(PID)[["unchosen_correct", "unchosen_wrong"]].mean()
        every = g.groupby(PID)["share_correct"].mean()
        for measure, pair in [("wrong trials, answers not chosen", (wrong["unchosen_correct"], wrong["unchosen_wrong"])),
                              ("all trials, whatever was chosen", (every, (100 - every) / 3))]:
            c = compare(*pair)
            rows.append({"group": name, "measure": measure, "correct_answer": c.pop("right"), "each_other": c.pop("wrong"),
                         "se_correct": c.pop("se_right"), "se_other": c.pop("se_wrong"), **c})
    return pd.DataFrame(rows)


def description_table(trials: pd.DataFrame, dataset_key: str) -> pd.DataFrame:
    """How right and wrong trials differ in other ways: accuracy, decision time, length of the
    chosen answer and, in Study 2, confidence."""
    rows = []
    for name, g in groups(trials, dataset_key):
        by = g.groupby(RIGHT)
        row = {"group": name, "n_trials": len(g), "n_participants": g[PID].nunique(), "accuracy": g[RIGHT].mean()}
        for column, how in [("decision_s", "median"), ("length_share", "mean"), ("confidence", "mean")]:
            if column in g:
                v = by[column].agg(how)
                row |= {f"{column}_{how}_right": v[1], f"{column}_{how}_wrong": v[0]}
        rows.append(row)
    return pd.DataFrame(rows)
