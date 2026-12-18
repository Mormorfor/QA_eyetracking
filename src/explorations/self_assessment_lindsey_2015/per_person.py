"""For each person: how well their own rating, and the model, tell their right answers from their
wrong ones.

**The measure** is the AUC: take one right and one wrong answer of the same person; how often does
the right one have the higher score? Equal scores count as half. 0.5 is chance, 1 is perfect. It
does not depend on how high or low a person rates in general, or on how often they are right.

* `people_auc_table` -- each person's two AUCs and the difference, gaze minus confidence, with 95%
  intervals from resampling their trials, and a permutation test of the rating against chance.
* `group_table` -- the average over people and its tests.
* `regime_change_table` -- how each AUC changes from no knowledge to partial knowledge.
* `spread_table` -- whether people really differ from each other, or only because each AUC comes
  from few trials.
* `what_goes_with_it_table` -- correlations over people with accuracy, use of the scale, and
  English proficiency.

The gaze AUC is computed twice: from the model's probability cut into five levels, so it is as
coarse as the rating, and from the raw probability.
"""

from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

from src.explorations.self_assessment_lindsey_2015.data import LEXTALE, NONE, PARTIAL, PID, PROB, PROB_BINNED, RATING, RIGHT, trial_sets

SCORES = {"gaze": PROB_BINNED, "gaze_raw": PROB, "confidence": RATING}
DIFFERENCES = {"difference": ("gaze", "confidence"), "difference_raw": ("gaze_raw", "confidence")}
MEASURES = [*SCORES, *DIFFERENCES]
CHANCE = {**dict.fromkeys(SCORES, 0.5), **dict.fromkeys(DIFFERENCES, 0.0)}

N_BOOT = 5000
N_PERMUTATIONS = 10000
N_SPLITS = 2000

# One person's trials as, per stratum, a matrix per score: rows are right answers, columns wrong
# ones, and a cell is 1 when the right answer has the higher score, 0.5 when equal, 0 when lower.
Wins = List[Dict[str, np.ndarray]]


def wins(person: pd.DataFrame) -> Wins:
    """The comparisons behind one person's AUCs. A stratum with no wrong answer has none."""
    out = []
    for _, t in person.groupby("stratum", sort=True):
        right, wrong = t[t[RIGHT] == 1], t[t[RIGHT] == 0]
        if len(right) and len(wrong):
            out.append({name: np.sign(right[c].to_numpy()[:, None] - wrong[c].to_numpy()[None, :]) / 2 + 0.5
                        for name, c in SCORES.items()})
    return out


def aucs(w: Wins, weights: Sequence[Tuple[np.ndarray, np.ndarray]] | None = None) -> Dict[str, np.ndarray]:
    """Every measure from the comparisons: the share won, over all strata together. `weights` gives,
    per stratum, how often each right and each wrong answer counts, one row per repetition."""
    if weights is None:
        weights = [(np.ones((1, m["gaze"].shape[0])), np.ones((1, m["gaze"].shape[1]))) for m in w]
    pairs = sum(a.sum(1) * b.sum(1) for a, b in weights)
    out = {name: sum(((a @ m[name]) * b).sum(1) for m, (a, b) in zip(w, weights)) / pairs for name in SCORES}
    out.update({d: out[first] - out[second] for d, (first, second) in DIFFERENCES.items()})
    return out


def _resampled(w: Wins, rng: np.random.Generator, n: int = N_BOOT) -> Dict[str, np.ndarray]:
    """Every measure on `n` resamples of the person's right and wrong answers, each drawn within its
    stratum. The same resamples for both scores, so the difference is paired."""
    def draw(k):
        return rng.multinomial(k, np.full(k, 1 / k), size=n).astype(float)
    return aucs(w, [(draw(m["gaze"].shape[0]), draw(m["gaze"].shape[1])) for m in w])


def _permutation_p(person: pd.DataFrame, rng: np.random.Generator, n: int = N_PERMUTATIONS) -> float:
    """Two-sided p for the rating against chance: how often ratings shuffled over the person's trials,
    within each stratum, give an AUC at least as far from one half."""
    observed, shuffled = 0.0, np.zeros(n)
    for _, t in person.groupby("stratum", sort=True):
        right = t[RIGHT].to_numpy() == 1
        ranks = stats.rankdata(t[RATING])
        expected = right.sum() * (len(t) + 1) / 2
        observed += ranks[right].sum() - expected
        shuffled += rng.permuted(np.tile(ranks, (n, 1)), axis=1)[:, : right.sum()].sum(1) - expected
    return (1 + (np.abs(shuffled) >= abs(observed) - 1e-9).sum()) / (n + 1)


def people_auc_table(trials: pd.DataFrame, seed: int = 0) -> pd.DataFrame:
    """One row per set of trials and person. `*_low` and `*_high` are 95% intervals and `*_se` the
    standard errors, from resampling the person's trials. `p_confidence` tests the rating against
    chance; `p_confidence_holm` corrects it for testing 18 people."""
    rng = np.random.default_rng(seed)
    rows = []
    for name, sub in trial_sets(trials):
        for pid, t in sub.groupby(PID):
            w = wins(t)
            value, boot = aucs(w), _resampled(w, rng)
            row = {"trials": name, PID: pid, "n_right": int(t[RIGHT].sum()), "n_wrong": int((t[RIGHT] == 0).sum()),
                   "right": t[RIGHT].mean(), "mean_rating": t[RATING].mean(), "sd_rating": t[RATING].std(),
                   LEXTALE: t[LEXTALE].iloc[0]}
            for m in MEASURES:
                row[m] = value[m][0]
                row[f"{m}_low"], row[f"{m}_high"] = np.percentile(boot[m], [2.5, 97.5])
                row[f"{m}_se"] = boot[m].std(ddof=1)
            row["p_confidence"] = _permutation_p(t, rng)
            rows.append(row)
    out = pd.DataFrame(rows)
    out["p_confidence_holm"] = out.groupby("trials")["p_confidence"].transform(lambda p: multipletests(p, method="holm")[1])
    return out


def group_table(people: pd.DataFrame) -> pd.DataFrame:
    """Per set of trials and measure: the mean over people with its 95% interval (t), a t-test and a
    Wilcoxon signed-rank test against chance (0.5 for an AUC, 0 for a difference), how many people
    are above chance, and how many have their whole interval above or below it."""
    rows = []
    for name, p in people.groupby("trials", sort=False):
        for m in MEASURES:
            t = stats.ttest_1samp(p[m], CHANCE[m])
            ci = t.confidence_interval()
            rows.append({
                "trials": name, "measure": m, "n_people": len(p), "mean": p[m].mean(), "ci_low": ci.low, "ci_high": ci.high,
                "min": p[m].min(), "max": p[m].max(), "p_t": t.pvalue, "p_wilcoxon": stats.wilcoxon(p[m] - CHANCE[m]).pvalue,
                "people_above": int((p[m] > CHANCE[m]).sum()), "interval_above": int((p[f"{m}_low"] > CHANCE[m]).sum()),
                "interval_below": int((p[f"{m}_high"] < CHANCE[m]).sum()),
            })
    return pd.DataFrame(rows)


def regime_change_table(people: pd.DataFrame) -> pd.DataFrame:
    """Each measure under partial knowledge minus the same person's under no knowledge: the mean
    change with its 95% interval (t), a t-test, a Wilcoxon test, and how many people go up."""
    rows = []
    for m in MEASURES:
        wide = people.pivot(index=PID, columns="trials", values=m)
        change = wide[PARTIAL] - wide[NONE]
        t = stats.ttest_1samp(change, 0)
        ci = t.confidence_interval()
        rows.append({"measure": m, "n_people": len(change), NONE: wide[NONE].mean(), PARTIAL: wide[PARTIAL].mean(),
                     "change": change.mean(), "ci_low": ci.low, "ci_high": ci.high, "p_t": t.pvalue,
                     "p_wilcoxon": stats.wilcoxon(change).pvalue, "people_higher": int((change > 0).sum())})
    return pd.DataFrame(rows)


def spread_table(trials: pd.DataFrame, people: pd.DataFrame, seed: int = 0, n_splits: int = N_SPLITS) -> pd.DataFrame:
    """Do people really differ? Two answers that do not share assumptions:

    * `share_real`: the variance between people, minus the variance expected from few trials alone
      (the mean squared standard error), as a share of the first. It can come out below zero, which
      means the people differ no more than chance would make them.
      `p_people_differ` tests it (chi-square, taking every person's noise as the average one, so
      approximate).
    * `split_half`: each person's right and wrong answers are cut at random into two halves, and the
      halves are correlated over people; averaged over `n_splits` cuts and corrected for the halves
      being half as long (Spearman-Brown). Near 1: a person's value is stable. Near 0: noise.
    """
    rng = np.random.default_rng(seed)
    rows = []
    for name, sub in trial_sets(trials):
        p = people[people["trials"] == name]
        halves: Dict[str, List[np.ndarray]] = {m: [] for m in MEASURES}
        for _, t in sub.groupby(PID):
            w = wins(t)
            first = [tuple(_half(k, n_splits, rng) for k in m["gaze"].shape) for m in w]
            a, b = aucs(w, first), aucs(w, [(1 - r, 1 - c) for r, c in first])
            for m in MEASURES:
                halves[m].append(np.stack([a[m], b[m]]))
        for m in MEASURES:
            h = np.stack(halves[m])  # person x half x split
            z = h - h.mean(0)
            r = ((z[:, 0] * z[:, 1]).sum(0) / np.sqrt((z[:, 0] ** 2).sum(0) * (z[:, 1] ** 2).sum(0))).mean()
            observed, noise = p[m].var(ddof=1), (p[f"{m}_se"] ** 2).mean()
            rows.append({"trials": name, "measure": m, "sd_between_people": np.sqrt(observed), "sd_from_few_trials": np.sqrt(noise),
                         "share_real": (observed - noise) / observed,
                         "p_people_differ": stats.chi2.sf((len(p) - 1) * observed / noise, len(p) - 1), "half_correlation": r, "split_half": 2 * r / (1 + r)})
    return pd.DataFrame(rows)


def _half(k: int, n: int, rng: np.random.Generator) -> np.ndarray:
    """`n` random halves of `k` answers, as rows of 0 and 1. When `k` is odd, which half gets the
    extra answer is random."""
    size = k // 2 + (rng.random(n) < 0.5) * (k % 2)
    return (rng.random((n, k)).argsort(1).argsort(1) < size[:, None]).astype(float)


def what_goes_with_it_table(people: pd.DataFrame) -> pd.DataFrame:
    """Spearman correlations over people: the two AUCs with each other, and each measure with how
    often the person was right, their mean rating, how much of the scale they used (the SD of their
    ratings) and their English proficiency. 18 people, many correlations, no correction: a list of
    things to look at, not of findings."""
    pairs = [("gaze", "confidence")] + [(m, x) for m in ("confidence", "gaze", "difference")
                                         for x in ("right", "mean_rating", "sd_rating", LEXTALE)]
    rows = []
    for name, p in people.groupby("trials", sort=False):
        for m, x in pairs:
            r = stats.spearmanr(p[m], p[x])
            rows.append({"trials": name, "measure": m, "with": x, "n_people": len(p), "rho": r.statistic, "p": r.pvalue})
    return pd.DataFrame(rows)
