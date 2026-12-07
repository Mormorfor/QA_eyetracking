"""Is one model's score higher than another's? A test for every pair of models.

`model_pairs` takes what `comparison.run_model_comparison` returns and, for one dataset,
compares every pair of models on every test: the difference in balanced accuracy, an
interval for it, and a p-value. `plots/model_comparison.py::plot_model_pairs` draws it.

**How.** Whole participants are resampled, because one person's trials are not independent
of each other. Each of `n_boot` resamples draws as many participants as the dataset has,
with replacement, and counts each drawn participant's scored trials once for every time
they were drawn, in every fold and test. Every model is scored on the same resample, so the
two scores of a pair are compared on the same people. Each resample recomputes the score
exactly as `run_model_comparison` reports it:

* Study 1: each fold's held-out half is scored on its own; a test's score is the mean of
  those scores, weighted by how many trials each scored; `average` is the plain mean of
  the three tests.
* Study 2: each regime is scored on its own trials, and `all` on every trial together.

`ci_low` and `ci_high` are the middle `ci` of the resampled differences. The two-sided p is
2 x the smaller share of resampled differences at or below 0 and at or above 0, floored at
1 / n_boot_used, as in `knowledge_regimes/descriptives.py::discrimination_bootstrap`.
`p_adj_holm` corrects p for the number of pairs in the same test, by Holm's method: the
smallest p is multiplied by the number of pairs, the next by one fewer, and so on.

A resample in which some fold's held-out half (Study 1) or some regime (Study 2) has trials
but only correct or only wrong answers has no balanced accuracy there. It is left out of
that test, and `n_boot_used` says how many resamples were used. A fold's half with no
drawn participant has no trials, and counts for nothing in that resample.

**What it does not cover.** Each model is fitted once per fold, and the test is about those
fitted models: whether they differ on other participants like these, not whether models
refitted on other training trials would. Paragraphs recur across participants and are not
resampled.
"""

from __future__ import annotations

from itertools import combinations
from typing import Dict, List, Mapping, Optional, Sequence

import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests

from src.config import columns as Con
from src.modeling.evaluate import AVERAGE_NOVELTY
from src.modeling.provenance import MODEL_FAMILY_COL
from src.analyses.correctness_prediction.comparison import POOLED, TESTS
from src.analyses.correctness_prediction.knowledge_regimes.descriptives import PRED_COL

# What a fold's held-out half is in each dataset: the rows scored together as one score.
# Study 2 has one test set, so a regime is one such group.
CELL_COLS: Dict[str, List[str]] = {
    "l1": ["fold", "split", "test"],
    "knowqa": ["test"],
}

PAIR_COLS = [
    "dataset", "test", "model_a", "model_b", "score_a", "score_b", "difference",
    "ci_low", "ci_high", "p", "p_adj_holm", "n_pairs", "n_participants",
    "n_boot", "n_boot_used", "ci", "seed", "splits_pooled", MODEL_FAMILY_COL,
]


def _confusion_counts(
    pred: pd.DataFrame, cells: pd.Series, models: pd.Index, people: pd.Index, n_cells: int,
) -> np.ndarray:
    """Each participant's confusion counts, per model and cell.

    Returns an array of shape (participant, model, cell, 4); the last axis counts true
    positives, false negatives, true negatives and false positives, where positive means
    a correct answer.
    """
    y = pred[Con.IS_CORRECT_COLUMN].to_numpy()
    p = pred[PRED_COL].to_numpy()
    for name, v in (("outcome", y), ("prediction", p)):
        bad = sorted(set(pd.unique(v)) - {0, 1})
        if bad:
            raise ValueError(f"every {name} must be 0 or 1; found {bad}")
    kind = np.where(y == 1, np.where(p == 1, 0, 1), np.where(p == 0, 2, 3))

    out = np.zeros((len(people), len(models), n_cells, 4))
    np.add.at(
        out,
        (people.get_indexer(pred[Con.PARTICIPANT_ID]), models.get_indexer(pred["model"]),
         cells.to_numpy(), kind),
        1,
    )
    # The pair test compares models on the same trials. Every model must have scored the
    # same number of trials, with the same outcomes, for each participant in each cell.
    per_model = np.stack([out[..., 0] + out[..., 1], out[..., 2] + out[..., 3]], axis=-1)
    if not (per_model == per_model[:, :1]).all():
        raise ValueError("the models did not score the same trials, so they cannot be paired")
    return out


def _balanced_accuracy(counts: np.ndarray) -> np.ndarray:
    """Balanced accuracy from confusion counts on the last axis (TP, FN, TN, FP). NaN where
    there are no correct answers or no wrong ones, because one half is then undefined."""
    tp, fn, tn, fp = np.moveaxis(counts, -1, 0)
    with np.errstate(invalid="ignore", divide="ignore"):
        return (tp / (tp + fn) + tn / (tn + fp)) / 2


def _test_scores(
    counts: np.ndarray, cell_table: pd.DataFrame, dataset: str,
) -> Dict[str, np.ndarray]:
    """Every test's score, built as `run_model_comparison` builds it.

    `counts` has shape (resample, model, cell, 4). Returns one array of shape
    (resample, model) per test, NaN for a resample in which the test has no score.
    """
    n = counts.sum(axis=-1)
    ba = _balanced_accuracy(counts)
    out: Dict[str, np.ndarray] = {}
    for test in TESTS[dataset]:
        if test in (AVERAGE_NOVELTY, POOLED):
            continue
        idx = np.flatnonzero(cell_table["test"].to_numpy() == test)
        n_t, ba_t = n[..., idx], ba[..., idx]
        # A cell with trials but no score leaves the test with no score; a cell with no
        # trials (nobody in it was drawn) counts for nothing.
        no_score = (np.isnan(ba_t) & (n_t > 0)).any(axis=-1)
        weighted = np.where(n_t > 0, ba_t * n_t, 0.0).sum(axis=-1)
        with np.errstate(invalid="ignore", divide="ignore"):
            score = weighted / n_t.sum(axis=-1)
        out[test] = np.where(no_score, np.nan, score)

    if dataset == "l1":
        out[AVERAGE_NOVELTY] = np.mean([out[t] for t in TESTS["l1"][:-1]], axis=0)
    else:
        out[POOLED] = _balanced_accuracy(counts.sum(axis=2))
    return out


def model_pairs(
    comparison: Mapping[str, pd.DataFrame],
    *,
    dataset: str,
    models: Optional[Sequence[str]] = None,
    n_boot: int = 10000,
    ci: float = 0.95,
    seed: int = 0,
) -> pd.DataFrame:
    """Every pair of models compared on every test of one dataset.

    `comparison` is what `run_model_comparison` returns, and `dataset` is "l1" or
    "knowqa". `models` picks the models and their order; by default every model with
    predictions on the dataset, in the comparison's order. A model that was not tested
    on the dataset has no predictions and cannot be paired.

    One row per test and pair, `model_a` before `model_b` in the model order:
    `difference` is `score_a` - `score_b`, with its interval, `p` and `p_adj_holm`;
    `n_pairs` is how many pairs the Holm correction counts. See the module docstring for
    how they are worked out.
    """
    pred = comparison["predictions"]
    pred = pred[pred["dataset"] == dataset]
    scores = comparison["scores"]
    scores = scores[scores["dataset"] == dataset].set_index(["test", "model"])

    available = list(dict.fromkeys(pred["model"]))
    if models is None:
        models = available
    unknown = [m for m in models if m not in available]
    if unknown:
        raise KeyError(
            f"no predictions on {dataset} for {unknown}; models with predictions: {available}"
        )
    if len(models) < 2:
        raise ValueError(f"need at least two models to compare, got {list(models)}")
    models = pd.Index(list(models))
    pred = pred[pred["model"].isin(models)]

    cell_cols = CELL_COLS[dataset]
    cells = pred.groupby(cell_cols, sort=True).ngroup()
    cell_table = pred[cell_cols].drop_duplicates().sort_values(cell_cols).reset_index(drop=True)
    people = pd.Index(sorted(pred[Con.PARTICIPANT_ID].unique()))
    counts = _confusion_counts(pred, cells, models, people, len(cell_table))

    # The scores with every participant counted once must be the reported ones.
    point = _test_scores(counts.sum(axis=0)[None], cell_table, dataset)
    for test, values in point.items():
        reported = scores.loc[[(test, m) for m in models], "balanced_accuracy"].to_numpy(float)
        if not np.allclose(values[0], reported, rtol=0, atol=1e-12):
            raise AssertionError(
                f"{dataset} {test}: recomputed scores {values[0]} differ from the "
                f"reported {reported}"
            )

    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(people), size=(n_boot, len(people)))
    weights = np.zeros((n_boot, len(people)))
    np.add.at(weights, (np.arange(n_boot)[:, None], draws), 1)
    boot_counts = (weights @ counts.reshape(len(people), -1)).reshape(n_boot, *counts.shape[1:])
    boot = _test_scores(boot_counts, cell_table, dataset)

    family = pred.drop_duplicates("model").set_index("model")[MODEL_FAMILY_COL]
    splits = scores["splits_pooled"].dropna().unique()
    lo_q, hi_q = 100 * (1 - ci) / 2, 100 * (1 + ci) / 2
    rows = []
    for test in TESTS[dataset]:
        used = ~np.isnan(boot[test]).any(axis=1)
        if not used.any():
            raise ValueError(f"{dataset} {test}: no resample had a score for every model")
        in_test = (
            pred[Con.PARTICIPANT_ID].nunique() if test in (AVERAGE_NOVELTY, POOLED)
            else pred.loc[pred["test"] == test, Con.PARTICIPANT_ID].nunique()
        )
        test_rows = []
        for (i, a), (j, b) in combinations(enumerate(models), 2):
            diffs = boot[test][used, i] - boot[test][used, j]
            test_rows.append({
                "dataset": dataset, "test": test, "model_a": a, "model_b": b,
                "score_a": point[test][0, i], "score_b": point[test][0, j],
                "difference": point[test][0, i] - point[test][0, j],
                "ci_low": np.percentile(diffs, lo_q),
                "ci_high": np.percentile(diffs, hi_q),
                "p": np.clip(
                    2 * min((diffs <= 0).mean(), (diffs >= 0).mean()), 1 / len(diffs), 1
                ),
                "n_participants": in_test,
                "n_boot_used": int(used.sum()),
                MODEL_FAMILY_COL: "+".join(sorted({family[a], family[b]})),
            })
        p_adj = multipletests([r["p"] for r in test_rows], method="holm")[1]
        for r, adj in zip(test_rows, p_adj):
            r["p_adj_holm"] = adj
            r["n_pairs"] = len(test_rows)
        rows += test_rows

    out = pd.DataFrame(rows).assign(
        n_boot=n_boot, ci=ci, seed=seed, splits_pooled="+".join(splits) if len(splits) else "",
    )
    return out[PAIR_COLS]
