"""The model-comparison figure: several models' balanced accuracy, one panel per test.

One figure per dataset, drawn from `comparison.run_model_comparison`. Study 1 has a panel
for each kind of held-out trial and one for their average; Study 2 has one for each
knowledge regime and one for all of them together.

Every panel lists the same models in the same order, so a model can be followed across a
row, and all panels share one x-axis. The bars start at chance (0.5), so a bar's length
is how far the model is above chance. Study 1's error bars are the interval across the
ten folds; Study 2 is one fit and one test set, so it has none. A model that was not
tested on the dataset is left out of the panels and named under the figure.

`plot_model_pairs` is its companion: the same panels and models, with every pair of models
compared by the test in `model_pairs.py`.

Every figure saves its numbers beside it; see `conventions.md`.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

from src.lib.plotting.output import save_output
from src.modeling.provenance import model_folder
from src.modeling.evaluate import AVERAGE_NOVELTY
from src.modeling.feature_sets import load_feature_sets
from src.modeling.models.logreg_model import TrialLevelLogRegModel
from src.analyses.correctness_prediction.comparison import (
    PAPER_MODELS,
    PLANNED_PAIR,
    POOLED,
    TESTS,
    run_model_comparison,
)
from src.analyses.correctness_prediction.model_pairs import model_pairs

ANALYSIS = "correctness_prediction"

# The balanced accuracy of a model that guesses. The bars start here.
CHANCE = 0.5

BAR_COLOR = "#4C72B0"
ERROR_COLOR = "#333333"
CHANCE_COLOR = "#888888"
GRID_COLOR = "#E5E5E5"

DATASET_TITLES = {
    "l1": "Study 1 (L1): ten-fold cross-validation",
    "knowqa": "Study 2 (KnowQA): trained on every Study 1 trial",
}

# Each panel's title: the name the tables use, then what it means.
TEST_TITLES = {
    "new_item": "new_item\nnew paragraph",
    "new_subject": "new_subject\nnew participant",
    "both": "both\nnew participant and paragraph",
    AVERAGE_NOVELTY: "average\nof the three",
    "no knowledge": "no knowledge",
    "partial knowledge": "partial knowledge",
    "full knowledge": "full knowledge",
    POOLED: "all regimes together",
}


def _panel_title(test: str, panel: pd.DataFrame, dataset: str) -> str:
    """The test's title; for Study 2, with how many trials it scored."""
    title = TEST_TITLES.get(test, test)
    if dataset != "knowqa":
        return title
    # Every tested model scores the same trials, so the panel has one count.
    counts = panel["n_scored"].dropna().unique()
    assert len(counts) == 1, f"{test}: the models scored different numbers of trials: {counts}"
    return f"{title}\n{int(counts[0])} trials"


def _shown_models(
    rows: pd.DataFrame, dataset: str, models: Optional[Sequence[str]],
) -> Tuple[List[str], List[str]]:
    """The models a figure of `dataset` shows, in order, and the ones it leaves out because
    they were not tested there. `rows` is the dataset's `scores`. By default every model,
    best first on the last panel (the average for Study 1, all regimes for Study 2)."""
    available = list(dict.fromkeys(rows["model"]))
    if models is None:
        chosen = available
    else:
        unknown = [m for m in models if m not in available]
        if unknown:
            raise KeyError(f"not in this comparison: {unknown}; it has {available}")
        chosen = list(models)
    rows = rows[rows["model"].isin(chosen)]

    # A model with no score on any test was not tested on this dataset.
    has_score = rows.groupby("model")["balanced_accuracy"].apply(lambda s: s.notna().any())
    shown = [m for m in chosen if has_score[m]]
    untested = [m for m in chosen if not has_score[m]]
    if not shown:
        raise ValueError(f"none of {chosen} was tested on {dataset}")
    if models is None:
        last = rows[rows["test"] == TESTS[dataset][-1]].set_index("model")["balanced_accuracy"]
        shown = sorted(shown, key=lambda m: -last[m])
    return shown, untested


def plot_model_comparison(
    comparison: Mapping[str, pd.DataFrame],
    *,
    dataset: str,
    models: Optional[Sequence[str]] = None,
    labels: Optional[Mapping[str, str]] = None,
    title: Optional[str] = None,
    show_values: bool = True,
    save: Optional[bool] = None,
    to_paper=None,
    close: Optional[bool] = None,
    **facets,
) -> Tuple[plt.Figure, pd.DataFrame]:
    """Each model's balanced accuracy on every test of one dataset, as bars.

    `comparison` is what `run_model_comparison` returns, and `dataset` is "l1" or
    "knowqa". `models` picks the models to show, top to bottom; by default every model
    in the comparison, best first on the last panel (the average for Study 1, all
    regimes for Study 2). `labels` maps a model to its display name; by default it is
    shown by its name and number of features. `show_values` writes each score beside
    its bar.

    Saved with the scores it shows and, for Study 1, the cross-validation rows behind
    them, in the folder of the model class that made the scores (`logreg/`, `glmm/`;
    `glmm+logreg/` for a comparison that mixes them). `**facets` go into the file name, e.g. `models="paper"`, so figures of
    different model sets do not overwrite each other.

    Returns the figure and the scores it shows.
    """
    if dataset not in TESTS:
        raise KeyError(f"dataset must be one of {sorted(TESTS)}, got {dataset!r}")
    tests = TESTS[dataset]
    scores = comparison["scores"]
    rows = scores[scores["dataset"] == dataset]
    shown, untested = _shown_models(rows, dataset, models)
    rows = rows[rows["model"].isin(shown + untested)]

    n_features = rows.drop_duplicates("model").set_index("model")["n_features"]
    names = [
        labels[m] if labels and m in labels
        else f"{m}\n{int(n_features[m])} feature{'' if n_features[m] == 1 else 's'}"
        for m in shown
    ]

    # One x-axis for every panel: from below chance (or the lowest score) to past the
    # highest interval, with room for the value labels.
    ends = rows[rows["model"].isin(shown)][["balanced_accuracy", "ci_low", "ci_high"]].to_numpy(float)
    x_lo = min(CHANCE, np.nanmin(ends)) - 0.03
    x_hi = np.nanmax(ends) + (0.09 if show_values else 0.03)

    y = np.arange(len(shown))
    fig, axes = plt.subplots(
        1, len(tests), sharey=True, sharex=True, layout="constrained",
        figsize=(2.6 * len(tests) + 2.4, 0.5 * len(shown) + 1.8),
    )
    axes = np.atleast_1d(axes)

    for ax, test in zip(axes, tests):
        panel = rows[rows["test"] == test].set_index("model").reindex(shown)
        values = panel["balanced_accuracy"].to_numpy(float)
        lows = panel["ci_low"].to_numpy(float)
        highs = panel["ci_high"].to_numpy(float)
        has_value = np.isfinite(values)
        has_ci = has_value & np.isfinite(lows) & np.isfinite(highs)

        ax.barh(
            y[has_value], values[has_value] - CHANCE, left=CHANCE,
            height=0.62, color=BAR_COLOR, zorder=2,
        )
        if has_ci.any():
            ax.errorbar(
                values[has_ci], y[has_ci],
                xerr=np.vstack([values[has_ci] - lows[has_ci], highs[has_ci] - values[has_ci]]),
                fmt="none", ecolor=ERROR_COLOR, elinewidth=1.1, capsize=3, zorder=3,
            )
        # Dashed because it is a threshold, not part of the grid.
        ax.axvline(CHANCE, color=CHANCE_COLOR, linestyle="--", linewidth=1, zorder=1)

        if show_values:
            for yi, value, end, ok in zip(y, values, np.where(has_ci, highs, values), has_value):
                if ok:
                    ax.text(end + 0.008, yi, f"{value:.3f}", va="center", fontsize=8.5)
                else:
                    # A tested model with no score on this one test: e.g. a regime
                    # with only correct answers, where balanced accuracy is undefined.
                    ax.text(CHANCE + 0.008, yi, "no score", va="center", fontsize=8.5,
                            color=CHANCE_COLOR)

        ax.set_title(_panel_title(test, panel, dataset), fontsize=10)
        ax.set_xlim(x_lo, x_hi)
        ax.grid(axis="x", color=GRID_COLOR, linewidth=0.8, zorder=0)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(axis="y", length=0)
        ax.tick_params(axis="x", labelsize=8.5)

    axes[0].set_yticks(y)
    axes[0].set_yticklabels(names, fontsize=9)
    axes[0].invert_yaxis()  # first model at the top; shared by every panel

    fig.suptitle(title or DATASET_TITLES[dataset], fontsize=12)
    fig.supxlabel("balanced accuracy  (dashed line: chance)", fontsize=10)

    if untested:
        notes: Dict[str, List[str]] = {}
        for m in untested:
            notes.setdefault(rows.loc[rows["model"] == m, "note"].iloc[0], []).append(m)
        # Just below the figure's edge, under the axis label. The tight crop that
        # `save_output` and notebooks use takes it in.
        fig.text(
            0.01, 0.0,
            "\n".join(f"Not shown -- {note}: {', '.join(ms)}" for note, ms in notes.items()),
            fontsize=8.5, color="#555555", va="top", ha="left",
        )

    # The scores in panel order, then model order (untested models last).
    order = {m: i for i, m in enumerate(shown + untested)}
    plotted = (
        rows.assign(
            _test=rows["test"].map({t: i for i, t in enumerate(tests)}),
            _model=rows["model"].map(order),
        )
        .sort_values(["_test", "_model"])
        .drop(columns=["_test", "_model"])
        .reset_index(drop=True)
    )
    tables = {"scores": plotted}
    if dataset == "l1":
        folds = comparison["folds"]
        tables["folds"] = folds[folds["model"].isin(shown)]

    # In the folder of the model class(es) the scores came from (`modeling/provenance.py`).
    subdir = model_folder(plotted, facets.pop("subdir", None))
    save_output(
        fig,
        analysis=ANALYSIS,
        plot="model_comparison",
        tables=tables,
        save=save,
        to_paper=to_paper,
        close=close,
        subdir=subdir,
        dataset=dataset,
        **facets,
    )
    return fig, plotted


# The pair matrix: blue where the row's model scores higher, red where the column's does,
# light gray at no difference.
PAIR_CMAP = LinearSegmentedColormap.from_list("model_pairs", ["#C44E52", "#EFEFEF", BAR_COLOR])
# No level below 0.01: the smallest p the resamples can give is 1 / n_boot, which the
# correction multiplies by the number of pairs (10,000 resamples, 28 pairs: 0.0028).
STARS = ((0.01, "**"), (0.05, "*"))

# What `splits_pooled` means, in words for the figure.
SPLIT_WORDS = {
    "val": "the validation half",
    "test": "the test half",
    "test+val": "both halves (validation and test)",
}


def _stars(p: float) -> str:
    """Stars for a p-value: ** below 0.01, * below 0.05, else none."""
    return next((s for cut, s in STARS if p < cut), "")


def _signed(value: float) -> str:
    """A difference with its sign to three decimals, and a plain 0.000 when it rounds
    to zero, rather than "-0.000"."""
    text = f"{value:+.3f}"
    return "0.000" if text in ("+0.000", "-0.000") else text


def plot_model_pairs(
    comparison: Mapping[str, pd.DataFrame],
    *,
    dataset: str,
    models: Optional[Sequence[str]] = None,
    labels: Optional[Mapping[str, str]] = None,
    title: Optional[str] = None,
    n_boot: int = 10000,
    ci: float = 0.95,
    seed: int = 0,
    save: Optional[bool] = None,
    to_paper=None,
    close: Optional[bool] = None,
    **facets,
) -> Tuple[plt.Figure, pd.DataFrame]:
    """Is one model's score higher than another's? Every pair of models, on every test of
    one dataset, as one matrix per test.

    The companion of `plot_model_comparison`: same arguments, same panels, and the models
    in the same order. The pairs are tested by `model_pairs.model_pairs`, which resamples
    participants; `n_boot`, `ci` and `seed` are passed to it.

    Each cell above the diagonal is the row's model's score minus the column's, coloured
    blue where the row's model is higher and red where it is lower, with stars for the
    p-value corrected for the number of pairs in that panel (Holm). With two models in
    `models` there is one pair, and nothing to correct for. The diagonal shows each
    model's own score. Models are numbered down the side; the numbers along the top are
    the same models.

    Saved with the pair table, in the folder of the model class that made the scores, as
    `model_comparison_pairs`. `**facets` go into the file name, as in
    `plot_model_comparison`. Returns the figure and the pair table.
    """
    if dataset not in TESTS:
        raise KeyError(f"dataset must be one of {sorted(TESTS)}, got {dataset!r}")
    tests = TESTS[dataset]
    scores = comparison["scores"]
    rows = scores[scores["dataset"] == dataset]
    shown, untested = _shown_models(rows, dataset, models)
    pairs = model_pairs(comparison, dataset=dataset, models=shown, n_boot=n_boot, ci=ci, seed=seed)

    n_features = rows.drop_duplicates("model").set_index("model")["n_features"]
    names = [
        f"{i}  " + (labels[m] if labels and m in labels else f"{m}  ({int(n_features[m])})")
        for i, m in enumerate(shown, start=1)
    ]

    k = len(shown)
    order = {m: i for i, m in enumerate(shown)}
    # One colour scale for every panel, even around 0.
    limit = float(pairs["difference"].abs().max()) or 0.01

    # With few models the matrix is small, so the panels get a minimum size: room for
    # their two-line titles, and for the colour bar's label beside them.
    fig, axes = plt.subplots(
        1, len(tests), layout="constrained",
        figsize=(len(tests) * max(0.48 * k + 0.5, 2.4) + 3.2, max(0.48 * k + 1.3, 3.0)),
    )
    axes = np.atleast_1d(axes)
    for ax, test in zip(axes, tests):
        panel = pairs[pairs["test"] == test]
        matrix = np.full((k, k), np.nan)
        for r in panel.itertuples():
            matrix[order[r.model_a], order[r.model_b]] = r.difference
        # Cells drawn as shapes, with a white line between them. (Drawn as an image, they
        # are snapped to whole pixels and can leave a strip of colour past the line.)
        edges = np.arange(k + 1) - 0.5
        image = ax.pcolormesh(
            edges, edges, np.ma.masked_invalid(matrix), cmap=PAIR_CMAP, vmin=-limit, vmax=limit,
            edgecolors="white", linewidth=2,
        )
        ax.set_aspect("equal")
        ax.set_xlim(edges[0], edges[-1])
        ax.set_ylim(edges[-1], edges[0])   # first model at the top

        for r in panel.itertuples():
            i, j = order[r.model_a], order[r.model_b]
            # White text on the strongest colours, dark text elsewhere.
            ink = "white" if abs(r.difference) > 0.6 * limit else "#222222"
            # The difference in the upper part of the cell, the stars large and bold below
            # it, so the significant cells can be picked out at a glance.
            ax.text(j, i - 0.17, _signed(r.difference),
                    ha="center", va="center", fontsize=7, color=ink)
            ax.text(j, i + 0.22, _stars(r.p_adj_holm),
                    ha="center", va="center", fontsize=12, fontweight="bold", color=ink)
        own = rows[rows["test"] == test].set_index("model")["balanced_accuracy"]
        for m, i in order.items():
            ax.text(i, i, f"{own[m]:.3f}", ha="center", va="center", fontsize=7,
                    color="#555555", style="italic")

        ax.tick_params(which="both", length=0)
        ax.spines[:].set_visible(False)
        ax.set_xticks(range(k))
        ax.set_xticklabels(range(1, k + 1), fontsize=8.5)
        ax.xaxis.set_ticks_position("top")
        ax.set_yticks(range(k))
        ax.set_yticklabels(names if ax is axes[0] else [], fontsize=8.5)
        ax.set_title(_panel_title(test, rows[rows["test"] == test], dataset), fontsize=10)

    fig.colorbar(image, ax=axes, shrink=0.8, pad=0.01,
                 label="row's score minus column's\n(balanced accuracy)")
    pair_words = f"{shown[0]} against {shown[1]}" if k == 2 else "each pair of models"
    fig.suptitle(title or f"{DATASET_TITLES[dataset]}: {pair_words}", fontsize=12)

    splits = pairs["splits_pooled"].iloc[0]
    n_pairs = int(pairs["n_pairs"].iloc[0])
    if n_pairs == 1:
        stars = (
            f"Stars: p from {n_boot} resamples of participants; one pair, so no correction. "
            f"* p < 0.05, ** p < 0.01. The smallest p {n_boot} resamples can give is 1/{n_boot}."
        )
    else:
        stars = (
            f"Stars: p corrected for the {n_pairs} pairs in each panel (Holm), from {n_boot} "
            f"resamples of participants. * p < 0.05, ** p < 0.01. The smallest p {n_boot} "
            f"resamples can give is 1/{n_boot}, or {min(1.0, n_pairs / n_boot):.4g} after the "
            f"correction."
        )
    notes = [f"{stars} Diagonal: the model's own score."]
    if splits:
        notes.append(f"Study 1 scores {SPLIT_WORDS[splits]} of the held-out trials.")
    if untested:
        notes.append(f"Not shown -- not tested on this dataset: {', '.join(untested)}")
    fig.text(0.01, 0.0, "\n".join(notes), fontsize=8.5, color="#555555", va="top", ha="left")

    subdir = model_folder(pairs, facets.pop("subdir", None))
    save_output(
        fig,
        analysis=ANALYSIS,
        plot="model_comparison_pairs",
        tables={"pairs": pairs},
        save=save,
        to_paper=to_paper,
        close=close,
        subdir=subdir,
        dataset=dataset,
        **facets,
    )
    return fig, pairs


def run_model_comparison_figures(
    word_df: pd.DataFrame,
    *,
    model_builder: Callable[[], Any] = TrialLevelLogRegModel,
    save: Optional[bool] = None,
    to_paper=None,
    verbose: bool = True,
) -> Dict[str, pd.DataFrame]:
    """The paper's model comparison: the sets in `PAPER_MODELS`, from
    `configs/feature_sets/`, scored on Study 1 and Study 2, one figure each, and the
    pair tests for Study 1: every pair, and `PLANNED_PAIR` on its own. Returns the
    comparison. `model_builder` as in `run_model_comparison`: the logistic regression by
    default.

    Study 1 scores only the validation half of the held-out trials (`docs/conventions.md`).
    Study 2 has no validation half, so it gets the bars but no pair test.
    """
    saved = load_feature_sets()
    models = {name: saved[name] for name in PAPER_MODELS}
    comparison = run_model_comparison(
        word_df, models, model_builder=model_builder, eval_split="val", verbose=verbose,
    )
    for dataset in TESTS:
        plot_model_comparison(comparison, dataset=dataset, save=save, to_paper=to_paper, close=True)
    plot_model_pairs(comparison, dataset="l1", save=save, to_paper=to_paper, close=True)
    plot_model_pairs(
        comparison, dataset="l1", models=list(PLANNED_PAIR),
        save=save, to_paper=to_paper, close=True, pairs="planned",
    )
    return comparison
