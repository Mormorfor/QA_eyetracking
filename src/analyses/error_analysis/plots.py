"""Figures for the error analysis: which mistakes the model makes, and whether guessing explains them.

Eleven figures.

Two show what the errors are: a bar chart of the four quadrants for one regime,
and the same chart side by side for all three. The three panels have independent
y-axes, because each regime pools only the trials that match it and the counts
differ several-fold -- compare the shapes, not the heights.

Two show whether the imbalance survives the lucky-guess correction, plotting the
FN/FP ratio for each guessing chance and each of the two ways of placing the
guesses. Here the y-axis is shared, because a ratio has no units and comparing
regimes is the point.

The fifth asks where the two kinds of error come out equal, sweeping the
guessing chance and drawing the two placement rules as a band around it.

The sixth is the confusion matrix drawn as a matrix. Same four numbers as the
bar chart, laid out as what-the-participant-did by what-the-model-said. It is
here rather than in `lib.plotting.confusion` because that one names its axes by
class value (`true_1`, `pred_0`), and what matters here is which cell is which
and that "positive" means the participant got it right.

Two use error rates instead of counts: the share of correct answers the model
called wrong (FN rate) and the share of wrong answers it called correct (FP
rate). One splits each regime's FN/FP into the rate ratio and the class sizes.
The other asks at what guessing chance the two rates come out equal, one curve
per placement rule, with the count balance point beside it.

The last three are about the threshold. One draws several models' error rates
as the threshold moves, against the threshold and against the share of trials
called correct. One shows how the guessing chance that would balance the errors
moves with the threshold. One shows, in the ideal case, where balanced class
weights put the 0.5 threshold on the real chance of a correct answer.

Every figure saves its numbers beside it; see `conventions.md`. Each is saved in the
folder of the model whose predictions it shows (`logreg/`, `glmm/`), read from the
predictions themselves (`modeling/provenance.py`); a figure of several models goes in a
folder naming all of them (`glmm+logreg/`).
"""

from __future__ import annotations

from typing import Dict, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.lib.plotting.output import save_output
from src.modeling.provenance import model_folder
from src.modeling.confusion import (
    QUAD_COLORS,
    QUAD_LABELS,
    QUAD_ORDER,
    confusion_counts,
    counts_to_frame,
)
from src.analyses.error_analysis.compute import (
    GUESS_MODES,
    GUESS_RATES,
    MODE_LABELS,
    REGIME_TITLES,
    VAL_REGIMES,
    balance_point,
    build_trial_prediction_table,
    confusion_summary,
    error_rates_by_regime,
    error_rates_by_threshold,
    fn_fp_ratio,
    guessing_balance_by_threshold,
    guessing_scenarios,
    guessing_scenarios_by_regime,
    quadrants_by_regime,
    rate_balance_point,
    ratio_curve,
    reweighted_probability,
    threshold_summary,
)

ANALYSIS = "error_analysis"

# What the single-panel figures use unless told otherwise: a reader the model has
# not seen, on an item it has not seen. The strict case the paper leads with.
HEADLINE_REGIME = "val_unseen_subject_unseen_item"

# Colours for the two ways of placing the lucky guesses. Separate from the
# quadrant colours because nothing in those figures is a quadrant.
MODE_COLORS = {"excuse_false_negatives": "#4C72B0", "proportional": "#DD8452"}

# How each model is named in figure titles, by its `model_family`.
MODEL_TITLES = {
    "logreg": "logistic regression",
    "glmm": "mixed model, fixed effects only",
    "glmm_known": "mixed model, known intercepts",
    "tree": "decision tree",
}


def _model_and_threshold(preds: pd.DataFrame) -> str:
    """The model's name and its threshold, for a figure title.

    The figures use the model's own labels (`y_pred`), which call a trial correct when
    its probability (`y_prob`) is above 0.5. The check makes sure that is the rule that
    made them, so the title cannot state the wrong threshold.
    """
    called = (preds["y_prob"] > 0.5).to_numpy()
    assert (called == preds["y_pred"].astype(bool).to_numpy()).all(), (
        "y_pred is not y_prob > 0.5, so 'threshold 0.5' in the title would be wrong"
    )
    return f"{MODEL_TITLES[model_folder(preds)]}; threshold 0.5"


# ---------------------------------------------------------------------------
# What the errors are
# ---------------------------------------------------------------------------


def plot_confusion_quadrants(
    trials: pd.DataFrame,
    *,
    regime: str = HEADLINE_REGIME,
    title: Optional[str] = None,
    save: Optional[bool] = None,
    to_paper=None,
    close: Optional[bool] = None,
) -> Tuple[plt.Figure, pd.Series]:
    """Bar chart of the four quadrants for one regime. Returns the figure and the counts."""
    counts = confusion_counts(trials)

    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    ax.bar(
        [QUAD_LABELS[q] for q in QUAD_ORDER],
        [counts[q] for q in QUAD_ORDER],
        color=[QUAD_COLORS[q] for q in QUAD_ORDER],
    )
    ax.set_ylabel("trials")
    ax.set_title(
        title
        or f"Confusion quadrants - general model\n{REGIME_TITLES.get(regime, regime)} (n={len(trials)})"
    )
    plt.xticks(rotation=20, ha="right")
    plt.tight_layout()

    save_output(
        fig,
        analysis=ANALYSIS,
        plot="confusion_quadrants",
        subdir=model_folder(trials),
        tables={"counts": counts_to_frame(counts)},
        save=save,
        to_paper=to_paper,
        close=close,
        regime=regime,
    )
    return fig, counts


def plot_confusion_quadrants_by_regime(
    preds: pd.DataFrame,
    *,
    regimes: Sequence[str] = tuple(VAL_REGIMES),
    save: Optional[bool] = None,
    to_paper=None,
    close: Optional[bool] = None,
) -> Tuple[plt.Figure, pd.DataFrame]:
    """The same bar chart for every held-out regime, side by side.

    The y-axes are independent on purpose. Each regime pools only its own trials,
    so the counts differ several-fold and one axis would flatten two panels to
    nothing. Compare the shapes.
    """
    summary = quadrants_by_regime(preds, regimes=regimes)

    fig, axes = plt.subplots(1, len(regimes), figsize=(15, 3.8))
    axes = np.atleast_1d(axes)

    for ax, regime in zip(axes, regimes):
        rows = summary[summary["regime"] == regime].set_index("quadrant")
        n = int(rows["n_regime_trials"].iloc[0])
        ax.bar(
            [QUAD_LABELS[q] for q in QUAD_ORDER],
            [int(rows.loc[q, "n_trials"]) for q in QUAD_ORDER],
            color=[QUAD_COLORS[q] for q in QUAD_ORDER],
        )
        ax.set_title(f"{REGIME_TITLES.get(regime, regime)} (n={n})", fontsize=11)
        ax.set_ylabel("trials")
        ax.tick_params(axis="x", rotation=20)
        for lbl in ax.get_xticklabels():
            lbl.set_ha("right")

    fig.suptitle("Confusion quadrants - general model, by held-out regime", fontsize=13)
    plt.tight_layout()

    save_output(
        fig,
        analysis=ANALYSIS,
        plot="confusion_quadrants_by_regime",
        subdir=model_folder(preds),
        tables={"counts": summary},
        save=save,
        to_paper=to_paper,
        close=close,
    )
    return fig, summary


def plot_confusion_matrix(
    trials: pd.DataFrame,
    *,
    regime: str = HEADLINE_REGIME,
    normalize: bool = True,
    title: Optional[str] = None,
    save: Optional[bool] = None,
    to_paper=None,
    close: Optional[bool] = None,
) -> Tuple[plt.Figure, pd.DataFrame]:
    """The four quadrants as a matrix: what the participant did by what the model said.

    Rows are the participant's answer, columns the model's, so the diagonal is
    the model getting it right. Each cell shows its quadrant name as well as its
    number.

    `normalize` changes the colour only; both numbers are always printed. It
    defaults to row shares because the counts are so lopsided -- four in five
    answers are correct -- that on a raw scale the three smaller cells are the
    same shade of white. By row, the top is sensitivity and the bottom is
    specificity, which is what compares across regimes of different sizes.
    """
    counts = confusion_counts(trials)

    # Rows: participant correct, participant wrong. Columns: model says correct,
    # model says wrong. Laid out so the quadrant names fall where the docstring
    # in `modeling/confusion.py` draws them.
    grid = np.array(
        [[counts["TP"], counts["FN"]],
         [counts["FP"], counts["TN"]]],
        dtype=float,
    )
    names = np.array([["TP", "FN"], ["FP", "TN"]])

    row_totals = grid.sum(axis=1, keepdims=True)
    shown = grid.copy()
    if normalize:
        safe = np.where(row_totals == 0, 1.0, row_totals)
        shown = grid / safe

    index = ["participant correct", "participant wrong"]
    columns = ["model says correct", "model says wrong"]
    matrix = pd.DataFrame(shown, index=index, columns=columns)

    fig, ax = plt.subplots(figsize=(6.0, 4.6))
    im = ax.imshow(shown, cmap="Blues")

    ax.set_xticks(range(2), labels=columns)
    ax.set_yticks(range(2), labels=index)
    ax.set_xlabel("what the model predicted")
    ax.set_ylabel("what the participant did")
    ax.set_title(
        title
        or f"Confusion matrix - general model\n{REGIME_TITLES.get(regime, regime)} (n={len(trials)})"
    )

    # Annotate each cell with the quadrant name, the count and the row share, in
    # whichever colour stays readable against the cell.
    threshold = shown.max() / 2 if shown.max() else 0.5
    for i in range(2):
        for j in range(2):
            share = grid[i, j] / row_totals[i, 0] if row_totals[i, 0] else np.nan
            text = (
                f"{names[i, j]}\n{int(grid[i, j]):,}\n{share:.1%} of row"
                if np.isfinite(share)
                else f"{names[i, j]}\n{int(grid[i, j]):,}"
            )
            ax.text(
                j, i, text,
                ha="center", va="center", fontsize=10,
                color="white" if shown[i, j] > threshold else "black",
            )

    fig.colorbar(im, ax=ax, label="row share" if normalize else "trials")
    plt.tight_layout()

    # The saved table always carries the counts, never the normalized view: a
    # share can be recomputed from counts, the reverse needs the totals back.
    table = counts_to_frame(counts)
    save_output(
        fig,
        analysis=ANALYSIS,
        plot="confusion_matrix",
        subdir=model_folder(trials),
        tables={"counts": table},
        save=save,
        to_paper=to_paper,
        close=close,
        regime=regime,
        scale="normalized" if normalize else "raw",
    )
    return fig, matrix


# ---------------------------------------------------------------------------
# Whether guessing explains them
# ---------------------------------------------------------------------------


def _annotate_clamped(ax, clamped: bool) -> None:
    """Mark a panel where the correction ran out of trials to move.

    On the figure and not only in the table: a clamped bar is not on the same
    footing as the others, and reading it as if it were understates the ratio.
    """
    if clamped:
        ax.text(
            0.99, 0.97, "* estimate exceeds the trials available",
            transform=ax.transAxes, ha="right", va="top",
            fontsize=8, color="#C44E52",
        )


def plot_guessing_scenarios(
    counts: pd.Series,
    *,
    regime: str = HEADLINE_REGIME,
    rates: Sequence[Tuple[str, float]] = tuple(GUESS_RATES),
    modes: Sequence[str] = tuple(GUESS_MODES),
    save: Optional[bool] = None,
    to_paper=None,
    close: Optional[bool] = None,
) -> Tuple[plt.Figure, pd.DataFrame]:
    """FN/FP ratio for each guessing chance and placement rule, against the raw ratio.

    The dashed line is the ratio as observed. A bar below it means guessing
    accounts for part of the imbalance; a bar near 1 means it accounts for
    nearly all of it.
    """
    table = guessing_scenarios(counts, rates=rates, modes=modes, regime=regime)
    raw_ratio = fn_fp_ratio(float(counts["FP"]), float(counts["FN"]))

    fig, ax = plt.subplots(figsize=(7.0, 4.2))
    x = np.arange(len(rates))
    offsets = np.linspace(-0.19, 0.19, len(modes)) if len(modes) > 1 else [0.0]

    for mode, off in zip(modes, offsets):
        rows = table[table["mode"] == mode].set_index("scenario")
        ratios = [rows.loc[f"guess {name}", "FN/FP"] for name, _ in rates]
        ratios = [np.nan if not np.isfinite(r) else r for r in ratios]
        bars = ax.bar(
            x + off, ratios, width=0.36,
            color=MODE_COLORS.get(mode, "#888888"), label=MODE_LABELS.get(mode, mode),
        )
        ax.bar_label(bars, fmt="%.2f", fontsize=8, padding=2)

    if np.isfinite(raw_ratio):
        ax.axhline(raw_ratio, ls="--", c="grey", label=f"raw = {raw_ratio:.1f}")
    ax.axhline(1.0, ls=":", c="black", lw=1, label="FN = FP")

    ax.set_xticks(x, labels=[f"p = {name}" for name, _ in rates])
    ax.set_ylabel("FN / FP")
    # The three rates are "ruled out two of the four options, one, none", which
    # is the reading a reader needs to judge whether any of them is plausible.
    ax.set_xlabel("assumed chance a non-knower guesses correctly\n(options ruled out: 2, 1, 0)")
    ax.set_title(
        f"Does guessing explain the FN / FP imbalance?\n"
        f"{REGIME_TITLES.get(regime, regime)}"
    )
    ax.legend(fontsize=8)
    _annotate_clamped(ax, bool(table["clamped"].any()))
    plt.tight_layout()

    save_output(
        fig,
        analysis=ANALYSIS,
        plot="guessing_scenarios",
        subdir=model_folder(counts),
        tables={"scenarios": table},
        save=save,
        to_paper=to_paper,
        close=close,
        regime=regime,
    )
    return fig, table


def plot_guessing_scenarios_by_regime(
    preds: pd.DataFrame,
    *,
    regimes: Sequence[str] = tuple(VAL_REGIMES),
    rates: Sequence[Tuple[str, float]] = tuple(GUESS_RATES),
    modes: Sequence[str] = tuple(GUESS_MODES),
    save: Optional[bool] = None,
    to_paper=None,
    close: Optional[bool] = None,
) -> Tuple[plt.Figure, pd.DataFrame]:
    """The guessing correction for every held-out regime, on one shared y-axis.

    Shared here, unlike the quadrant panels, because a ratio has no units and
    comparing regimes is the question.
    """
    table = guessing_scenarios_by_regime(preds, regimes=regimes, rates=rates, modes=modes)

    fig, axes = plt.subplots(1, len(regimes), figsize=(16, 4.4), sharey=True)
    axes = np.atleast_1d(axes)
    x = np.arange(len(rates))
    offsets = np.linspace(-0.19, 0.19, len(modes)) if len(modes) > 1 else [0.0]

    for ax, regime in zip(axes, regimes):
        sub = table[table["regime"] == regime]
        raw_ratio = float(sub.loc[sub["scenario"] == "raw", "FN/FP"].iloc[0])

        for mode, off in zip(modes, offsets):
            rows = sub[sub["mode"] == mode].set_index("scenario")
            ratios = [rows.loc[f"guess {name}", "FN/FP"] for name, _ in rates]
            ratios = [np.nan if not np.isfinite(r) else r for r in ratios]
            bars = ax.bar(
                x + off, ratios, width=0.36,
                color=MODE_COLORS.get(mode, "#888888"),
                label=MODE_LABELS.get(mode, mode),
            )
            ax.bar_label(bars, fmt="%.2f", fontsize=8, padding=2)

        if np.isfinite(raw_ratio):
            ax.axhline(raw_ratio, ls="--", c="grey", label=f"raw = {raw_ratio:.1f}")
        ax.axhline(1.0, ls=":", c="black", lw=1)
        ax.set_xticks(x, labels=[f"p = {name}" for name, _ in rates])
        n = int(sub["n_trials"].iloc[0])
        ax.set_title(
            f"{REGIME_TITLES.get(regime, regime)}\n(n={n}, raw FN/FP = {raw_ratio:.1f})",
            fontsize=11,
        )
        ax.set_xlabel("guess-success rate")
        ax.legend(fontsize=7)
        _annotate_clamped(ax, bool(sub["clamped"].any()))

    axes[0].set_ylabel("FN / FP")
    fig.suptitle("Does guessing explain the imbalance? By held-out regime", fontsize=13)
    plt.tight_layout()

    save_output(
        fig,
        analysis=ANALYSIS,
        plot="guessing_scenarios_by_regime",
        subdir=model_folder(preds),
        tables={"scenarios": table},
        save=save,
        to_paper=to_paper,
        close=close,
    )
    return fig, table


def plot_guessing_balance(
    counts: pd.Series,
    *,
    regime: str = HEADLINE_REGIME,
    p_grid: Optional[Sequence[float]] = None,
    marks: Sequence[Tuple[str, float]] = tuple(GUESS_RATES),
    save: Optional[bool] = None,
    to_paper=None,
    close: Optional[bool] = None,
) -> Tuple[plt.Figure, pd.DataFrame]:
    """FN/FP against the guessing chance, with the two placement rules as a band.

    The band is how much the unknown split matters. It closes to a single point
    where the ratio crosses 1, because the gap `FN - FP` loses exactly one trial
    per lucky guess whichever way that guess moves -- so the crossing depends
    only on `p`. See `compute.balance_point`.

    The three chances the scenario tables report are marked on it. Past the
    dotted grey line there are more estimated lucky guesses than false negatives
    to move, so `excuse_false_negatives` runs out and the band stops meaning what
    it means to the left of it.
    """
    curve = ratio_curve(counts, p_grid=p_grid)
    bal = balance_point(counts)
    p_star = bal["p_star"]

    wide = curve.pivot(index="p", columns="mode", values="FN/FP")
    lo = wide.min(axis=1)
    hi = wide.max(axis=1)

    fig, ax = plt.subplots(figsize=(7.4, 4.6))
    ax.fill_between(wide.index, lo, hi, color="#4C72B0", alpha=0.18,
                    label="between the two placement rules")
    for mode in wide.columns:
        ax.plot(wide.index, wide[mode], lw=1.8,
                color=MODE_COLORS.get(mode, "#888888"), label=MODE_LABELS.get(mode, mode))

    ax.axhline(1.0, ls=":", c="black", lw=1)
    ax.text(float(wide.index.max()), 1.0, "FN = FP ", va="bottom", ha="right", fontsize=8)

    if np.isfinite(p_star):
        ax.axvline(p_star, ls="--", c="#C44E52", lw=1.2)
        ax.plot([p_star], [1.0], "o", color="#C44E52", ms=6, zorder=5)
        ax.annotate(
            f"balances at p = {p_star:.3f}\n(needs {bal['n_lucky_needed']:.0f} lucky guesses)",
            xy=(p_star, 1.0), xytext=(p_star - 0.26, 2.4),
            fontsize=9, color="#C44E52",
            arrowprops=dict(arrowstyle="->", color="#C44E52", lw=1),
        )

    y_top = min(9.0, float(hi.max()) * 1.1)
    for name, p in marks:
        if wide.index.min() <= p <= wide.index.max():
            ax.plot([p, p], [0, y_top], c="grey", lw=0.8, alpha=0.5, zorder=0)
            ax.text(p, y_top * 0.985, f"p = {name}", ha="center", va="top",
                    fontsize=8, color="grey")

    # Past here the estimate wants to move more trials than there are false
    # negatives, so `excuse_false_negatives` runs out and its curve flattens.
    clamped = curve.loc[curve["clamped"], "p"]
    if len(clamped):
        p_clamp = float(clamped.min())
        ax.axvspan(p_clamp, float(wide.index.max()), color="grey", alpha=0.10)
        ax.text(p_clamp, y_top * 0.02, " estimate exceeds\n the false negatives",
                fontsize=7, color="grey", va="bottom", ha="left")

    ax.set_xlabel("assumed chance a non-knower guesses correctly (p)")
    ax.set_ylabel("FN / FP")
    ax.set_ylim(0, y_top)
    ax.set_title(
        f"Where the errors balance\n{REGIME_TITLES.get(regime, regime)}"
    )
    # Lower left: the only corner no curve passes through, and it leaves the
    # p marks along the top readable.
    ax.legend(fontsize=8, loc="lower left")
    plt.tight_layout()

    save_output(
        fig,
        analysis=ANALYSIS,
        plot="guessing_balance",
        subdir=model_folder(counts),
        tables={"curve": curve, "balance": pd.DataFrame([bal])},
        save=save,
        to_paper=to_paper,
        close=close,
        regime=regime,
    )
    return fig, curve


# ---------------------------------------------------------------------------
# The same in rates
# ---------------------------------------------------------------------------


def plot_error_rates_by_regime(
    preds: pd.DataFrame,
    *,
    regimes: Sequence[str] = tuple(VAL_REGIMES),
    save: Optional[bool] = None,
    to_paper=None,
    close: Optional[bool] = None,
) -> Tuple[plt.Figure, pd.DataFrame]:
    """FN rate and FP rate for every regime, and how they make up FN / FP.

    Two bars per regime: the share of correct answers the model called wrong,
    and the share of wrong answers it called correct. Rates have no units, so
    the regimes share one axis. Under each pair is the split

        FN / FP = (FN rate / FP rate) x (correct answers / wrong answers)

    so the part of the count ratio that is only class sizes can be read off.
    """
    table = error_rates_by_regime(preds, regimes=regimes)

    fig, ax = plt.subplots(figsize=(9.0, 4.8))
    x = np.arange(len(table))
    for col, quad, off in [("FN_rate", "FN", -0.19), ("FP_rate", "FP", 0.19)]:
        bars = ax.bar(x + off, table[col], width=0.36, color=QUAD_COLORS[quad],
                      label=f"{QUAD_LABELS[quad]} rate")
        ax.bar_label(bars, fmt="%.3f", fontsize=8, padding=2)

    ax.set_xticks(
        x,
        labels=[
            f"{row.regime_title}\n(n={row.n_trials})\n"
            f"rates {row['FN_rate/FP_rate']:.2f} x classes {row.class_ratio:.2f}"
            f" = FN/FP {row['FN/FP']:.2f}"
            for _, row in table.iterrows()
        ],
        fontsize=9,
    )
    ax.set_ylabel("share of that kind of answer the model got wrong")
    ax.set_ylim(0, float(table[["FN_rate", "FP_rate"]].max().max()) * 1.25)
    ax.set_title(f"Error rates by held-out regime\n{_model_and_threshold(preds)}")
    ax.legend(fontsize=8)
    plt.tight_layout()

    save_output(
        fig,
        analysis=ANALYSIS,
        plot="error_rates_by_regime",
        subdir=model_folder(preds),
        tables={"rates": table},
        save=save,
        to_paper=to_paper,
        close=close,
    )
    return fig, table


def plot_guessing_rate_balance(
    counts: pd.Series,
    *,
    regime: str = HEADLINE_REGIME,
    p_grid: Optional[Sequence[float]] = None,
    marks: Sequence[Tuple[str, float]] = tuple(GUESS_RATES),
    save: Optional[bool] = None,
    to_paper=None,
    close: Optional[bool] = None,
) -> Tuple[plt.Figure, pd.DataFrame]:
    """FN rate / FP rate against the guessing chance, one curve per placement rule.

    The rate version of `plot_guessing_balance`. In rates the two placement
    rules cross 1 at different places, so each gets its own point
    (`compute.rate_balance_point`). The grey dashed line is where the counts
    balance, for comparison. If the FN rate already starts at or below the FP
    rate, the panel says so and there is no point to mark.

    Returns the balance table (one row per rule, with the count balance point
    beside it) rather than the curve, which is saved but rarely worth reading.
    """
    curve = ratio_curve(counts, p_grid=p_grid)
    balance = rate_balance_point(counts).assign(p_star_counts=balance_point(counts)["p_star"])

    wide = curve.pivot(index="p", columns="mode", values="FN_rate/FP_rate")

    fig, ax = plt.subplots(figsize=(7.4, 4.6))
    for mode in wide.columns:
        ax.plot(wide.index, wide[mode], lw=1.8,
                color=MODE_COLORS.get(mode, "#888888"), label=MODE_LABELS.get(mode, mode))

    ax.axhline(1.0, ls=":", c="black", lw=1)
    ax.text(float(wide.index.max()), 1.0, "equal rates ", va="bottom", ha="right", fontsize=8)

    for _, row in balance.iterrows():
        p = row["p_star_rates"]
        if np.isfinite(p):
            color = MODE_COLORS.get(row["mode"], "#888888")
            ax.plot([p], [1.0], "o", color=color, ms=6, zorder=5)
            ax.annotate(f"p = {p:.3f}", xy=(p, 1.0), xytext=(p + 0.01, 1.12),
                        fontsize=9, color=color)
    if not balance["p_star_rates"].notna().any():
        ax.text(0.5, 0.92, "the FN rate is already at or below the FP rate:\n"
                "guessing cannot bring them together",
                transform=ax.transAxes, ha="center", va="top", fontsize=9, color="#C44E52")

    p_counts = float(balance["p_star_counts"].iloc[0])
    if np.isfinite(p_counts):
        ax.axvline(p_counts, ls="--", c="grey", lw=1.2,
                   label=f"counts balance at p = {p_counts:.3f}")

    y_top = max(1.3, float(np.nanmax(wide.to_numpy())) * 1.15)
    for name, p in marks:
        if wide.index.min() <= p <= wide.index.max():
            ax.plot([p, p], [0, y_top], c="grey", lw=0.8, alpha=0.5, zorder=0)
            ax.text(p, y_top * 0.985, f"p = {name}", ha="center", va="top",
                    fontsize=8, color="grey")

    # Past here the estimate wants to move more trials than there are false
    # negatives, so `excuse_false_negatives` runs out and its curve stops at 0.
    clamped = curve.loc[curve["clamped"], "p"]
    if len(clamped):
        ax.axvspan(float(clamped.min()), float(wide.index.max()), color="grey", alpha=0.10)

    ax.set_xlabel("assumed chance a non-knower guesses correctly (p)")
    ax.set_ylabel("FN rate / FP rate")
    ax.set_ylim(0, y_top)
    ax.set_title(f"Where the error rates balance\n{REGIME_TITLES.get(regime, regime)}")
    ax.legend(fontsize=8, loc="lower left")
    plt.tight_layout()

    save_output(
        fig,
        analysis=ANALYSIS,
        plot="guessing_rate_balance",
        subdir=model_folder(counts),
        tables={"curve": curve, "balance": balance},
        save=save,
        to_paper=to_paper,
        close=close,
        regime=regime,
    )
    return fig, balance


# ---------------------------------------------------------------------------
# Thresholds: comparing models whose 0.5 falls in different places
# ---------------------------------------------------------------------------

# One colour per model in the comparison figures, in the order the models are passed.
COMPARISON_COLORS = ["#4C72B0", "#DD8452", "#55A868", "#8172B3"]


def plot_error_rates_by_threshold(
    preds_by_model: Dict[str, pd.DataFrame],
    *,
    regime: str = HEADLINE_REGIME,
    save: Optional[bool] = None,
    to_paper=None,
    close: Optional[bool] = None,
) -> Tuple[plt.Figure, pd.DataFrame]:
    """FN rate and FP rate of several models as the threshold moves, and balanced accuracy.

    Left, the error rates against the threshold: each model's two rates cross at its own
    place, and the distance between that and 0.5 is how far off-centre 0.5 is for that
    model. Middle, the same against the share of trials called correct: models that rank
    the trials alike give the same curves here, and their 0.5 points (the circles) are just
    different places on them. Right, balanced accuracy against the threshold, with each
    model's best threshold marked; that one is found on the trials it is scored on.

    `preds_by_model` maps a label for each model to its held-out predictions. Returns the
    summary table (`compute.threshold_summary`); the full sweep is saved beside it.
    """
    sweep = pd.concat(
        [error_rates_by_threshold(p, regimes=[regime]).assign(model=label)
         for label, p in preds_by_model.items()],
        ignore_index=True,
    )
    summary = threshold_summary(preds_by_model, regimes=[regime])

    fig, axes = plt.subplots(1, 3, figsize=(18, 5.0))
    axes[1].sharey(axes[0])
    for (label, _), color in zip(preds_by_model.items(), COMPARISON_COLORS):
        s = sweep[sweep["model"] == label]
        row = summary[summary["model"] == label].iloc[0]
        half = s[np.isclose(s["threshold"], 0.5)].iloc[0]
        for ax, x in [(axes[0], "threshold"), (axes[1], "called_correct")]:
            ax.plot(s[x], s["FN_rate"], color=color, lw=1.8)
            ax.plot(s[x], s["FP_rate"], color=color, lw=1.8, ls="--")
            ax.plot([half[x]] * 2, [half["FN_rate"], half["FP_rate"]], "o", color=color, ms=6)
        eq = s[np.isclose(s["threshold"], row["equal_error_threshold"])]
        if len(eq):
            axes[0].plot(eq["threshold"], eq["FN_rate"], "D", color=color, ms=6, mfc="white")
        axes[2].plot(s["threshold"], s["balanced_accuracy"], color=color, lw=1.8)
        axes[2].plot(0.5, half["balanced_accuracy"], "o", color=color, ms=6)
        axes[2].plot(row["best_threshold"], row["best_balanced_accuracy"], "^", color=color,
                     ms=8, mfc="white")

    for ax in (axes[0], axes[2]):
        ax.axvline(0.5, c="grey", lw=0.8)
        ax.set_xlabel("threshold (a trial is called correct above it)")
    axes[1].set_xlabel("share of trials called correct")
    axes[0].set_ylabel("error rate")
    axes[2].set_ylabel("balanced accuracy")
    axes[2].set_ylim(0.6, 0.9)
    axes[0].set_title("Error rates against the threshold\n(diamond: where the two rates are equal)", fontsize=10)
    axes[1].set_title("Error rates against the share called correct", fontsize=10)
    axes[2].set_title("Balanced accuracy against the threshold\n(triangle: the best threshold on these trials)", fontsize=10)

    from matplotlib.lines import Line2D
    handles = [Line2D([], [], color=c, lw=2, label=l)
               for l, c in zip(preds_by_model, COMPARISON_COLORS)]
    handles += [Line2D([], [], color="black", lw=1.5, label="FN rate (correct answers called wrong)"),
                Line2D([], [], color="black", lw=1.5, ls="--", label="FP rate (wrong answers called correct)"),
                Line2D([], [], color="black", marker="o", ls="", label="the model's own threshold, 0.5")]
    axes[1].legend(handles=handles, fontsize=8, loc="upper center")
    fig.suptitle(f"Error rates as the threshold moves: {REGIME_TITLES.get(regime, regime)}", fontsize=12)
    plt.tight_layout()

    save_output(
        fig,
        analysis=ANALYSIS,
        plot="error_rates_by_threshold",
        subdir=model_folder(sweep),
        tables={"sweep": sweep, "summary": summary},
        save=save,
        to_paper=to_paper,
        close=close,
        regime=regime,
    )
    return fig, summary


def plot_reweighted_probability(
    class_ratio: float,
    *,
    save: Optional[bool] = None,
    to_paper=None,
    close: Optional[bool] = None,
) -> Tuple[plt.Figure, pd.DataFrame]:
    """What balanced class weights do to a probability, in the ideal case
    (`compute.reweighted_probability`).

    The x-axis is a trial's real chance of a correct answer, the y-axis what a model
    trained with balanced weights would output for it. The grey diagonal is no weighting.
    The weighted model's 0.5 (dotted) meets the curve at the share of correct answers in
    training: only trials more likely than that to be correct are called correct.
    """
    p = np.linspace(0.005, 0.995, 199)
    curve = pd.DataFrame({"p_real": p, "p_weighted": reweighted_probability(p, class_ratio),
                          "class_ratio": class_ratio})
    p_cut = class_ratio / (1 + class_ratio)

    fig, ax = plt.subplots(figsize=(6.2, 5.0))
    ax.plot(p, p, c="grey", lw=1, label="no class weights")
    ax.plot(curve["p_real"], curve["p_weighted"], c="#4C72B0", lw=2,
            label=f"balanced class weights (ratio {class_ratio:.2f})")
    ax.axhline(0.5, ls=":", c="black", lw=1)
    ax.axvline(p_cut, ls="--", c="#C44E52", lw=1)
    ax.text(p_cut - 0.01, 0.03, f"real chance {p_cut:.3f}", ha="right", fontsize=9, color="#C44E52")
    ax.set_xlabel("real chance that the answer is correct")
    ax.set_ylabel("probability the weighted model gives")
    ax.set_title("Balanced class weights move where 0.5 falls")
    ax.legend(fontsize=8, loc="upper left")
    plt.tight_layout()

    save_output(
        fig,
        analysis=ANALYSIS,
        plot="reweighted_probability",
        tables={"curve": curve},
        save=save,
        to_paper=to_paper,
        close=close,
    )
    return fig, curve


def plot_guessing_balance_by_threshold(
    preds_by_model: Dict[str, pd.DataFrame],
    *,
    regime: str = HEADLINE_REGIME,
    save: Optional[bool] = None,
    to_paper=None,
    close: Optional[bool] = None,
) -> Tuple[plt.Figure, pd.DataFrame]:
    """The guessing chance needed to balance the errors, against the threshold.

    One line style per question: balance the counts (solid), or balance the rates under
    each placement rule (dashed: the model spots every guesser; dotted: it cannot tell
    them apart). One colour per model. A line stops where the errors are already balanced
    without any guessing. Grey: one in four, the chance of guessing right among four
    answers. Data from `compute.guessing_balance_by_threshold`.
    """
    table = pd.concat(
        [guessing_balance_by_threshold(p, regime).assign(model=label)
         for label, p in preds_by_model.items()],
        ignore_index=True,
    )
    styles = [("p_star_counts", "-", "counts"),
              ("p_star_rates_excuse_false_negatives", "--", "rates, model spots guessers"),
              ("p_star_rates_proportional", ":", "rates, model can't tell")]

    fig, ax = plt.subplots(figsize=(8.5, 5.0))
    for (label, _), color in zip(preds_by_model.items(), COMPARISON_COLORS):
        s = table[table["model"] == label]
        for col, ls, _ in styles:
            ax.plot(s["threshold"], s[col], color=color, ls=ls, lw=1.8)
    ax.axvline(0.5, c="grey", lw=0.8)
    ax.axhline(0.25, c="grey", lw=0.8, ls="--")
    ax.set_xlabel("threshold (a trial is called correct above it)")
    ax.set_ylabel("guessing chance needed to balance the errors")
    ax.set_ylim(0, 1)

    from matplotlib.lines import Line2D
    handles = [Line2D([], [], color=c, lw=2, label=l)
               for l, c in zip(preds_by_model, COMPARISON_COLORS)]
    handles += [Line2D([], [], color="black", ls=ls, lw=1.5, label=name) for _, ls, name in styles]
    ax.legend(handles=handles, fontsize=8, loc="upper left")
    ax.set_title(f"Where guessing would balance the errors, by threshold\n"
                 f"{REGIME_TITLES.get(regime, regime)}", fontsize=11)
    plt.tight_layout()

    save_output(
        fig,
        analysis=ANALYSIS,
        plot="guessing_balance_by_threshold",
        subdir=model_folder(table),
        tables={"balance": table},
        save=save,
        to_paper=to_paper,
        close=close,
        regime=regime,
    )
    return fig, table


def run_threshold_comparison(
    preds_by_model: Dict[str, pd.DataFrame],
    class_ratio: float,
    *,
    regimes: Sequence[str] = tuple(VAL_REGIMES),
    save: Optional[bool] = None,
) -> pd.DataFrame:
    """The threshold figures: `plot_error_rates_by_threshold` and
    `plot_guessing_balance_by_threshold` for every regime, and `plot_reweighted_probability`
    for `class_ratio` (correct / wrong answers in the data the models were trained on).
    Returns the summary of all regimes."""
    for r in regimes:
        plot_error_rates_by_threshold(preds_by_model, regime=r, save=save)
        plot_guessing_balance_by_threshold(preds_by_model, regime=r, save=save)
    plot_reweighted_probability(class_ratio, save=save)
    return threshold_summary(preds_by_model, regimes=regimes)


# ---------------------------------------------------------------------------
# The runner
# ---------------------------------------------------------------------------


def run_error_analysis(
    preds: pd.DataFrame,
    *,
    regime: str = HEADLINE_REGIME,
    regimes: Sequence[str] = tuple(VAL_REGIMES),
    save: Optional[bool] = None,
    verbose: bool = True,
):
    """Every figure in this analysis, from one table of held-out predictions.

    `regime` is what the single-panel figures use; `regimes` are what the
    side-by-side ones compare. The matrix is drawn once per regime -- its cells
    carry both the count and the row share, so a second, normalized copy would
    only repeat the same table.
    """
    trials = build_trial_prediction_table(preds, regime)
    counts = confusion_counts(trials)

    if verbose:
        print(f"regime = {regime}")
        confusion_summary(trials, verbose=True)

    plot_confusion_quadrants(trials, regime=regime, save=save)
    plot_confusion_quadrants_by_regime(preds, regimes=regimes, save=save)

    for r in regimes:
        plot_confusion_matrix(build_trial_prediction_table(preds, r), regime=r, save=save)

    plot_guessing_scenarios(counts, regime=regime, save=save)
    plot_guessing_scenarios_by_regime(preds, regimes=regimes, save=save)

    for r in regimes:
        plot_guessing_balance(
            confusion_counts(build_trial_prediction_table(preds, r)), regime=r, save=save
        )

    plot_error_rates_by_regime(preds, regimes=regimes, save=save)
    for r in regimes:
        plot_guessing_rate_balance(
            confusion_counts(build_trial_prediction_table(preds, r)), regime=r, save=save
        )
