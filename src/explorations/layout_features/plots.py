"""The figures. Each takes the tables `run.compute` builds and saves itself, with the tables
behind it, through `save_output`. Outputs made from model predictions go in the model's folder
(`modeling/provenance.py`)."""

from __future__ import annotations

from typing import Dict, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.analyses.correctness_prediction.knowledge_regimes import descriptives as D
from src.explorations.layout_features.run import ALL, PAPER, feature_sets
from src.lib.plotting.output import save_output
from src.modeling.evaluate import AVERAGE_NOVELTY
from src.modeling.provenance import model_folder
import src.modeling.feature_sets as FS

ANALYSIS = "explorations/layout_features"

LABELS = {
    "paper": "paper's 12 features",
    "paper+guessing_signs": "+ guessing signs (chosen answer)",
    "paper+correct_top": "+ correct answer at top",
    "paper+correct_length": "+ correct answer's length",
    "paper+correct_first": "+ correct answer reached first",
    "paper+correct_top_length": "+ correct answer at top, and its length",
    "paper+all_positions": "+ every answer's position",
    "paper+all_lengths": "+ every answer's length",
    "paper+all_positions_lengths": "+ every answer's position and length",
    "guessing_signs_only": "guessing signs alone",
    "correct_top_length_only": "correct answer at top, and its length, alone",
    "all_positions_lengths_only": "every answer's position and length, alone",
    "hidden": "answer key hidden: answer_hidden's 12",
    "hidden+guessing_signs": "+ guessing signs",
    "hidden+all_positions_lengths": "+ where the chosen answer sat, every length",
}
BASES = ("paper", "hidden")
COLOURS = {"paper": "#4c72b0", "hidden": "#dd8452", None: "#8c8c8c"}
TEST_TITLES = {
    AVERAGE_NOVELTY: "Study 1\n(cross-validated)",
    ALL: "Study 2, all regimes",
    **{r: f"Study 2, {r}" for r in D.REGIME_ORDER},
}


def _family(name: str, sets: Dict[str, dict]) -> Optional[str]:
    """Which base a set belongs to (itself if it is one); None for a set on its own."""
    return name if name in BASES else sets[name]["base"]


def plot_scores(t: Dict[str, pd.DataFrame], *, save: Optional[bool] = None, close: Optional[bool] = None):
    """Balanced accuracy of every set: Study 1 by cross-validation, with its interval across
    folds; each Study 2 regime by the model fitted on all of Study 1. The vertical lines are the
    two base sets."""
    sets = feature_sets()
    names = list(sets)
    s = t["scores"]
    panels = [("l1", AVERAGE_NOVELTY), *(("knowqa", r) for r in D.REGIME_ORDER)]
    fig, axes = plt.subplots(1, len(panels), figsize=(4 * len(panels) + 3, 0.38 * len(names) + 1.6), sharey=True)
    y = np.arange(len(names))[::-1]
    for ax, (dataset, test) in zip(axes, panels):
        sub = s[(s["dataset"] == dataset) & (s["test"] == test)].set_index("model").reindex(names)
        for yi, name in zip(y, names):
            r = sub.loc[name]
            colour = COLOURS[_family(name, sets)]
            if dataset == "l1":
                ax.plot([r["ci_low"], r["ci_high"]], [yi, yi], color=colour, lw=1.5)
            ax.plot(r["balanced_accuracy"], yi, "o", color=colour, mfc="white" if sets[name]["base"] is None and name not in BASES else colour)
        for base in BASES:
            ax.axvline(sub.loc[base, "balanced_accuracy"], color=COLOURS[base], ls=":", lw=1)
        ax.axvline(0.5, color="#bbbbbb", lw=0.8)
        ax.set_title(TEST_TITLES[test], fontsize=10)
        ax.set_xlabel("balanced accuracy")
    axes[0].set_yticks(y)
    axes[0].set_yticklabels([LABELS[n] for n in names], fontsize=9)
    fig.suptitle("Does telling the model where the answers sat, and how long they are, help?", fontsize=11)
    fig.tight_layout()
    tables = {k: t[k] for k in ("scores", "fold_differences", "study2_auc")}
    save_output(fig, analysis=ANALYSIS, plot="scores", tables=tables, save=save, close=close,
                subdir=model_folder(t["scores"]))
    return fig


def plot_within_study2(t: Dict[str, pd.DataFrame], *, save: Optional[bool] = None, close: Optional[bool] = None):
    """Within Study 2, each participant predicted by a model trained on the others: the change in
    AUC when the features are added to the base set, with a 95% interval from resampling
    participants."""
    sets = feature_sets()
    d = t["within_study2_differences"]
    names = [n for n in sets if sets[n]["base"] is not None]
    tests = [ALL, *D.REGIME_ORDER]
    fig, axes = plt.subplots(1, len(tests), figsize=(3.4 * len(tests) + 3, 0.42 * len(names) + 1.6), sharey=True)
    y = np.arange(len(names))[::-1]
    for ax, test in zip(axes, tests):
        sub = d[d["test"] == test].set_index("model").reindex(names)
        for yi, name in zip(y, names):
            r = sub.loc[name]
            colour = COLOURS[sets[name]["base"]]
            ax.plot([r["ci_low"], r["ci_high"]], [yi, yi], color=colour, lw=1.5)
            ax.plot(r["auc_difference"], yi, "o", color=colour)
        ax.axvline(0, color="#555555", lw=0.8)
        ax.set_title(TEST_TITLES[test], fontsize=10)
        ax.set_xlabel("change in AUC")
    axes[0].set_yticks(y)
    axes[0].set_yticklabels([LABELS[n] for n in names], fontsize=9)
    fig.suptitle("Trained and tested within Study 2, where the guessing biases exist", fontsize=11)
    fig.tight_layout()
    tables = {k: t[k] for k in ("within_study2", "within_study2_differences")}
    save_output(fig, analysis=ANALYSIS, plot="within_study2", tables=tables, save=save, close=close,
                subdir=model_folder(d))
    return fig


def plot_gaze_by_layout(t: Dict[str, pd.DataFrame], *, save: Optional[bool] = None, close: Optional[bool] = None):
    """How the paper's twelve features change with where the correct answer sat and how long it
    is, with the outcome held fixed: (left) the difference when it sits at the top, in standard
    deviations; (right) the rank correlation with its relative length."""
    g = t["gaze_by_layout"]
    features = list(FS.load_feature_sets()[PAPER])
    studies = list(dict.fromkeys(g["study"]))
    fig, axes = plt.subplots(len(studies), 2, figsize=(11, 0.32 * len(features) * len(studies) + 2), sharey=True)
    y = np.arange(len(features))[::-1]
    for row, study in enumerate(studies):
        for col, (value, xlabel) in enumerate([
            ("top_effect_sd", "correct answer at the top: difference in SD"),
            ("length_rho", "rank correlation with the correct answer's relative length"),
        ]):
            ax = axes[row, col]
            for outcome, colour, dy in (("wrong", "#c44e52", 0.12), ("right", "#4c72b0", -0.12)):
                sub = g[(g["study"] == study) & (g["outcome"] == outcome)].set_index("feature").reindex(features)
                ax.plot(sub[value], y + dy, "o", color=colour, label=f"{outcome} answers", ms=5)
            ax.axvline(0, color="#555555", lw=0.8)
            ax.set_title(study, fontsize=10)
            ax.set_xlabel(xlabel, fontsize=9)
        axes[row, 0].set_yticks(y)
        axes[row, 0].set_yticklabels(features, fontsize=8)
    axes[0, 1].legend(fontsize=8, loc="lower right")
    fig.suptitle("The paper's features move with the layout, whatever was chosen", fontsize=11)
    fig.tight_layout()
    save_output(fig, analysis=ANALYSIS, plot="gaze_by_layout", tables={"gaze_by_layout": g}, save=save, close=close)
    return fig


def save_tables_only(t: Dict[str, pd.DataFrame], *, save: Optional[bool] = None) -> None:
    """The tables no figure shows: accuracy by each feature, and the Study 1 model's
    coefficients for every set with the sets themselves."""
    save_output(None, analysis=ANALYSIS, plot="accuracy_by_feature",
                tables={"accuracy_by_feature": t["accuracy_by_feature"]}, save=save)
    save_output(None, analysis=ANALYSIS, plot="coefficients",
                tables={"coefficients": t["coefficients"], "feature_sets": t["feature_sets"]}, save=save,
                subdir=model_folder(t["coefficients"]))
