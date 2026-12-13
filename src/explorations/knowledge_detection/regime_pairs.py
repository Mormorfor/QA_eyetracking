"""Every pair of knowledge regimes: does the eye tracker tell them apart better than what
needs no eye tracker?

**Four models**, each trained to tell two groups of trials apart:

* full knowledge against none;
* partial knowledge against none;
* partial and full knowledge together, under one label, against none;
* full knowledge against partial.

Each is run on **every answer**, and again on **right answers only**, trained and scored on
them. Among right answers, a no-knowledge trial is a lucky guess.

**Two baselines that need no eye tracker:**

* `response_time` -- `run.RESPONSE_TIME_COLS`: the time to answer, the time per word, and
  the number of selection presses;
* `no_tracker` -- everything measured here without an eye tracker: those three, the time from
  the last selection press to the confirming press (`NO_TRACKER_COLS`, from the press log), and
  whether the answer was right. On right answers only, whether the answer was right is the
  same on every trial, so it is left out of every set.

**The eye tracker is added to each baseline in two ways:**

* `gaze_no_key` -- the eye tracker without the answer key (`answer_free.py`): each per-answer
  measure summarised over the four answers, the question area, and the measures of the whole
  trial;
* every gaze feature, with the answer key (`run.feature_sets`'s `all_features`). On every
  answer, part of what this set adds to response time is whether the answer was right; the
  `no_tracker` baseline already has that. On right answers only, the correct answer is the
  chosen one, so the key tells the model nothing more than which answer was chosen.

`select_to_confirm_ms` is not in Study 2's trial table, so it is joined from the answer-hidden
table (`features/answer_hidden.py`), which must cover every trial.

**Scoring** as in `run.py`: each of Study 2's participants is predicted by a model trained
on the others, and the score is each held-out person's own AUC, averaged over people. `PAIRS`
tests what each eye-tracker set adds to its baseline, on the same resampled participants
(`run.score_tables`). Every comparison and both versions use the same resamples.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import columns as Con
from src.config.datasets import KNOWQA
from src.features.answer_hidden import load_answer_hidden
from src.lib.plotting.output import save_output
from src.modeling.provenance import model_folder
from src.analyses.correctness_prediction.answer_hidden.tracker import NO_TRACKER_COLS
from src.explorations.knowledge_detection.answer_free import answer_free_sets
from src.explorations.knowledge_detection.run import (
    ANALYSIS,
    NO_KNOWLEDGE,
    REGIME_COL,
    RESPONSE_TIME_COLS,
    TARGET,
    load_trials,
    lopo_predictions,
    score_tables,
)

PLOT = "regime_pairs"
PARTIAL, FULL = "partial knowledge", "full knowledge"

# Each comparison: (regimes labelled 1, regimes labelled 0). An AUC above 0.5 means the
# model gives the first group's trials the higher probability.
COMPARISONS: Dict[str, Tuple[Tuple[str, ...], Tuple[str, ...]]] = {
    "full vs none": ((FULL,), (NO_KNOWLEDGE,)),
    "partial vs none": ((PARTIAL,), (NO_KNOWLEDGE,)),
    "partial+full vs none": ((PARTIAL, FULL), (NO_KNOWLEDGE,)),
    "full vs partial": ((FULL,), (PARTIAL,)),
}

# Which answers each version is trained and scored on.
ANSWERS = {"all": "every answer", "right": "right answers only"}

SET_LABELS = {
    "response_time": "response time alone",
    "gaze_no_key+time": "response time + eye tracker, no answer key",
    "all_features": "response time + eye tracker, with the answer key",
    "no_tracker": "all without an eye tracker (times, presses, correctness)",
    "gaze_no_key+no_tracker": "all without an eye tracker + eye tracker, no answer key",
    "all_features+no_tracker": "all without an eye tracker + eye tracker, with the answer key",
}

# The baselines, each with a column of gains in the figure.
BASELINES = {"response_time": "Gain over response time alone",
             "no_tracker": "Gain over all without an eye tracker"}

# The feature-set differences tested: (set, baseline it is compared with, what it asks).
PAIRS: List[Tuple[str, str, str]] = [
    ("gaze_no_key+time", "response_time", "what the eye tracker without the answer key adds to response time"),
    ("all_features", "response_time", "what the eye tracker with the answer key adds to response time"),
    ("gaze_no_key+no_tracker", "no_tracker",
     "what the eye tracker without the answer key adds to all that needs no eye tracker"),
    ("all_features+no_tracker", "no_tracker",
     "what the eye tracker with the answer key adds to all that needs no eye tracker"),
]

# Colour and marker say which eye-tracker features; hollow is the response-time baseline,
# filled the stronger one. The colours were checked for colour-blind separation and for
# contrast on white.
SET_STYLE = {
    "response_time": ("#555555", "o", False),
    "gaze_no_key+time": ("#6a4ce2", "s", False),
    "all_features": ("#00a07f", "D", False),
    "no_tracker": ("#555555", "o", True),
    "gaze_no_key+no_tracker": ("#6a4ce2", "s", True),
    "all_features+no_tracker": ("#00a07f", "D", True),
}


def regime_pair_sets(trials: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, List[str]], pd.DataFrame]:
    """`trials` (`run.load_trials`, every regime) with the answer-free columns and the
    no-tracker columns it lacks added, the feature sets of `SET_LABELS`, and
    `answer_free_sets`'s table of what became of each column."""
    frame, sets, fate = answer_free_sets(trials)
    keys = [Con.PARTICIPANT_ID, Con.TRIAL_ID]
    missing = [c for c in NO_TRACKER_COLS if c not in frame.columns]
    joined = frame.merge(load_answer_hidden(KNOWQA.key)[[*keys, *missing]], on=keys, how="left",
                         validate="one_to_one", indicator=True)
    assert (joined["_merge"] == "both").all(), (
        f"{int((joined['_merge'] != 'both').sum())} trials are not in the answer-hidden table"
    )
    assert joined[missing].notna().all().all(), f"missing values in {missing}"
    frame = joined.drop(columns="_merge")

    no_tracker = [*NO_TRACKER_COLS, Con.IS_CORRECT_COLUMN]
    gaze_with_key = [c for c in sets["all_features"] if c not in RESPONSE_TIME_COLS]
    out = {
        "response_time": sets["response_time"],
        "gaze_no_key+time": sets["gaze_no_key+time"],
        "all_features": sets["all_features"],
        "no_tracker": no_tracker,
        "gaze_no_key+no_tracker": [*sets["gaze_no_key"], *no_tracker],
        "all_features+no_tracker": [*gaze_with_key, *no_tracker],
    }
    for s, cols in out.items():
        assert len(set(cols)) == len(cols), f"{s}: a column appears twice"
    return frame, out, fate


def version_sets(sets: Dict[str, List[str]], answers: str) -> Dict[str, List[str]]:
    """The feature sets for one version. On right answers only, whether the answer was right
    is the same on every trial, so it is left out."""
    if answers == "all":
        return sets
    return {s: [c for c in cols if c != Con.IS_CORRECT_COLUMN] for s, cols in sets.items()}


def regime_pair_predictions(frame: pd.DataFrame, sets: Dict[str, List[str]]) -> pd.DataFrame:
    """Held-out predictions for every comparison of `COMPARISONS`, on every answer and on
    right answers only, from every feature set. `answers` and `comparison` say which model a
    row comes from; `y_true` is 1 for the comparison's first group."""
    parts = []
    for answers in ANSWERS:
        pool = frame if answers == "all" else frame[frame[Con.IS_CORRECT_COLUMN] == 1]
        for comp, (positive, negative) in COMPARISONS.items():
            trials = pool[pool[REGIME_COL].isin(positive + negative)].copy()
            trials[TARGET] = trials[REGIME_COL].isin(positive).astype(int)
            preds = lopo_predictions(trials, version_sets(sets, answers))
            parts.append(preds.assign(answers=answers, comparison=comp))
    return pd.concat(parts, ignore_index=True)


def score(preds: pd.DataFrame) -> Dict[str, pd.DataFrame]:
    """`run.score_tables` on each model, stacked: `scores`, one row per version, comparison
    and feature set; `pairs`, one row per version, comparison and pair of `PAIRS`."""
    parts = []
    for (answers, comp), sub in preds.groupby(["answers", "comparison"], sort=False):
        tables = score_tables(sub, pairs=PAIRS, comparisons={comp: COMPARISONS[comp]}, trained=comp)
        parts.append({k: t.assign(answers=answers) for k, t in tables.items()})
    out = {}
    for k in ("scores", "pairs"):
        t = pd.concat([p[k] for p in parts], ignore_index=True)
        out[k] = t[["answers", *[c for c in t.columns if c != "answers"]]]
    return out


def feature_set_table(sets: Dict[str, List[str]]) -> pd.DataFrame:
    """Every version's feature sets: one row per version and set, with the columns."""
    return pd.DataFrame([
        {"answers": a, "feature_set": s, "n_features": len(c), "features": ", ".join(c)}
        for a in ANSWERS for s, c in version_sets(sets, a).items()
    ])


def _p_text(p: float, n_boot: int) -> str:
    return f"p ≤ {1 / n_boot:.4f}" if p <= 1 / n_boot else f"p = {p:.3f}"


def _marker(colour: str, filled: bool) -> dict:
    return {"color": colour, "markerfacecolor": colour if filled else "white", "markeredgewidth": 1.6}


def plot_regime_pairs(
    scores: pd.DataFrame,
    pairs: pd.DataFrame,
    tables: Dict[str, pd.DataFrame],
    *,
    save: Optional[bool] = None,
    close: Optional[bool] = None,
):
    """A row per version (every answer, right answers only), a comparison per line. Left:
    each feature set's within-person AUC on held-out participants, with 95% intervals.
    Middle and right: what each eye-tracker set adds to its baseline -- response time alone,
    then all that needs no eye tracker -- with its interval and p. Saved with `tables`.
    Returns the figure."""
    comps = list(COMPARISONS)
    fig, axes = plt.subplots(len(ANSWERS), 1 + len(BASELINES), figsize=(17, 4.0 * len(ANSWERS) + 1.8),
                             sharex="col", layout="constrained", gridspec_kw={"width_ratios": [1.25, 1, 1]})
    set_offsets = dict(zip(SET_STYLE, np.linspace(-0.33, 0.33, len(SET_STYLE))))
    # Both gain columns on one scale, with room on the right for the text beside each interval.
    lo, hi = pairs["person_ci_low"].min(), pairs["person_ci_high"].max()
    gain_xlim = (min(lo, 0) - 0.1 * (hi - lo), hi + 0.6 * (hi - lo))
    n_boot = int(pairs["n_boot"].iloc[0])

    for row, answers in enumerate(ANSWERS):
        ax = axes[row, 0]
        sub = scores[scores["answers"] == answers]
        for s, (colour, marker, filled) in SET_STYLE.items():
            by_comp = sub[sub["feature_set"] == s].set_index("comparison")
            for i, comp in enumerate(comps):
                r = by_comp.loc[comp]
                ax.errorbar(r["person_auc"], i + set_offsets[s],
                            xerr=[[r["person_auc"] - r["person_ci_low"]], [r["person_ci_high"] - r["person_auc"]]],
                            fmt=marker, ms=6.5, elinewidth=1.3, capsize=0, **_marker(colour, filled))
        ax.axvline(0.5, color="#555555", lw=1, ls="--")
        ax.set_title(f"{ANSWERS[answers].capitalize()}: AUC of each set", fontsize=10, loc="left")
        counts = sub.drop_duplicates("comparison").set_index("comparison")
        ax.set_yticks(range(len(comps)))
        ax.set_yticklabels([f"{c}\n{counts.loc[c, 'n_positive']} vs {counts.loc[c, 'n_negative']} trials"
                            for c in comps], fontsize=9)

        sub = pairs[pairs["answers"] == answers]
        for col, (baseline, title) in enumerate(BASELINES.items(), start=1):
            ax = axes[row, col]
            gains = [a for a, b, _ in PAIRS if b == baseline]
            offsets = dict(zip(gains, np.linspace(-0.13, 0.13, len(gains))))
            for a in gains:
                colour, marker, filled = SET_STYLE[a]
                by_comp = sub[(sub["feature_set"] == a) & (sub["compared_with"] == baseline)].set_index("comparison")
                for i, comp in enumerate(comps):
                    r = by_comp.loc[comp]
                    d = r["person_auc_difference"]
                    ax.errorbar(d, i + offsets[a], xerr=[[d - r["person_ci_low"]], [r["person_ci_high"] - d]],
                                fmt=marker, ms=6.5, elinewidth=1.3, capsize=0, **_marker(colour, filled))
                    ax.annotate(f"{d:+.3f}, {_p_text(r['person_p'], n_boot)}", (r["person_ci_high"], i + offsets[a]),
                                xytext=(5, 0), textcoords="offset points", va="center", fontsize=8, color="#333333",
                                bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.5})
            ax.axvline(0, color="#555555", lw=1, ls="--")
            ax.set_xlim(gain_xlim)
            ax.set_yticks(range(len(comps)))
            ax.set_yticklabels([])
            ax.set_title(title, fontsize=10, loc="left")

        for ax in axes[row]:
            ax.set_ylim(len(comps) - 0.5, -0.5)
            ax.grid(axis="x", color="#E5E5E5", lw=0.8)
            ax.set_axisbelow(True)
            ax.spines[["top", "right"]].set_visible(False)

    axes[-1, 0].set_xlabel("AUC within each held-out participant, averaged (0.5 = chance)")
    for ax in axes[-1, 1:]:
        ax.set_xlabel("Difference in that AUC from the baseline (0 = no gain)")
    handles = {s: plt.Line2D([], [], marker=m, ls="", ms=7, label=SET_LABELS[s], **_marker(c, f))
               for s, (c, m, f) in SET_STYLE.items()}
    # The legend fills column by column: each column pairs a set on response time (top) with
    # the same set on all that needs no eye tracker (bottom).
    order = ["response_time", "no_tracker", "gaze_no_key+time", "gaze_no_key+no_tracker",
             "all_features", "all_features+no_tracker"]
    fig.legend(handles=[handles[s] for s in order], loc="outside lower center", ncol=3, frameon=False, fontsize=9)
    n_people = int(scores["n_people"].iloc[0])
    fig.suptitle(f"Study 2: telling the knowledge regimes apart, {n_people} held-out participants. "
                 "Does the eye tracker add to what needs no eye tracker?", fontsize=11)
    save_output(fig, analysis=ANALYSIS, plot=PLOT, tables=tables,
                save=save, close=close, subdir=model_folder(scores))
    return fig


def main(save: bool = True, verbose: bool = True) -> Dict[str, pd.DataFrame]:
    """Every model, scored and tested, saved as a figure with its tables. Returns the tables
    and the predictions."""
    frame, sets, fate = regime_pair_sets(load_trials(verbose=verbose))
    preds = regime_pair_predictions(frame, sets)
    out = score(preds)
    out["columns"] = fate
    out["feature_sets"] = feature_set_table(sets)
    plot_regime_pairs(out["scores"], out["pairs"], dict(out), save=save, close=True)
    if verbose:
        print(out["scores"][["answers", "comparison", "feature_set", "person_auc", "person_ci_low", "person_ci_high",
                             "pooled_auc", "balanced_accuracy", "n_positive", "n_negative"]].round(3).to_string(index=False))
        print(out["pairs"][["answers", "comparison", "feature_set", "compared_with", "person_auc_difference",
                            "person_ci_low", "person_ci_high", "person_p", "pooled_p"]].round(4).to_string(index=False))
    out["predictions"] = preds
    return out


if __name__ == "__main__":
    main()
