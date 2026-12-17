"""Which errors the correctness model makes, and whether guessing explains them.

The model predicts whether a participant picked the correct answer. It gets two
kinds of thing wrong, in very unequal numbers: false negatives (the person was
right, the model said wrong) outnumber false positives by seven to eight to one.
Most of that is how many of each kind of answer there are. Correct answers
outnumber wrong ones about five to one, so a model that missed both kinds
equally often would still make about five false negatives per false positive.
Per answer, the model misses a correct one only somewhat more often than a wrong
one (`error_rates`).

One explanation is that the label is wrong. If what the model reads is how sure
someone was rather than whether they were right, then a person who did not know
the answer but picked it anyway is still scored "correct", and a model that
called them wrong is counted as making an error when it arguably read them
right. Some share of the false negatives are lucky guesses the model saw through.

Estimate how lucky guessing could affect the FN/FP imbalance.

Assume all human-incorrect responses (TN + FP) come from non-knowers.
Given a probability p of guessing correctly, estimate the number of
lucky guesses among human-correct responses as:

    n_lucky = (TN + FP) * p / (1 - p)

These lucky guesses are currently classified as TP or FN, but would
be considered non-knowers if evaluating underlying knowledge rather
than observed answer correctness. Reclassification therefore moves
TP -> FP and FN -> TN.

Since the actual distribution of lucky guesses is unknown, consider
two scenarios:

- proportional: Lucky guesses are distributed proportionally across
  TP and FN, assuming no association between guessing and the model's
  predictions. The fraction moved from FN is FN / (TP + FN).

- excuse_false_negatives: All lucky guesses are assumed to come from
  FN (up to the available FN count), representing perfect identification
  of lucky guessers by the model. No additional FP are created.

The adjusted FN/FP ratio depends on both p and the assumed distribution.
The second scenario always minimizes total reclassified errors, but
does not necessarily minimize the FN/FP ratio.

"Balanced" can mean two things, and the module reports both:

- in counts, FN = FP (`balance_point`). The counts carry the class sizes,
  so this asks guessing to explain the five-to-one as well;
- in rates, the model misses correct and wrong answers equally often
  (`rate_balance_point`). The class sizes are left out.

Which one the question needs is a choice the code does not make.

These are hypothetical sensitivity analyses, not observed corrections.
They assume a binary knowledge state and that all incorrect answers
reflect lack of knowledge. The scenarios bound the ratio only if lucky
guessers are at least as likely to be predicted incorrect as other
human-correct responses.

Everything above uses the model's own threshold of 0.5. The last section cuts
the same predictions at other thresholds (`error_rates_by_threshold`,
`threshold_summary`, `matched_thresholds`), to compare models whose 0.5 falls
in different places, and explains why it does for the mixed model
(`random_intercept_shift`) and for class weights (`reweighted_probability`).
"""



from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from src.modeling.confusion import (
    QUAD_LABELS,
    QUAD_ORDER,
    confusion_counts,
    counts_to_frame,
    label_quadrants,
)
from src.modeling.provenance import MODEL_FAMILY_COL, model_folder

# The three kinds of held-out trial, in the validation half: the test half is scored
# only when asked for (`docs/conventions.md`). `train_train` is the training set and
# does not belong.
VAL_REGIMES: List[str] = [
    "val_seen_subject_unseen_item",
    "val_unseen_subject_seen_item",
    "val_unseen_subject_unseen_item",
]

REGIME_TITLES: Dict[str, str] = {
    "val_seen_subject_unseen_item": "Seen subject, new item",
    "val_unseen_subject_seen_item": "New subject, seen item",
    "val_unseen_subject_unseen_item": 'New subject, new item ("both")',
}

# The guessing chances to try, and how to write each one.
GUESS_RATES: List[Tuple[str, float]] = [("1/2", 0.5), ("1/3", 1 / 3), ("1/4", 0.25)]

GUESS_MODES: List[str] = ["excuse_false_negatives", "proportional"]

MODE_LABELS: Dict[str, str] = {
    "excuse_false_negatives": "model spots guessers  (FN->TN)",
    "proportional": "model can't tell  (FN->TN, TP->FP)",
}


# The ten attention features of the headline model plus the two last-fixation
# ones: the same twelve the per-person models use, so the two sets of mistakes
# can be read against each other.
DEFAULT_MODEL_NAME = "select_1_plus_last_confirm"


def default_feature_cols() -> List[str]:
    """The twelve feature columns, looked up when called rather than at import."""
    import src.modeling.feature_sets as FG

    return list(FG.SELECT_1_COLS) + list(FG.LAST_CONFIRM_COMPACT)


def run_crossval_predictions(
    all_participants: pd.DataFrame,
    *,
    trial_df: Optional[pd.DataFrame] = None,
    feature_cols: Optional[Sequence[str]] = None,
    model_name: str = DEFAULT_MODEL_NAME,
    n_folds: int = 10,
    model_builder: Optional[Callable[[], Any]] = None,
    verbose: bool = True,
) -> pd.DataFrame:
    """Cross-validate the general model and return its held-out predictions.

    One logistic regression trained across everyone, on the pooled hunters and
    gatherers folds. Same folds and same features as the headline model, so these
    are the headline model's mistakes.

    Gives one row per held-out trial, fold and regime, with `y_true`, `y_pred`
    and `y_prob`.

    `model_builder` makes the unfitted model; `None` is the logistic regression. Pass
    the mixed model's (`modeling/models/glmm_model.py`) to see its mistakes instead.

    `trial_df` is the ready-made trial table, loaded if not given. Passing it is
    the quick path, and fine here: all twelve features are measured per trial,
    none of them summarise a person across trials, so there is nothing for the
    per-regime rebuild to guard against (`pitfalls.md` §3).
    """
    from src.config.datasets import GATHERERS_REFOLDED_DIR, HUNTERS_REFOLDED_DIR
    from src.config import columns as Con
    from src.features.build import load_model_ready
    from src.modeling.crossval import (
        crossval_predictions_to_df,
        run_cross_validation_on_combined_folds,
    )
    from src.modeling.models.logreg_model import TrialLevelLogRegModel

    cols = list(feature_cols) if feature_cols is not None else default_feature_cols()
    if model_builder is None:
        model_builder = TrialLevelLogRegModel
    if trial_df is None:
        trial_df = load_model_ready()

    if verbose:
        print(f"cross-validating {model_name} on {len(cols)} features, {n_folds} folds")

    cv_out = run_cross_validation_on_combined_folds(
        df=all_participants,
        fold_dirs=[HUNTERS_REFOLDED_DIR, GATHERERS_REFOLDED_DIR],
        model_builders={model_name: model_builder},
        target_col=Con.IS_CORRECT_COLUMN,
        n_folds=n_folds,
        df_participant_col=Con.PARTICIPANT_ID,
        df_text_col=Con.TEXT_ID_COLUMN,
        # The validation half only (`VAL_REGIMES`).
        eval_split="val",
        feature_cols_by_model={model_name: cols},
        trial_df=trial_df,
        keep_cols=None,
    )
    preds = crossval_predictions_to_df(cv_out, model_name=model_name)
    if verbose:
        print(f"{len(preds)} held-out predictions across "
              f"{preds['regime'].nunique()} regimes")
    return preds


def build_trial_prediction_table(preds: pd.DataFrame, regime: str) -> pd.DataFrame:
    """One regime's held-out trials, each labelled with its quadrant.

    `preds` comes from `run_crossval_predictions`. Trials from different folds
    are pooled, which is safe: each trial is held out in exactly one fold.

    An unknown regime stops the run. Returning nothing instead would make every
    count below zero, which reads as an answer rather than a mistake.
    """
    available = sorted(preds["regime"].unique())
    if regime not in available:
        raise ValueError(
            f"No held-out predictions for regime {regime!r}. Available: {available}"
        )
    trials = preds[preds["regime"] == regime].reset_index(drop=True)
    return label_quadrants(trials)


def confusion_summary(
    trials: pd.DataFrame,
    *,
    verbose: bool = True,
) -> pd.Series:
    """Count the pooled trials in each quadrant, printing the shares if asked.

    The printed line splitting the errors into false positives and false
    negatives is the thing this whole analysis is about.
    """
    counts = confusion_counts(trials)
    if verbose:
        n = len(trials)
        print(f"{n} pooled held-out trials")
        for q in QUAD_ORDER:
            print(f"  {QUAD_LABELS[q]:22s} {counts[q]:6d}  ({counts[q] / n:6.1%})")
        n_err = int(counts["FP"] + counts["FN"])
        if n_err:
            print(
                f"  Errors: {n_err} total  |  FP {counts['FP'] / n_err:.1%}"
                f"  |  FN {counts['FN'] / n_err:.1%}"
            )
        else:
            print("  Errors: none -- the model got every pooled trial right.")
    return counts


def fn_fp_ratio(fp: float, fn: float) -> float:
    """False negatives per false positive, or `inf` if there are no false positives.

    `inf` is the right answer there -- the imbalance is total, not undefined --
    but it cannot be plotted or averaged, so callers check for it.
    """
    return float("inf") if fp == 0 else fn / fp


def error_rates(counts: pd.Series) -> Dict[str, float]:
    """The two error rates, and how they and the class sizes make up FN / FP.

    The FN rate is the share of correct answers the model called wrong. The FP
    rate is the share of wrong answers it called correct. They are the two
    off-diagonal cells of the confusion matrix read as row shares. The count
    ratio is their ratio times the class sizes:

        FN / FP = (FN rate / FP rate) x (correct answers / wrong answers)

    The first factor is how much more often the model misses a correct answer
    than a wrong one. The second is only how many of each there are.
    """
    TP, TN, FP, FN = (int(counts[q]) for q in QUAD_ORDER)
    n_correct, n_wrong = TP + FN, TN + FP
    fn_rate, fp_rate = FN / n_correct, FP / n_wrong
    return {
        "n_correct": float(n_correct),
        "n_wrong": float(n_wrong),
        "FN_rate": fn_rate,
        "FP_rate": fp_rate,
        "FN_rate/FP_rate": fn_fp_ratio(fp_rate, fn_rate),
        "class_ratio": n_correct / n_wrong,
        "FN/FP": fn_fp_ratio(float(FP), float(FN)),
    }


def guess_adjust(
    counts: pd.Series,
    p: float,
    mode: str = "proportional",
) -> Dict[str, float]:
    """Recount FP and FN assuming some correct answers were lucky guesses.

    `p` is the chance a non-knower guesses correctly. The module docstring has
    the assumptions behind it and what the two modes do. Gives back the new `FP`
    and `FN`, the same as rates (`FN_rate`, `FP_rate`, see `error_rates`), the
    estimated lucky guesses `n_lucky`, how many of them there was
    room to move (`n_lucky_applied`), and whether it ran out (`clamped`).

    Careful with `clamped`. `excuse_false_negatives` moves lucky guesses out of
    `FN` only, so it cannot move more than there are; `proportional` cannot move
    more than there are correct answers. Anything left over has nowhere to go, so
    it is reported rather than quietly dropped -- running out means that at this
    `p` the guessing story needs more lucky guesses than the data holds, which
    says `p` is too high.
    """
    if not 0 < p < 1:
        raise ValueError(f"p must be a probability strictly between 0 and 1; got {p}")
    if mode not in GUESS_MODES:
        raise ValueError(f"mode must be one of {GUESS_MODES}; got {mode!r}")

    TP, TN, FP, FN = (int(counts[q]) for q in QUAD_ORDER)

    # Non-knowers who guessed right, hidden among the human-correct trials.
    n_lucky = (TN + FP) * p / (1 - p)

    if mode == "excuse_false_negatives":
        # Every lucky guess was one the model called "wrong": FN -> TN.
        applied = min(n_lucky, FN)
        out = {"FP": float(FP), "FN": float(FN - applied)}
    else:
        # The model cannot tell, so the lucky guesses split TP:FN by size.
        human_correct = TP + FN
        applied = min(n_lucky, human_correct)
        if human_correct == 0:
            out = {"FP": float(FP), "FN": float(FN)}
        else:
            out = {
                "FP": FP + applied * TP / human_correct,
                "FN": FN - applied * FN / human_correct,
            }

    # The same errors as rates. Each lucky guess moved leaves the correct answers
    # and joins the wrong ones, so both totals change with it. When `proportional`
    # moves every correct answer there are none left, and the FN rate is undefined
    # (NaN); `clamped` is then True.
    n_correct_left = TP + FN - applied
    out["FN_rate"] = out["FN"] / n_correct_left if n_correct_left > 0 else np.nan
    out["FP_rate"] = out["FP"] / (TN + FP + applied)

    out["n_lucky"] = n_lucky
    out["n_lucky_applied"] = float(applied)
    out["clamped"] = bool(n_lucky > applied + 1e-9)
    return out


def guessing_scenarios(
    counts: pd.Series,
    *,
    rates: Sequence[Tuple[str, float]] = tuple(GUESS_RATES),
    modes: Sequence[str] = tuple(GUESS_MODES),
    regime: Optional[str] = None,
) -> pd.DataFrame:
    """One row per guess rate and mode, plus a `raw` row, each with its FN/FP ratio.

    The `raw` row holds the counts as observed, so the table can be read on its
    own -- the adjusted ratios only mean something next to it. Every row also
    has the two error rates and their ratio (`error_rates`).
    """
    raw = error_rates(counts)
    rows = [
        {
            "scenario": "raw",
            "mode": "-",
            "p": np.nan,
            "FP": float(counts["FP"]),
            "FN": float(counts["FN"]),
            "FN/FP": raw["FN/FP"],
            "FN_rate": raw["FN_rate"],
            "FP_rate": raw["FP_rate"],
            "FN_rate/FP_rate": raw["FN_rate/FP_rate"],
            "n_lucky": 0.0,
            "n_lucky_applied": 0.0,
            "clamped": False,
        }
    ]
    for name, p in rates:
        for mode in modes:
            a = guess_adjust(counts, p, mode)
            rows.append(
                {
                    "scenario": f"guess {name}",
                    "mode": mode,
                    "p": p,
                    "FP": a["FP"],
                    "FN": a["FN"],
                    "FN/FP": fn_fp_ratio(a["FP"], a["FN"]),
                    "FN_rate": a["FN_rate"],
                    "FP_rate": a["FP_rate"],
                    "FN_rate/FP_rate": fn_fp_ratio(a["FP_rate"], a["FN_rate"]),
                    "n_lucky": a["n_lucky"],
                    "n_lucky_applied": a["n_lucky_applied"],
                    "clamped": a["clamped"],
                }
            )
    out = pd.DataFrame(rows)
    # The trial count the scenario was built from. Rides along because the
    # regimes differ several-fold in size and a ratio alone does not say so.
    out["n_trials"] = int(counts.sum())
    if regime is not None:
        out.insert(0, "regime", regime)
    return out


def quadrants_by_regime(
    preds: pd.DataFrame,
    *,
    regimes: Sequence[str] = tuple(VAL_REGIMES),
) -> pd.DataFrame:
    """Quadrant counts and shares for every regime, in one table.

    One table rather than one per regime, so comparing them is a groupby instead
    of a glob (`conventions.md`, "a sweep writes one table").
    """
    frames = []
    for regime in regimes:
        trials = build_trial_prediction_table(preds, regime)
        frame = counts_to_frame(confusion_counts(trials))
        frame.insert(0, "regime", regime)
        frame.insert(1, "regime_title", REGIME_TITLES.get(regime, regime))
        frame["n_regime_trials"] = len(trials)
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def guessing_scenarios_by_regime(
    preds: pd.DataFrame,
    *,
    regimes: Sequence[str] = tuple(VAL_REGIMES),
    rates: Sequence[Tuple[str, float]] = tuple(GUESS_RATES),
    modes: Sequence[str] = tuple(GUESS_MODES),
) -> pd.DataFrame:
    """`guessing_scenarios` for every regime, stacked into one table."""
    frames = []
    for regime in regimes:
        counts = confusion_counts(build_trial_prediction_table(preds, regime))
        frames.append(
            guessing_scenarios(counts, rates=rates, modes=modes, regime=regime)
        )
    return pd.concat(frames, ignore_index=True)


def balance_point(counts: pd.Series) -> Dict[str, float]:
    """The guessing chance at which false negatives and false positives come out equal.

    Every lucky guess moves one trial out of the human-correct row. If the model
    had called it wrong it goes FN -> TN, so FN drops by one; if the model had
    called it right it goes TP -> FP, so FP rises by one. Either way the gap
    `FN - FP` shrinks by exactly one, so

        FN' - FP' = (FN - FP) - n_lucky

    and how the guesses were split does not come into it. The errors balance when
    `n_lucky` reaches the gap, which happens at

        p* = gap / (gap + n_wrong)

    That matters more than it looks: the split is the part we cannot observe, and
    it has no bearing on where the ratio crosses 1. It only changes how far the
    ratio moves.

    `p_star` is NaN when the gap is zero or negative -- there are already at
    least as many false positives as false negatives, so no amount of guessing
    brings them together.
    """
    TP, TN, FP, FN = (int(counts[q]) for q in QUAD_ORDER)
    gap = FN - FP
    n_wrong = TN + FP
    p_star = gap / (gap + n_wrong) if gap > 0 and (gap + n_wrong) > 0 else np.nan
    return {
        "gap_fn_minus_fp": float(gap),
        "n_wrong": float(n_wrong),
        "n_lucky_needed": float(gap),
        "p_star": float(p_star),
    }


def ratio_curve(
    counts: pd.Series,
    *,
    p_grid: Optional[Sequence[float]] = None,
    modes: Sequence[str] = tuple(GUESS_MODES),
) -> pd.DataFrame:
    """FN, FP and their ratio across a range of guessing chances, for each mode.

    One row per `p` and mode. Built on `guess_adjust`, so it agrees with the
    scenario tables rather than recomputing the arithmetic a second way.

    The default grid stops short of 1: as `p` approaches it the estimated lucky
    guesses run away to infinity, and well before that there are more of them
    than there are trials to move.
    """
    if p_grid is None:
        p_grid = np.linspace(0.01, 0.60, 119)
    rows = []
    for p in p_grid:
        for mode in modes:
            a = guess_adjust(counts, float(p), mode)
            rows.append(
                {
                    "p": float(p),
                    "mode": mode,
                    "FP": a["FP"],
                    "FN": a["FN"],
                    "FN/FP": fn_fp_ratio(a["FP"], a["FN"]),
                    "FN_rate": a["FN_rate"],
                    "FP_rate": a["FP_rate"],
                    "FN_rate/FP_rate": fn_fp_ratio(a["FP_rate"], a["FN_rate"]),
                    "clamped": a["clamped"],
                }
            )
    return pd.DataFrame(rows)


def error_rates_by_regime(
    preds: pd.DataFrame,
    *,
    regimes: Sequence[str] = tuple(VAL_REGIMES),
) -> pd.DataFrame:
    """`error_rates` for every regime, one row each."""
    rows = []
    for regime in regimes:
        counts = confusion_counts(build_trial_prediction_table(preds, regime))
        rows.append({
            "regime": regime,
            "regime_title": REGIME_TITLES.get(regime, regime),
            **error_rates(counts),
            "n_trials": int(counts.sum()),
        })
    return pd.DataFrame(rows)


def rate_balance_point(counts: pd.Series) -> pd.DataFrame:
    """The guessing chance at which the two error rates come out equal, per placement rule.

    `balance_point` asks when the counts FN and FP become equal. This asks when
    the model misses correct and wrong answers equally often. Unlike the counts,
    the answer depends on where the lucky guesses sit, so there is one per rule.
    With `L` lucky guesses moved:

    * `proportional`: the guesses leave TP and FN in proportion, so the FN rate
      does not move. The FP rate rises as TP turns into FP. They meet at

          L = n_wrong * (FN_rate - FP_rate) / (1 - 2 * FN_rate)

    * `excuse_false_negatives`: FN falls by one per guess and FP stays, so they
      meet where (FN - L) / (n_correct - L) = FP / (n_wrong + L). That is

          L^2 + (n_wrong - FN - FP) L - (FN * n_wrong - FP * n_correct) = 0

      which has one positive root, always within the FN available.

    Then `p = L / (L + n_wrong)`, from `n_lucky = n_wrong * p / (1 - p)`.

    `p_star_rates` is NaN when the FN rate is already at or below the FP rate:
    the model already misses wrong answers at least as often as correct ones,
    and lucky guesses only widen that. In `proportional` it is also NaN when the
    FN rate is 0.5 or more, since the FP rate then never catches up, and when
    meeting would need more lucky guesses than there are correct answers.
    """
    TP, TN, FP, FN = (int(counts[q]) for q in QUAD_ORDER)
    n_correct, n_wrong = TP + FN, TN + FP
    fn_rate, fp_rate = FN / n_correct, FP / n_wrong

    rows = []
    for mode in GUESS_MODES:
        L = np.nan
        if fn_rate > fp_rate:
            if mode == "proportional":
                if fn_rate < 0.5:
                    L = n_wrong * (fn_rate - fp_rate) / (1 - 2 * fn_rate)
                if L > n_correct:
                    L = np.nan   # needs more lucky guesses than there are correct answers
            else:
                b = n_wrong - FN - FP
                c = FN * n_wrong - FP * n_correct
                L = (-b + np.sqrt(b * b + 4 * c)) / 2
        rows.append({
            "mode": mode,
            "FN_rate": fn_rate,
            "FP_rate": fp_rate,
            "n_lucky_needed": float(L),
            "p_star_rates": float(L / (L + n_wrong)),
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Thresholds: the same predictions cut at other places
# ---------------------------------------------------------------------------

# The thresholds tried, in steps of 0.005. Thresholds found on this grid (the equal-error
# and best ones below) are therefore exact to 0.005 only.
THRESHOLD_GRID = np.round(np.arange(0.05, 0.9501, 0.005), 3)


def _rates_at(y_true: np.ndarray, y_prob: np.ndarray, threshold: float) -> Dict[str, float]:
    """The errors when a trial is called correct if its probability is above `threshold`.

    "Above", not "at or above", because that is the models' own rule at 0.5
    (`predict` is `predict_proba > 0.5`), so at 0.5 these match the saved labels.
    """
    called = y_prob > threshold
    pos, neg = y_true == 1, y_true == 0
    fn, fp = int((pos & ~called).sum()), int((neg & called).sum())
    fn_rate, fp_rate = fn / pos.sum(), fp / neg.sum()
    return {
        "threshold": float(threshold),
        "called_correct": float(called.mean()),
        "FN": fn,
        "FP": fp,
        "FN_rate": fn_rate,
        "FP_rate": fp_rate,
        "balanced_accuracy": 1 - (fn_rate + fp_rate) / 2,
    }


def error_rates_by_threshold(
    preds: pd.DataFrame,
    *,
    regimes: Sequence[str] = tuple(VAL_REGIMES),
    thresholds: Sequence[float] = tuple(THRESHOLD_GRID),
) -> pd.DataFrame:
    """For each regime and threshold: the share of trials called correct, FN and FP, the
    two error rates and balanced accuracy.

    Built from the predicted probabilities (`y_prob`), so the model's own labels at 0.5
    are not used; the 0.5 row reproduces them.
    """
    rows = []
    for regime in regimes:
        t = build_trial_prediction_table(preds, regime)
        y, p = t["y_true"].to_numpy(), t["y_prob"].to_numpy()
        for thr in thresholds:
            rows.append({"regime": regime, **_rates_at(y, p, thr)})
    out = pd.DataFrame(rows)
    out[MODEL_FAMILY_COL] = model_folder(preds)
    return out


def threshold_summary(
    preds_by_model: Dict[str, pd.DataFrame],
    *,
    regimes: Sequence[str] = tuple(VAL_REGIMES),
    thresholds: Sequence[float] = tuple(THRESHOLD_GRID),
) -> pd.DataFrame:
    """One row per model and regime: how well the model ranks the trials, its errors at
    0.5, and two other thresholds.

    * `auc`: the chance that a correct trial gets a higher probability than a wrong one.
      It does not depend on any threshold.
    * `equal_error_threshold`: the lowest threshold on the grid at which the FN rate has
      caught up with the FP rate. The FN rate rises with the threshold and the FP rate
      falls, so they cross once.
    * `best_threshold`, `best_balanced_accuracy`: the threshold with the highest balanced
      accuracy on the grid. **Found on the same trials it is scored on**, so the score is
      a little better than it would be on new trials. It says where the model's threshold
      would sit, not how well a tuned model would do.

    `preds_by_model` maps a label for each model to its held-out predictions
    (`run_crossval_predictions`).
    """
    from sklearn.metrics import roc_auc_score

    rows = []
    for label, preds in preds_by_model.items():
        sweep = error_rates_by_threshold(preds, regimes=regimes, thresholds=thresholds)
        for regime in regimes:
            t = build_trial_prediction_table(preds, regime)
            y, p = t["y_true"].to_numpy(), t["y_prob"].to_numpy()
            at_half = _rates_at(y, p, 0.5)
            s = sweep[sweep["regime"] == regime]
            crossed = s[s["FN_rate"] >= s["FP_rate"]]
            best = s.loc[s["balanced_accuracy"].idxmax()]
            rows.append({
                "model": label,
                "regime": regime,
                "n_trials": len(t),
                "auc": roc_auc_score(y, p),
                "called_correct_at_0.5": at_half["called_correct"],
                "FN_rate_at_0.5": at_half["FN_rate"],
                "FP_rate_at_0.5": at_half["FP_rate"],
                "balanced_accuracy_at_0.5": at_half["balanced_accuracy"],
                "equal_error_threshold": float(crossed["threshold"].min()) if len(crossed) else np.nan,
                "best_threshold": float(best["threshold"]),
                "best_balanced_accuracy": float(best["balanced_accuracy"]),
                MODEL_FAMILY_COL: model_folder(preds),
            })
    return pd.DataFrame(rows)


def matched_thresholds(
    preds_ref: pd.DataFrame,
    preds_other: pd.DataFrame,
    *,
    regimes: Sequence[str] = tuple(VAL_REGIMES),
) -> pd.DataFrame:
    """For each regime: the threshold at which `preds_other` calls as many trials correct as
    `preds_ref` does at 0.5, and both models' error rates there.

    If the two models rank the trials alike, matching how many trials they call correct
    should also match their error rates, whatever the two thresholds are.
    """
    rows = []
    for regime in regimes:
        ref = build_trial_prediction_table(preds_ref, regime)
        oth = build_trial_prediction_table(preds_other, regime)
        r = _rates_at(ref["y_true"].to_numpy(), ref["y_prob"].to_numpy(), 0.5)
        # The probability above which the same share of `oth`'s trials lies.
        thr = float(np.quantile(oth["y_prob"].to_numpy(), 1 - r["called_correct"]))
        o = _rates_at(oth["y_true"].to_numpy(), oth["y_prob"].to_numpy(), thr)
        rows.append({
            "regime": regime,
            "called_correct": r["called_correct"],
            "ref_threshold": 0.5,
            "ref_FN_rate": r["FN_rate"],
            "ref_FP_rate": r["FP_rate"],
            "other_threshold": thr,
            "other_called_correct": o["called_correct"],
            "other_FN_rate": o["FN_rate"],
            "other_FP_rate": o["FP_rate"],
        })
    return pd.DataFrame(rows)


def counts_at_threshold(preds: pd.DataFrame, regime: str, threshold: float) -> pd.Series:
    """The four quadrant counts when a trial is called correct if its probability is above
    `threshold`, in place of the model's own labels. At 0.5 they are the same counts as
    `confusion_counts(build_trial_prediction_table(preds, regime))`."""
    trials = build_trial_prediction_table(preds, regime)
    trials["y_pred"] = (trials["y_prob"] > threshold).astype(int)
    return confusion_counts(label_quadrants(trials))


def guessing_balance_by_threshold(
    preds: pd.DataFrame,
    regime: str,
    *,
    thresholds: Sequence[float] = tuple(np.round(np.arange(0.30, 0.8001, 0.01), 2)),
) -> pd.DataFrame:
    """The guessing chance that would balance the errors, at each threshold.

    One row per threshold: the two error rates, the chance that balances the counts
    (`balance_point`), and the chance that balances the rates under each placement rule
    (`rate_balance_point`). NaN where the errors are already balanced without guessing.
    Shows how much each answer depends on where the threshold sits.
    """
    rows = []
    for thr in thresholds:
        counts = counts_at_threshold(preds, regime, thr)
        rates = rate_balance_point(counts).set_index("mode")
        row = {
            "threshold": float(thr),
            "FN_rate": float(rates["FN_rate"].iloc[0]),
            "FP_rate": float(rates["FP_rate"].iloc[0]),
            "p_star_counts": balance_point(counts)["p_star"],
        }
        for mode in rates.index:
            row[f"p_star_rates_{mode}"] = float(rates.loc[mode, "p_star_rates"])
        rows.append(row)
    out = pd.DataFrame(rows)
    out.insert(0, "regime", regime)
    out[MODEL_FAMILY_COL] = model_folder(preds)
    return out


def random_intercept_shift(model: Any, trial_df: pd.DataFrame, target_col: str) -> pd.DataFrame:
    """How a fitted mixed model's random intercepts move its predictions, on the trials it
    was fitted on.

    `model` is a fitted `TrialLevelJuliaGLMERModel`; `trial_df` the trials it was fitted on.
    Each trial's intercept `b` is its participant's plus its item's, on the log-odds scale.
    One row:

    * `b_correct`, `b_wrong`: `b` averaged over correct and over wrong answers;
    * `b_class_weighted`: `b` averaged with the model's class weights, the weights the fit
      balanced the two kinds of answer with;
    * the share of trials called correct, and the class-weighted mean probability, with
      the intercepts in and with them set to 0, as for a new participant and item;
    * `threshold_putting_b_back`: the threshold on the intercepts-at-0 probability that adds
      `b_class_weighted` back: calling a trial correct when `eta + b_class_weighted > 0` is
      the same as `expit(eta) > expit(-b_class_weighted)`.
    """
    from scipy.special import expit, logit
    from sklearn.utils.class_weight import compute_sample_weight

    y = trial_df[target_col].astype(int).to_numpy()
    w = compute_sample_weight(model.class_weight, y)
    kept = model.predict_with
    try:
        model.predict_with = "known_levels"
        p_in = model.predict_proba(trial_df)
        model.predict_with = "fixed"
        p_zero = model.predict_proba(trial_df)
    finally:
        model.predict_with = kept
    b = logit(p_in) - logit(p_zero)
    b_w = float(np.sum(w * b) / np.sum(w))
    return pd.DataFrame([{
        "n_trials": len(y),
        "b_correct": float(b[y == 1].mean()),
        "b_wrong": float(b[y == 0].mean()),
        "b_class_weighted": b_w,
        "called_correct_intercepts_in": float((p_in > 0.5).mean()),
        "called_correct_intercepts_at_0": float((p_zero > 0.5).mean()),
        "weighted_mean_prob_intercepts_in": float(np.sum(w * p_in) / np.sum(w)),
        "weighted_mean_prob_intercepts_at_0": float(np.sum(w * p_zero) / np.sum(w)),
        "threshold_putting_b_back": float(expit(-b_w)),
        MODEL_FAMILY_COL: model.family,
    }])


def reweighted_probability(p: np.ndarray, class_ratio: float) -> np.ndarray:
    """What a model trained with balanced class weights would output for a trial whose real
    chance of a correct answer is `p`, in the ideal case.

    Balanced weights make each wrong answer count `class_ratio` times as much as a correct
    one (correct answers / wrong answers in the training data). In the ideal case that
    divides the odds of a correct answer by `class_ratio`:

        p_weighted = p / (p + class_ratio * (1 - p))

    So the weighted model's 0.5 sits where the real chance is `class_ratio / (1 +
    class_ratio)`, the share of correct answers in training. "Ideal" means the model's
    form is right; in practice the weights also move the slopes a little, not only the
    intercept.
    """
    return p / (p + class_ratio * (1 - p))
