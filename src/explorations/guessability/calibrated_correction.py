"""Study 1's guessing correction, with its two unknowns measured in Study 2.

The error analysis (`analyses/error_analysis/`) asks whether lucky guesses could explain why
the correctness model misses correct answers more often than wrong ones. It treats some of
Study 1's correct answers as lucky guesses by people who did not know the answer, and counts
them as wrong answers instead. That needs two numbers Study 1 cannot give, so the error
analysis tries several values of each:

* `p`, the chance that someone who does not know the answer still picks the right one;
* where the lucky guesses sit: how many of them the model called wrong.

Study 2 measures both. Under no knowledge every right answer is a guess, so

* `p` is the accuracy in the no-knowledge regime;
* `share_lucky_called_wrong` is the share of those right answers the model called wrong.

The model is the Study 2 analysis's own: fitted on every Study 1 trial and applied to Study 2
at its 0.5 threshold (`no_knowledge.knowqa_predictions`).

**The correction.** With `n_wrong` wrong answers, the number of lucky guesses hidden among the
correct answers is `L = n_wrong * p / (1 - p)`. A share `share_lucky_called_wrong` of them
were called wrong by the model and move from FN to TN; the rest were called right and move
from TP to FP. Both kinds of error are then also given as rates of the new totals: FN over the
`n_correct - L` correct answers left, FP over the `n_wrong + L` wrong ones.

**What it still assumes.** Every wrong answer in Study 1 comes from someone who did not know
the answer. A Study 1 reader who did not know, after reading the text, guesses right as often
as a Study 2 participant who never saw it, and the model treats their lucky guesses as it
treats Study 2's. Neither can be checked here.

**Uncertainty.** Study 2 has 18 participants, so `p` and `share_lucky_called_wrong` come with
an interval from resampling participants (both measured on the same resample). The Study 1
counts are taken as fixed.

The Study 1 counts are an input, not computed here: the caller passes the error analysis's
own (`error_analysis.compute.run_crossval_predictions`, validation half), so the counts are
the ones that analysis reports.
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import columns as Con
from src.lib.plotting.output import save_output
from src.modeling.confusion import QUAD_COLORS, QUAD_ORDER
from src.modeling.provenance import MODEL_FAMILY_COL, model_folder
from src.explorations.guessability.no_knowledge import ANALYSIS, NO_KNOWLEDGE
import src.analyses.correctness_prediction.knowledge_regimes.descriptives as D

FULL_KNOWLEDGE = "full knowledge"
N_BOOT = 2000


# ---------------------------------------------------------------------------
# What Study 2 measures
# ---------------------------------------------------------------------------


def _per_participant(knowqa: pd.DataFrame) -> pd.DataFrame:
    """One row per participant: the counts every Study 2 measurement here is built from.

    Counts rather than shares, so that a resample of participants can add them up.
    """
    y = knowqa[Con.IS_CORRECT_COLUMN].astype(int)
    called_wrong = knowqa[D.PRED_COL].astype(int) == 0
    nk = knowqa[D.REGIME_COL] == NO_KNOWLEDGE
    full = knowqa[D.REGIME_COL] == FULL_KNOWLEDGE
    parts = pd.DataFrame({
        Con.PARTICIPANT_ID: knowqa[Con.PARTICIPANT_ID],
        "nk_trials": nk,
        "nk_right": nk & (y == 1),
        "nk_right_called_wrong": nk & (y == 1) & called_wrong,
        "nk_called_right": nk & ~called_wrong,
        "full_right": full & (y == 1),
        "full_right_called_wrong": full & (y == 1) & called_wrong,
    })
    return parts.groupby(Con.PARTICIPANT_ID).sum()


def _measures(sums: pd.Series) -> Dict[str, float]:
    """The Study 2 measurements from summed counts.

    `p`: no-knowledge accuracy. `share_lucky_called_wrong`: of the no-knowledge right
    answers, the share the model called wrong. For comparison, measured directly on Study 2
    with what the participants knew as the label: `share_known_called_wrong`, the share of
    full-knowledge right answers the model called wrong, and `share_no_knowledge_called_right`,
    the share of all no-knowledge answers it called right.
    """
    return {
        "p": sums["nk_right"] / sums["nk_trials"],
        "share_lucky_called_wrong": sums["nk_right_called_wrong"] / sums["nk_right"],
        "share_known_called_wrong": sums["full_right_called_wrong"] / sums["full_right"],
        "share_no_knowledge_called_right": sums["nk_called_right"] / sums["nk_trials"],
    }


def study2_measurements(knowqa: pd.DataFrame) -> pd.DataFrame:
    """The Study 2 measurements, with their counts. `knowqa` is every KnowQA trial with the
    model's predictions (`no_knowledge.knowqa_predictions`)."""
    sums = _per_participant(knowqa).sum()
    out = {"participants": knowqa[Con.PARTICIPANT_ID].nunique(), **sums.to_dict(), **_measures(sums)}
    out[MODEL_FAMILY_COL] = model_folder(knowqa)
    return pd.DataFrame([out])


def _bootstrap_measures(knowqa: pd.DataFrame, n_boot: int, seed: int) -> pd.DataFrame:
    """`_measures` on `n_boot` resamples of the participants, drawn with replacement."""
    per = _per_participant(knowqa)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(per), size=(n_boot, len(per)))
    rows = [_measures(per.iloc[i].sum()) for i in idx]
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# The correction
# ---------------------------------------------------------------------------


def calibrated_adjust(counts: pd.Series, p: float, share_lucky_called_wrong: float) -> Dict[str, float]:
    """Study 1's four counts after moving `L = n_wrong * p / (1 - p)` lucky guesses to the
    wrong-answer side, a share `share_lucky_called_wrong` of them from FN to TN and the rest
    from TP to FP, and the two error rates of the new totals.

    Stops if the move needs more trials than FN or TP holds: the measured numbers would then
    not fit these counts, and capping the move would report a different correction than the
    one asked for.
    """
    TP, TN, FP, FN = (float(counts[q]) for q in QUAD_ORDER)
    n_correct, n_wrong = TP + FN, TN + FP
    L = n_wrong * p / (1 - p)
    from_fn = L * share_lucky_called_wrong
    from_tp = L - from_fn
    if from_fn > FN or from_tp > TP:
        raise ValueError(
            f"p = {p:.3f} gives {L:.0f} lucky guesses: {from_fn:.0f} to take from FN ({FN:.0f}) "
            f"and {from_tp:.0f} from TP ({TP:.0f}). The counts cannot hold that."
        )
    fn, fp = FN - from_fn, FP + from_tp
    fn_rate, fp_rate = fn / (n_correct - L), fp / (n_wrong + L)
    return {
        "n_lucky": L,
        "FN": fn,
        "FP": fp,
        "FN_rate": fn_rate,
        "FP_rate": fp_rate,
        "FN_rate/FP_rate": fn_rate / fp_rate,
        "FN/FP": fn / fp,
    }


def share_needed_for_equal_rates(counts: pd.Series, p: float) -> float:
    """At guess rate `p`, the share of lucky guesses the model would have to call wrong for
    the two corrected error rates to come out equal.

    The share against which the measured `share_lucky_called_wrong` can be read: below it,
    the corrected FN rate ends up under the FP rate. Setting the two rates of
    `calibrated_adjust` equal gives, with `L` lucky guesses,

        share = ((FP + L)(n_correct - L) - FN (n_wrong + L)) / (L ((n_correct - L) - (n_wrong + L)))

    NaN when no share between 0 and 1 works. Above 1: the FN rate ends up under the FP rate
    even if every lucky guess was called wrong. Below 0: it stays above even if none was.
    """
    TP, TN, FP, FN = (float(counts[q]) for q in QUAD_ORDER)
    n_correct, n_wrong = TP + FN, TN + FP
    L = n_wrong * p / (1 - p)
    share = ((FP + L) * (n_correct - L) - FN * (n_wrong + L)) / (L * ((n_correct - L) - (n_wrong + L)))
    return float(share) if 0 <= share <= 1 else np.nan


def correction_table(
    counts_by_regime: Dict[str, pd.Series],
    knowqa: pd.DataFrame,
    *,
    n_boot: int = N_BOOT,
    seed: int = 0,
) -> pd.DataFrame:
    """One row per Study 1 regime: the errors as observed, and after the correction with the
    Study 2 measurements, with a 95% interval from resampling Study 2's participants.

    `counts_by_regime` maps a regime's name to its four counts (`modeling.confusion.
    confusion_counts`). The Study 1 counts and the Study 2 predictions must come from the
    same kind of model, or the measurements would describe a different model than the one
    whose errors they correct.
    """
    family = model_folder(knowqa)
    for regime, counts in counts_by_regime.items():
        assert counts.attrs.get(MODEL_FAMILY_COL) == family, (
            f"{regime}: Study 1 counts from {counts.attrs.get(MODEL_FAMILY_COL)!r}, "
            f"Study 2 predictions from {family!r}"
        )

    point = study2_measurements(knowqa).iloc[0]
    boot = _bootstrap_measures(knowqa, n_boot, seed)

    rows = []
    for regime, counts in counts_by_regime.items():
        TP, TN, FP, FN = (float(counts[q]) for q in QUAD_ORDER)
        fn_rate, fp_rate = FN / (TP + FN), FP / (TN + FP)
        adj = calibrated_adjust(counts, point["p"], point["share_lucky_called_wrong"])
        draws = pd.DataFrame([
            calibrated_adjust(counts, b["p"], b["share_lucky_called_wrong"]) for _, b in boot.iterrows()
        ])
        row = {
            "regime": regime,
            "n_trials": int(TP + TN + FP + FN),
            "FN": FN, "FP": FP,
            "FN_rate": fn_rate, "FP_rate": fp_rate,
            "FN_rate/FP_rate": fn_rate / fp_rate, "FN/FP": FN / FP,
            "p": point["p"],
            "share_lucky_called_wrong": point["share_lucky_called_wrong"],
            "share_needed_for_equal_rates": share_needed_for_equal_rates(counts, point["p"]),
            # The rate ratio if the model had called every lucky guess wrong: the error
            # analysis's `excuse_false_negatives` scenario, at the measured `p`.
            "corrected_FN_rate/FP_rate_if_all_called_wrong":
                calibrated_adjust(counts, point["p"], 1.0)["FN_rate/FP_rate"],
        }
        row.update({f"corrected_{k}": v for k, v in adj.items()})
        for k in ["FN_rate", "FP_rate", "FN_rate/FP_rate", "FN/FP"]:
            lo, hi = np.percentile(draws[k], [2.5, 97.5])
            row[f"corrected_{k}_lo"], row[f"corrected_{k}_hi"] = lo, hi
        rows.append(row)

    out = pd.DataFrame(rows)
    out["n_boot"] = n_boot
    out[MODEL_FAMILY_COL] = family
    return out


def measurement_intervals(knowqa: pd.DataFrame, *, n_boot: int = N_BOOT, seed: int = 0) -> pd.DataFrame:
    """The Study 2 measurements with a 95% interval from resampling participants: one row
    each. The same resamples as `correction_table` with the same `seed`."""
    point = study2_measurements(knowqa).iloc[0]
    boot = _bootstrap_measures(knowqa, n_boot, seed)
    return pd.DataFrame([
        {"measure": k, "value": point[k], "lo": np.percentile(boot[k], 2.5),
         "hi": np.percentile(boot[k], 97.5)}
        for k in boot.columns
    ])


# ---------------------------------------------------------------------------
# Figure
# ---------------------------------------------------------------------------


def plot_calibrated_correction(
    table: pd.DataFrame,
    *,
    titles: Optional[Dict[str, str]] = None,
    save: Optional[bool] = None,
    to_paper=None,
    close: Optional[bool] = None,
) -> Tuple[plt.Figure, pd.DataFrame]:
    """FN rate and FP rate for each Study 1 regime, as observed and after the correction.

    One panel per regime, on a shared axis since rates have no units. The corrected bars
    carry the 95% interval from resampling Study 2's participants; the observed ones have
    none, because the Study 1 counts are taken as fixed.
    """
    titles = titles or {}
    fig, axes = plt.subplots(1, len(table), figsize=(4.6 * len(table), 4.4), sharey=True)
    axes = np.atleast_1d(axes)
    x = np.arange(2)
    for ax, (_, row) in zip(axes, table.iterrows()):
        for col, quad, off in [("FN_rate", "FN", -0.19), ("FP_rate", "FP", 0.19)]:
            corrected = row[f"corrected_{col}"]
            bars = ax.bar(x + off, [row[col], corrected], width=0.36, color=QUAD_COLORS[quad],
                          label=f"{quad} rate")
            ax.errorbar(x[1] + off, corrected, fmt="none", ecolor="black", capsize=3,
                        yerr=[[corrected - row[f"corrected_{col}_lo"]],
                              [row[f"corrected_{col}_hi"] - corrected]])
            ax.bar_label(bars, fmt="%.3f", fontsize=8, padding=2)
        ax.set_xticks(x, labels=[
            f"observed\nrate ratio {row['FN_rate/FP_rate']:.2f}",
            f"corrected\nrate ratio {row['corrected_FN_rate/FP_rate']:.2f}\n"
            f"[{row['corrected_FN_rate/FP_rate_lo']:.2f}, {row['corrected_FN_rate/FP_rate_hi']:.2f}]",
        ], fontsize=9)
        ax.set_title(f"{titles.get(row['regime'], row['regime'])}\n(n={row['n_trials']})", fontsize=10)
    axes[0].set_ylabel("share of that kind of answer the model got wrong")
    axes[0].legend(fontsize=8)
    first = table.iloc[0]
    fig.suptitle(
        f"Study 1 errors corrected with Study 2's guess rate p = {first['p']:.3f} and "
        f"share of lucky guesses called wrong = {first['share_lucky_called_wrong']:.3f}",
        fontsize=11,
    )
    plt.tight_layout()

    save_output(
        fig,
        analysis=ANALYSIS,
        plot="calibrated_correction",
        subdir=model_folder(table),
        tables={"correction": table},
        save=save,
        to_paper=to_paper,
        close=close,
    )
    return fig, table
