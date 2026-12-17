"""One row per Study 2 trial: right or wrong, the confidence rating, the model's probability."""

from __future__ import annotations

from typing import Dict, Iterator, Tuple

import pandas as pd

from src.analyses.correctness_prediction.knowledge_regimes.descriptives import (
    CONFIDENCE_COL, PROB_COL, REGIME_COL, REGIME_ORDER, _bin_probability, attach_lextale, attach_predictions,
    fit_l1_model, load_showcase_frame,
)
from src.config import columns as Con
from src.modeling.provenance import MODEL_FAMILY_COL

PID = Con.PARTICIPANT_ID
RIGHT = Con.IS_CORRECT_COLUMN  # 1 when the chosen answer is the correct one
REGIME = REGIME_COL
RATING = CONFIDENCE_COL
PROB = PROB_COL
PROB_BINNED = "pred_prob_5_levels"
LEXTALE = "lextale"

NONE, PARTIAL, FULL = REGIME_ORDER
WITHIN = "within regimes"
MIXED = "regimes mixed"


def load(*, verbose: bool = True) -> pd.DataFrame:
    """Every Study 2 trial, with the paper's model's probability raw and cut into five equal-width
    levels. The rating has five levels, so the cut version is the like-for-like comparison."""
    trials = attach_predictions(load_showcase_frame(verbose=verbose), fit_l1_model(verbose=verbose), verbose=verbose)
    trials[PROB_BINNED] = _bin_probability(trials[PROB], 5)
    trials = attach_lextale(trials)
    return trials[[PID, Con.TRIAL_ID, REGIME, RIGHT, RATING, PROB, PROB_BINNED, LEXTALE, MODEL_FAMILY_COL]]


def trial_sets(trials: pd.DataFrame) -> Iterator[Tuple[str, pd.DataFrame]]:
    """The sets of trials an AUC is computed on: (name, trials). A right answer is compared
    with the wrong answers that share its `stratum`.

    * one regime on its own, for partial and no knowledge. Full knowledge is left out: people made
      0 to 5 errors each there, too few for an AUC per person.
    * `within regimes`: all three regimes, but a right answer is only compared with wrong answers of
      the same regime. Full knowledge adds the few comparisons it has.
    * `regimes mixed`: every right answer against every wrong one, whatever their regimes.
    """
    yield PARTIAL, trials[trials[REGIME] == PARTIAL].assign(stratum=PARTIAL)
    yield NONE, trials[trials[REGIME] == NONE].assign(stratum=NONE)
    yield WITHIN, trials.assign(stratum=trials[REGIME])
    yield MIXED, trials.assign(stratum=MIXED)


SETS: Dict[str, str] = {
    PARTIAL: "partial knowledge (read the paragraph)",
    NONE: "no knowledge (guessing)",
    WITHIN: "all regimes, compared within each",
    MIXED: "all regimes, mixed together",
}
