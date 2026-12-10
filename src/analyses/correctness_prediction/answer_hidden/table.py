"""The answer-hidden tables and feature sets, as this analysis reads them.

The table is built by `features/answer_hidden.py` and saved as `features/answer_hidden.csv`,
beside the paper's `model_ready.csv` (`python scripts/build_answer_hidden.py --dataset l1`,
then `--dataset knowqa`). It holds the same trials and measures as the paper's table, with
the answers named by screen position, by whether they were chosen, and by their spread over
the four, so that nothing in it says which answer is correct.

The feature sets are saved as JSON in `configs/feature_sets/answer_hidden/`, in the format of
the paper's sets: each of the paper's three saved models under each naming
(`select_1_position`, `select_1_selected`, `select_1_spread`, ...), and the chosen
deliberation set under each naming (`deliberation_*`, see `deliberation.py`). Each is the
paper's set with every column about the answers replaced by its version under that naming:

* position: the same measure at each of the four positions;
* selected: the matching comparison with the chosen answer (`__correct` -> `__selected`,
  `__wrong_mean` -> `__unselected_mean`, ...), and all five for a column on one letter;
* spread: the measure's largest, average and smallest value over the four answers.

A last-look column about the answers becomes one 0/1 column per position (bottom left out
as the reference), whether the last look was at the chosen answer, or nothing under spread.
The layout columns of `extended_selection` become the chosen answer's, the relative length at
each position (bottom left out), or the longest and shortest relative length; whether the
correct answer sat at the top has no position or spread version. The shares of
looking time add up to 1 over the question and the answers, so a share that the others in
the set fix exactly is left out.
"""

from __future__ import annotations

from typing import Dict, List

import pandas as pd

from src.config.outputs import FEATURE_SETS_DIR
from src.features.answer_hidden import load_answer_hidden
from src.modeling.feature_sets import load_feature_sets
from src.analyses.correctness_prediction.knowledge_regimes.descriptives import load_showcase_frame

HIDDEN_FEATURE_SETS_DIR = FEATURE_SETS_DIR / "answer_hidden"


def load_hidden_table(dataset_key: str, verbose: bool = True) -> pd.DataFrame:
    """The saved answer-hidden table of `dataset_key` ("l1" or "knowqa"). Study 2's comes
    with the regime, session and confidence rating attached, as the paper's Study 2 table
    does (`load_showcase_frame`)."""
    table = load_answer_hidden(dataset_key)
    if dataset_key == "knowqa":
        return load_showcase_frame(table, verbose=verbose)
    return table


def hidden_feature_sets() -> Dict[str, List[str]]:
    """The saved answer-hidden feature sets, as `{name: columns}`."""
    return load_feature_sets(HIDDEN_FEATURE_SETS_DIR)
