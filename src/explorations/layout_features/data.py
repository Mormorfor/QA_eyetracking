"""Per trial: where each answer sat on screen, how long it is, and whether the scan reached it
first. Joined onto the tables the correctness model is scored on.

Three groups, each for its own question:

* **Guessing signs**, about the answer the participant chose: was it the top answer, was it the
  first answer the scan reached, and how long is it next to the others. Without knowledge,
  people choose the top answer and long answers more often than chance
  (`explorations/position_bias`). None of these needs the answer key.
* **The correct answer**: the same three, about the correct answer. These need the answer key,
  as the paper's model does.
* **Every answer**: where each kind of answer (A-D) sat and how long it is. Without the answer
  key: the length of the answer at each position, and where the chosen one sat.

**Position and length are built with every other feature**, by `features/layout.py`, and
are in each dataset's `model_ready.csv`; that module says how they are defined. They are
read from there. The tables with the answer key hidden leave them out, so they are copied
across from the matching table with the key.

**"Reached first" is built here.** It needs gaze before the decision, the final selection
press, as in `position_bias`. On a few Study 1 trials there is none (`position_bias.data`
gives the reasons); there it has no value, and the build prints how many. The model fills it
with 0 and warns, as it does every missing value (`conventions.md`, accepted deviations).
"""

from __future__ import annotations

from typing import Dict

import pandas as pd

from src.checks import assert_full_coverage
from src.config import columns as Con
from src.explorations.answer_hidden.run import load_tables as load_answer_hidden_tables
from src.explorations.drift_diffusion.data import KEYS, LABELS, load_fixations, load_trials
from src.explorations.position_bias.data import answers_table
from src.features import layout as LY

SEP = Con.DERIVED_SEP
CORRECT_LABEL = LABELS[0]  # A is always the correct answer

SELECTED = LY.SELECTED_SUFFIX
CORRECT = Con.CORRECT_SUFFIX

# Guessing signs: the chosen answer.
GUESS_SIGNS = [f"at_top{SEP}{SELECTED}", f"reached_first{SEP}{SELECTED}", f"log2_words_rel{SEP}{SELECTED}"]

# The correct answer.
CORRECT_TOP = f"at_top{SEP}{CORRECT}"
CORRECT_FIRST = f"reached_first{SEP}{CORRECT}"
CORRECT_LENGTH = f"log2_words_rel{SEP}{CORRECT}"

# Every answer, by kind (needs the answer key).
ALL_POSITIONS = [f"at_{p}{SEP}{Con.ANSWER_PREFIX}{k}" for k in LABELS for p in LY.OTHER_POSITIONS]
ALL_LENGTHS = [f"log2_words{SEP}{Con.ANSWER_PREFIX}{k}" for k in LABELS]

# Every answer, without the answer key: where the chosen one sat, the length of the answer at
# each position, and the chosen one's length.
SELECTED_LAYOUT = (
    [f"at_{p}{SEP}{SELECTED}" for p in LY.OTHER_POSITIONS]
    + LY.BY_POSITION_COLS
    + [f"log2_words{SEP}{SELECTED}"]
)

# Built here; the rest come from the model table.
REACHED_FIRST = [f"reached_first{SEP}{SELECTED}", CORRECT_FIRST]

FEATURE_COLS = list(dict.fromkeys(
    GUESS_SIGNS + [CORRECT_TOP, CORRECT_FIRST, CORRECT_LENGTH] + ALL_POSITIONS + ALL_LENGTHS + SELECTED_LAYOUT
))
LAYOUT_COLS = [c for c in FEATURE_COLS if c not in REACHED_FIRST]
assert set(LAYOUT_COLS) <= set(LY.LAYOUT_MODEL_COLS), "a layout column the model table does not have"


def reached_first(dataset_key: str, verbose: bool = True) -> pd.DataFrame:
    """One row per trial: the trial ids and the two columns of `REACHED_FIRST`."""
    fix = load_fixations(dataset_key, verbose=verbose)
    trials = load_trials(dataset_key, fix, verbose=verbose)
    a = answers_table(dataset_key, fix, trials)
    # Missing where the trial has no gaze before the decision (`order` is missing there).
    a["reached_first"] = (a["order"] == 1).astype(float).where(a["order"].notna())

    correct = a[a["label"] == CORRECT_LABEL].set_index(KEYS)["reached_first"].rename(CORRECT_FIRST)
    selected = a[a["is_chosen"] == 1].set_index(KEYS)["reached_first"].rename(REACHED_FIRST[0])
    out = pd.concat([selected, correct], axis=1).reset_index()
    assert len(out) == len(trials), "not one row per trial"

    if verbose:
        n_missing = out[REACHED_FIRST].isna().sum()
        n_missing = n_missing[n_missing > 0]
        detail = ", ".join(f"{c} {n}" for c, n in n_missing.items()) or "none"
        print(f"{dataset_key}: {len(out)} trials; missing values: {detail}")
    return out


def load_tables(verbose: bool = True, rebuild: bool = False) -> Dict[str, pd.DataFrame]:
    """The four trial tables of `explorations/answer_hidden` -- each study with the answer key
    known (`l1`, `knowqa`) and hidden (`l1_hidden`, `knowqa_hidden`) -- with every column of
    `FEATURE_COLS`. `rebuild` is passed on to `answer_hidden.run.load_tables`."""
    tables = load_answer_hidden_tables(verbose=verbose, rebuild=rebuild)
    for key in ("l1", "knowqa"):
        missing = [c for c in LAYOUT_COLS if c not in tables[key].columns]
        assert not missing, (
            f"{key}: the model table has no layout columns {missing}; rebuild the dataset "
            "(scripts/build_dataset.py)."
        )
    reached = {key: reached_first(key, verbose=verbose) for key in ("l1", "knowqa")}
    out = {}
    for name, table in tables.items():
        key = name.removesuffix("_hidden")
        parts = [("reached first", reached[key])]
        if name != key:
            parts.append(("layout, from the table with the answer key", tables[key][[*KEYS, *LAYOUT_COLS]]))
        for what, part in parts:
            clash = sorted((set(part.columns) - set(KEYS)) & set(table.columns))
            assert not clash, f"{name} already has columns named {clash}"
            assert_full_coverage(table, part, KEYS, f"{name}: {what}")
            table = table.merge(part, on=KEYS, how="left", validate="one_to_one")
        out[name] = table
    return out
