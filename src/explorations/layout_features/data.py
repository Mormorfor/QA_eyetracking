"""Per trial: where each answer sat on screen, how long it is, and whether the scan reached it
first. Built as model features and joined onto the tables the correctness model is scored on.

Three groups, each for its own question:

* **Guessing signs**, about the answer the participant chose: was it the top answer, was it the
  first answer the scan reached, and how long is it next to the others. Without knowledge,
  people choose the top answer and long answers more often than chance
  (`explorations/position_bias`). None of these needs the answer key.
* **The correct answer**: the same three, about the correct answer. These need the answer key,
  as the paper's model does.
* **Every answer**: where each kind of answer (A-D) sat and how long it is. Without the answer
  key: the length of the answer at each position, and where the chosen one sat.

A position is a yes/no column (1 or 0) for left, right and bottom, so top is the reference;
`at_top` is kept as its own column for the first two groups. A length is log2 of the word
count, so one unit is a doubling. A *relative* length is the answer's log2 length minus the
mean of the four answers' on that trial.

**"Reached first" needs gaze before the decision**, the final selection press, as in
`position_bias`. On a few Study 1 trials there is none (`position_bias.data` gives the
reasons); there it has no value, and the build prints how many. The model fills it with 0 and
warns, as it does every missing value (`conventions.md`, accepted deviations).
"""

from __future__ import annotations

from typing import Dict

import numpy as np
import pandas as pd

from src.checks import assert_full_coverage
from src.config import columns as Con
from src.explorations.answer_hidden.run import load_tables as load_answer_hidden_tables
from src.explorations.drift_diffusion.data import KEYS, LABELS, load_fixations, load_trials
from src.explorations.position_bias.data import POSITIONS, answers_table

SEP = Con.DERIVED_SEP
CORRECT_LABEL = LABELS[0]  # A is always the correct answer
OTHER_POSITIONS = POSITIONS[1:]  # top is the reference

SELECTED = "selected"
CORRECT = "correct"

# Guessing signs: the chosen answer.
GUESS_SIGNS = [f"at_top{SEP}{SELECTED}", f"reached_first{SEP}{SELECTED}", f"log2_words_rel{SEP}{SELECTED}"]

# The correct answer.
CORRECT_TOP = f"at_top{SEP}{CORRECT}"
CORRECT_FIRST = f"reached_first{SEP}{CORRECT}"
CORRECT_LENGTH = f"log2_words_rel{SEP}{CORRECT}"

# Every answer, by kind (needs the answer key).
ALL_POSITIONS = [f"at_{p}{SEP}{Con.ANSWER_PREFIX}{k}" for k in LABELS for p in OTHER_POSITIONS]
ALL_LENGTHS = [f"log2_words{SEP}{Con.ANSWER_PREFIX}{k}" for k in LABELS]

# Every answer, without the answer key: where the chosen one sat, the length of the answer at
# each position, and the chosen one's length.
SELECTED_LAYOUT = (
    [f"at_{p}{SEP}{SELECTED}" for p in OTHER_POSITIONS]
    + [f"log2_words{SEP}{p}" for p in POSITIONS]
    + [f"log2_words{SEP}{SELECTED}"]
)

FEATURE_COLS = list(dict.fromkeys(
    GUESS_SIGNS + [CORRECT_TOP, CORRECT_FIRST, CORRECT_LENGTH] + ALL_POSITIONS + ALL_LENGTHS + SELECTED_LAYOUT
))


def trial_features(dataset_key: str, verbose: bool = True) -> pd.DataFrame:
    """One row per trial: the trial ids and every column of `FEATURE_COLS`."""
    fix = load_fixations(dataset_key, verbose=verbose)
    trials = load_trials(dataset_key, fix, verbose=verbose)
    a = answers_table(dataset_key, fix, trials)

    a["log2_words"] = np.log2(a["n_words"])
    a["log2_words_rel"] = a["log2_words"] - a.groupby(KEYS)["log2_words"].transform("mean")
    for p in POSITIONS:
        a[f"at_{p}"] = (a["position"] == p).astype(float)
    # Missing where the trial has no gaze before the decision (`order` is missing there).
    a["reached_first"] = (a["order"] == 1).astype(float).where(a["order"].notna())

    by_answer = a.set_index([*KEYS, "label"])
    per_answer = ["at_top", "reached_first", "log2_words_rel"]
    correct = by_answer.xs(CORRECT_LABEL, level="label")[per_answer].add_suffix(f"{SEP}{CORRECT}")
    selected = a[a["is_chosen"] == 1].set_index(KEYS)[
        [*per_answer, *(f"at_{p}" for p in OTHER_POSITIONS), "log2_words"]
    ].add_suffix(f"{SEP}{SELECTED}")

    by_kind = by_answer[[*(f"at_{p}" for p in OTHER_POSITIONS), "log2_words"]].unstack("label")
    by_kind.columns = [f"{name}{SEP}{Con.ANSWER_PREFIX}{label}" for name, label in by_kind.columns]
    by_position = a.set_index([*KEYS, "position"])["log2_words"].unstack("position")
    by_position.columns = [f"log2_words{SEP}{p}" for p in by_position.columns]

    out = correct.join([selected, by_kind, by_position], how="outer").reset_index()
    assert len(out) == len(trials), "not one row per trial"
    out = out[[*KEYS, *FEATURE_COLS]]

    if verbose:
        n_missing = out[FEATURE_COLS].isna().sum()
        n_missing = n_missing[n_missing > 0]
        detail = ", ".join(f"{c} {n}" for c, n in n_missing.items()) or "none"
        print(f"{dataset_key}: {len(out)} trials; missing values: {detail}")
    return out


def load_tables(verbose: bool = True, rebuild: bool = False) -> Dict[str, pd.DataFrame]:
    """The four trial tables of `explorations/answer_hidden` -- each study with the answer key
    known (`l1`, `knowqa`) and hidden (`l1_hidden`, `knowqa_hidden`) -- with `FEATURE_COLS`
    added. `rebuild` is passed on to `answer_hidden.run.load_tables`."""
    tables = load_answer_hidden_tables(verbose=verbose, rebuild=rebuild)
    features = {key: trial_features(key, verbose=verbose) for key in ("l1", "knowqa")}
    out = {}
    for name, table in tables.items():
        f = features[name.removesuffix("_hidden")]
        clash = sorted(set(FEATURE_COLS) & set(table.columns))
        assert not clash, f"{name} already has columns named {clash}"
        assert_full_coverage(table, f, KEYS, f"{name}: layout features")
        out[name] = table.merge(f, on=KEYS, how="left", validate="one_to_one")
    return out
