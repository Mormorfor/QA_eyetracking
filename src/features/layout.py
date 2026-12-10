"""Where each answer sat on screen, and how long it is.

The four answers are shuffled over the four screen positions (top, left, right, bottom).
These features describe that layout. They say nothing about where the participant
looked. This module makes them in two steps.

**Per area** (`create_area_layout`, a registry entry, saved in the area table):

    n_words          how many words the area showed on screen: its interest areas. The
                     reading times divide by the same count.
    screen_position  where the area sat: question, top, left, right or bottom

**Per trial** (`build_trial_level_layout_features`, a block of the model table). Every
length comes two ways: `n_words`, the word count, and `log2_words`, log2 of it, so one
unit is a doubling. A *relative* length compares an answer with the four answers on the
same trial. `n_words_rel` is its word count minus their mean word count, in words.
`log2_words_rel` is its log2 length minus the mean of their log2 lengths, so it compares
lengths as a ratio: +1 is twice the length of the trial's typical answer. A position is a
0/1 column, one per position.

    at_left__answer_A .. at_bottom__answer_D    where each answer sat. Top has no column:
                                                it is the one left when the other three are 0
    n_words__answer_A .. __answer_D,            each answer's length
    log2_words__answer_A .. __answer_D
    at_top__correct,                            the correct answer (answer_A): whether it
    n_words__correct, n_words_rel__correct,     sat at the top, and its length
    log2_words__correct, log2_words_rel__correct
    at_top__selected .. at_bottom__selected,    the chosen answer
    n_words__selected, n_words_rel__selected,
    log2_words__selected, log2_words_rel__selected
    n_words__top .. n_words__bottom,            the length of the answer at each position
    log2_words__top .. log2_words__bottom

Nothing here can be missing: every trial has four answers, each with at least one word,
in four different positions.
"""

from __future__ import annotations

from typing import List

import numpy as np
import pandas as pd

from src.config import columns as C
from src.config.columns import TRIAL_ID_COLS

SEP = C.DERIVED_SEP

# Each place on screen (`LOC_CHOICES`: answer_0(top), ...) by its short name
# (`POSITIONS`). The question is "question" in both.
POSITION_NAMES = dict(zip(C.LOC_CHOICES, [C.QUESTION_AREA, *C.POSITIONS]))
# The stems of the 0/1 position columns: at_top, at_left, at_right, at_bottom.
AT = {p: f"{C.AT_PREFIX}{p}" for p in C.POSITIONS}
AT_TOP = AT[C.POSITIONS[0]]
OTHER_POSITIONS = C.POSITIONS[1:]  # top is the one left out of each answer's 0/1 columns

# The length stems: each answer's length, and its length next to the others on its trial.
LENGTHS: List[str] = [C.N_WORDS, C.LOG2_WORDS]
RELATIVE_LENGTHS: List[str] = [C.N_WORDS_REL, C.LOG2_WORDS_REL]
# Both of them, in the order an answer's length columns appear.
ALL_LENGTHS: List[str] = [C.N_WORDS, C.N_WORDS_REL, C.LOG2_WORDS, C.LOG2_WORDS_REL]

# The model-table columns, in the order they are added.
PER_ANSWER_COLS: List[str] = (
    [f"{AT[p]}{SEP}{area}" for area in C.ANSWER_AREAS for p in OTHER_POSITIONS]
    + [f"{s}{SEP}{area}" for s in LENGTHS for area in C.ANSWER_AREAS]
)
CORRECT_COLS: List[str] = (
    [f"{AT_TOP}{SEP}{C.CORRECT_SUFFIX}"] + [f"{s}{SEP}{C.CORRECT_SUFFIX}" for s in ALL_LENGTHS]
)
SELECTED_COLS: List[str] = (
    [f"{AT[p]}{SEP}{C.SELECTED_SUFFIX}" for p in C.POSITIONS]
    + [f"{s}{SEP}{C.SELECTED_SUFFIX}" for s in ALL_LENGTHS]
)
BY_POSITION_COLS: List[str] = [f"{s}{SEP}{p}" for s in LENGTHS for p in C.POSITIONS]
LAYOUT_MODEL_COLS: List[str] = PER_ANSWER_COLS + CORRECT_COLS + SELECTED_COLS + BY_POSITION_COLS


def create_area_layout(df: pd.DataFrame) -> pd.DataFrame:
    """One row per trial and area: `n_words` and `screen_position`.

    `df` is the word table, one row per word, with each word's area by meaning
    (`area_label`) and by place (`area_screen_loc`).
    """
    keys = [*TRIAL_ID_COLS, C.AREA_LABEL_COLUMN]
    out = df.groupby(keys, as_index=False).agg(
        **{
            C.N_WORDS: (C.INTEREST_AREA_ID, "size"),
            C.SCREEN_POSITION: (C.AREA_SCREEN_LOCATION, "first"),
        }
    )
    out[C.SCREEN_POSITION] = out[C.SCREEN_POSITION].map(POSITION_NAMES)
    return out


def build_trial_level_layout_features(df: pd.DataFrame) -> pd.DataFrame:
    """One row per trial: the ids and every column of `LAYOUT_MODEL_COLS`.

    `df` is the wide word-level frame (`build.load_model_input`), with the area columns
    `n_words` and `screen_position` and the chosen letter, `selected_answer_label`.
    """
    keys = list(TRIAL_ID_COLS)
    a = df.loc[
        df[C.AREA_LABEL_COLUMN].isin(C.ANSWER_AREAS),
        [*keys, C.AREA_LABEL_COLUMN, C.N_WORDS, C.SCREEN_POSITION],
    ].drop_duplicates()
    # Sorted so each trial's four answers are in letter order; the mean below then adds
    # them up in the same order every time.
    a = a.sort_values([*keys, C.AREA_LABEL_COLUMN]).reset_index(drop=True)
    chosen = df.groupby(keys)[C.SELECTED_ANSWER_LABEL_COLUMN].first()

    a[C.LOG2_WORDS] = np.log2(a[C.N_WORDS])
    for length, relative in zip(LENGTHS, RELATIVE_LENGTHS):
        a[relative] = a[length] - a.groupby(keys)[length].transform("mean")
    for p in C.POSITIONS:
        a[AT[p]] = (a[C.SCREEN_POSITION] == p).astype(int)

    by_answer = a.set_index([*keys, C.AREA_LABEL_COLUMN])
    per_answer = by_answer[[*(AT[p] for p in OTHER_POSITIONS), *LENGTHS]].unstack(C.AREA_LABEL_COLUMN)
    per_answer.columns = [f"{name}{SEP}{area}" for name, area in per_answer.columns]

    correct = by_answer.xs(C.CORRECT_ANSWER_AREA, level=C.AREA_LABEL_COLUMN)[[AT_TOP, *ALL_LENGTHS]]
    correct = correct.add_suffix(f"{SEP}{C.CORRECT_SUFFIX}")

    a = a.merge(chosen.rename("chosen").reset_index(), on=keys, how="left")
    is_chosen = a[C.AREA_LABEL_COLUMN] == C.ANSWER_PREFIX + a["chosen"]
    selected = a[is_chosen].set_index(keys)[
        [*AT.values(), *ALL_LENGTHS]
    ].add_suffix(f"{SEP}{C.SELECTED_SUFFIX}")

    by_position = a.set_index([*keys, C.SCREEN_POSITION])[LENGTHS].unstack(C.SCREEN_POSITION)
    by_position.columns = [f"{name}{SEP}{p}" for name, p in by_position.columns]

    out = per_answer.join([correct, selected, by_position], how="outer").reset_index()
    return out[[*keys, *LAYOUT_MODEL_COLS]]
