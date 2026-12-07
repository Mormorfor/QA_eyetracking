"""Where each answer sat on screen, and how long it is.

The four answers are shuffled over the four screen positions (top, left, right, bottom).
These features describe that layout. They say nothing about where the participant
looked. This module makes them in two steps.

**Per area** (`create_area_layout`, a registry entry, saved in the area table):

    n_words          how many words the area showed on screen: its interest areas. The
                     reading times divide by the same count.
    screen_position  where the area sat: question, top, left, right or bottom

**Per trial** (`build_trial_level_layout_features`, a block of the model table). A
length is log2 of the word count, so one unit is a doubling. A *relative* length is that
minus the mean of the four answers' log2 lengths on the same trial. A position is a 0/1
column, one per position.

    at_left__answer_A .. at_bottom__answer_D  where each answer sat. Top has no column:
                                              it is the one left when the other three are 0
    log2_words__answer_A .. __answer_D        each answer's length
    at_top__correct, log2_words_rel__correct  the correct answer (answer_A)
    at_top__selected .. at_bottom__selected,  the chosen answer
    log2_words__selected,
    log2_words_rel__selected
    log2_words__top .. log2_words__bottom     the length of the answer at each position

Nothing here can be missing: every trial has four answers, each with at least one word,
in four different positions, and the build stops if not.
"""

from __future__ import annotations

from typing import List

import numpy as np
import pandas as pd

from src.config import columns as C
from src.config.columns import TRIAL_ID_COLS

SEP = C.DERIVED_SEP

# Area columns.
N_WORDS = "n_words"
SCREEN_POSITION = "screen_position"

# The positions by short name, in the order of `LOC_CHOICES`, which names them by
# their place on screen (answer_0(top), ...). The question is "question" in both.
POSITIONS: List[str] = ["top", "left", "right", "bottom"]
POSITION_NAMES = dict(zip(C.LOC_CHOICES, [C.QUESTION_AREA, *POSITIONS]))
OTHER_POSITIONS = POSITIONS[1:]  # top is the one left out of each answer's 0/1 columns

SELECTED_SUFFIX = "selected"

# The model-table columns, in the order they are added.
PER_ANSWER_COLS: List[str] = (
    [f"at_{p}{SEP}{area}" for area in C.ANSWER_AREAS for p in OTHER_POSITIONS]
    + [f"log2_words{SEP}{area}" for area in C.ANSWER_AREAS]
)
CORRECT_COLS: List[str] = [f"at_top{SEP}{C.CORRECT_SUFFIX}", f"log2_words_rel{SEP}{C.CORRECT_SUFFIX}"]
SELECTED_COLS: List[str] = (
    [f"at_{p}{SEP}{SELECTED_SUFFIX}" for p in POSITIONS]
    + [f"log2_words{SEP}{SELECTED_SUFFIX}", f"log2_words_rel{SEP}{SELECTED_SUFFIX}"]
)
BY_POSITION_COLS: List[str] = [f"log2_words{SEP}{p}" for p in POSITIONS]
LAYOUT_MODEL_COLS: List[str] = PER_ANSWER_COLS + CORRECT_COLS + SELECTED_COLS + BY_POSITION_COLS


def create_area_layout(df: pd.DataFrame) -> pd.DataFrame:
    """One row per trial and area: `n_words` and `screen_position`.

    `df` is the word table, one row per word, with each word's area by meaning
    (`area_label`) and by place (`area_screen_loc`). Stops if an area's words sit in
    more than one place, if a place is not one of the five, or if a trial does not have
    four answers in four different places.
    """
    keys = [*TRIAL_ID_COLS, C.AREA_LABEL_COLUMN]
    out = df.groupby(keys, as_index=False).agg(
        **{
            N_WORDS: (C.INTEREST_AREA_ID, "size"),
            "n_places": (C.AREA_SCREEN_LOCATION, "nunique"),
            "place": (C.AREA_SCREEN_LOCATION, "first"),
        }
    )
    split = out[out["n_places"] != 1]
    assert split.empty, (
        f"{len(split)} area(s) have words in more than one screen place. "
        f"First: {split[keys].head().to_dict('records')}"
    )
    out[SCREEN_POSITION] = out["place"].map(POSITION_NAMES)
    unknown = out[out[SCREEN_POSITION].isna()]
    assert unknown.empty, (
        f"{len(unknown)} area(s) sit in a place that is not one of {list(POSITION_NAMES)}: "
        f"{sorted(unknown['place'].astype(str).unique())}"
    )

    answers = out[out[C.AREA_LABEL_COLUMN].isin(C.ANSWER_AREAS)]
    per_trial = answers.groupby(list(TRIAL_ID_COLS)).agg(
        n=(SCREEN_POSITION, "size"), n_places=(SCREEN_POSITION, "nunique")
    )
    bad = per_trial[(per_trial["n"] != 4) | (per_trial["n_places"] != 4)]
    n_trials = df[list(TRIAL_ID_COLS)].drop_duplicates().shape[0]
    assert bad.empty and len(per_trial) == n_trials, (
        f"{len(bad)} trial(s) do not have four answers in four different places, and "
        f"{n_trials - len(per_trial)} trial(s) have no answer at all. "
        f"First: {bad.head().reset_index().to_dict('records')}"
    )
    return out[[*keys, N_WORDS, SCREEN_POSITION]]


def build_trial_level_layout_features(df: pd.DataFrame) -> pd.DataFrame:
    """One row per trial: the ids and every column of `LAYOUT_MODEL_COLS`.

    `df` is the wide word-level frame (`build.load_model_input`). It must hold the area
    columns `n_words` and `screen_position` and the chosen letter,
    `selected_answer_label`.
    """
    keys = list(TRIAL_ID_COLS)
    missing = [c for c in (N_WORDS, SCREEN_POSITION) if c not in df.columns]
    if missing:
        raise KeyError(
            f"answer layout columns missing: {missing}. They are made by "
            "features/layout.py::create_area_layout when the dataset is built; "
            "rebuild it (scripts/build_dataset.py)."
        )

    a = df.loc[
        df[C.AREA_LABEL_COLUMN].isin(C.ANSWER_AREAS),
        [*keys, C.AREA_LABEL_COLUMN, N_WORDS, SCREEN_POSITION],
    ].drop_duplicates()
    # Sorted so each trial's four answers are in letter order; the mean below then adds
    # them up in the same order every time.
    a = a.sort_values([*keys, C.AREA_LABEL_COLUMN]).reset_index(drop=True)
    assert not a.duplicated([*keys, C.AREA_LABEL_COLUMN]).any(), (
        "an answer has more than one word count or screen position in one trial"
    )
    assert (a.groupby(keys).size() == 4).all(), "a trial without all four answers"

    chosen = df.groupby(keys)[C.SELECTED_ANSWER_LABEL_COLUMN].first()
    assert chosen.notna().all(), f"{int(chosen.isna().sum())} trial(s) have no chosen answer"
    assert chosen.isin(C.ANSWER_LABELS).all(), (
        f"chosen answers outside {C.ANSWER_LABELS}: {sorted(set(chosen) - set(C.ANSWER_LABELS))}"
    )

    a["log2_words"] = np.log2(a[N_WORDS])
    a["log2_words_rel"] = a["log2_words"] - a.groupby(keys)["log2_words"].transform("mean")
    for p in POSITIONS:
        a[f"at_{p}"] = (a[SCREEN_POSITION] == p).astype(int)

    by_answer = a.set_index([*keys, C.AREA_LABEL_COLUMN])
    per_answer = by_answer[[*(f"at_{p}" for p in OTHER_POSITIONS), "log2_words"]].unstack(C.AREA_LABEL_COLUMN)
    per_answer.columns = [f"{name}{SEP}{area}" for name, area in per_answer.columns]

    correct = by_answer.xs(C.CORRECT_ANSWER_AREA, level=C.AREA_LABEL_COLUMN)[["at_top", "log2_words_rel"]]
    correct = correct.add_suffix(f"{SEP}{C.CORRECT_SUFFIX}")

    a = a.merge(chosen.rename("chosen").reset_index(), on=keys, how="left")
    is_chosen = a[C.AREA_LABEL_COLUMN] == C.ANSWER_PREFIX + a["chosen"]
    assert (is_chosen.groupby([a[k] for k in keys]).sum() == 1).all(), "not one chosen answer per trial"
    selected = a[is_chosen].set_index(keys)[
        [*(f"at_{p}" for p in POSITIONS), "log2_words", "log2_words_rel"]
    ].add_suffix(f"{SEP}{SELECTED_SUFFIX}")

    by_position = a.set_index([*keys, SCREEN_POSITION])["log2_words"].unstack(SCREEN_POSITION)
    by_position.columns = [f"log2_words{SEP}{p}" for p in by_position.columns]

    out = per_answer.join([correct, selected, by_position], how="outer").reset_index()
    out = out[[*keys, *LAYOUT_MODEL_COLS]]
    assert len(out) == len(chosen), "not one row per trial"
    assert out[LAYOUT_MODEL_COLS].notna().all().all(), "a layout feature is missing on some trial"
    return out
