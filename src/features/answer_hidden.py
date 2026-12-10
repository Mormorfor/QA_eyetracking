"""The model table with nothing in it that says which answer is correct.

In the paper's model table (`build.py`) the answers are named by letter, and `answer_A` is
always the correct one, so any column about one answer tells a model which answer is right.
This table holds the same measures with the answers named three other ways:

* **position** -- where the answer sat on screen: `skip_rate__answer_0(top)` ..
  `__answer_3(bottom)`. The answers are shuffled over the positions on every trial, so a
  position says nothing about correctness.
* **selected** -- the chosen answer against the other three: `__selected`,
  `__unselected_mean`, `__selected_contrast`, `__selected_distance_furthest`,
  `__selected_distance_closest`. These are the paper's five comparisons
  (`build.add_answer_correct_wrong_contrast_columns`) with the chosen answer where the paper
  has the correct one.
* **spread** -- the largest, average and smallest value over the four answers:
  `__answer_max`, `__answer_mean`, `__answer_min`.

The table is made from what the paper's pipeline already computes. The area measurements are
read by screen position instead of by letter. The reading times and the last looks, which the
paper's trial table keeps by letter, are moved to the position that letter held on the trial.
The selected and spread versions are then worked out from the four positions. The letters only
say where each value belongs. An answer with no value (pupil size or first-fixation duration
on an answer never looked at) is skipped by the comparisons and the spread, as in the paper.

Named the three ways: the area measurements (`AREA_METRIC_COLUMNS_MODELING`), the reading
times (`RT_TFD_METRICS`, joined to the area name by "_") and the answers' lengths
(`layout.ALL_LENGTHS`). Also in the table:

    the question's area measurements and reading times
    the area looked at last before each press, as 0/1 columns: each position, the question,
        none (`_nan`), and whether it was the chosen answer (`_selected`)
    where the chosen answer sat: `at_top__selected` .. `at_bottom__selected`
    the sequence statistics, the opening scan, the number of selection presses and the total
        answering time, as in the paper
    six features about the chosen answer (`SELECTED_FEATURES`, below)

Left out: the paper's comparisons of the correct answer with the wrong ones, and the paragraph
features, whose parts are defined by the answer key ("critical" holds the correct answer's
evidence). One way in for the answer key remains: the answers differ in length, and the chosen
answer's length alone predicts correctness a little.

`scripts/build_answer_hidden.py` builds the table and saves it as `features/answer_hidden.csv`.
The feature sets are saved in `configs/feature_sets/answer_hidden/`, and `full_feature_cols`
gives each naming's list of every feature.
"""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

from src.config import columns as Con
from src.config.columns import TRIAL_ID_COLS
from src.config.datasets import FIX_ANSWERS_PATH, KNOW_QA_FIX_ANSWERS_PATH, dataset
from src.features import layout
from src.features.build import build_area_metric_pivot, load_model_input
from src.features.fixations import load_fixations, place_fixations
from src.features.sequences import DERIVED_COLS
from src.features.strategies import build_trial_level_pattern_features

KEYS = list(TRIAL_ID_COLS)
SEP = Con.DERIVED_SEP

# The four positions, in the order `selected_answer_position` counts them (0-3).
POSITIONS: List[str] = list(Con.LOC_CHOICES[1:])

# What follows a measure's name under each naming.
NAMES: Dict[str, List[str]] = {
    "position": POSITIONS,
    "selected": ["selected", "unselected_mean", "selected_contrast",
                 "selected_distance_furthest", "selected_distance_closest"],
    "spread": ["answer_max", "answer_mean", "answer_min"],
}
NAMINGS = tuple(NAMES)

AREA_MEASURES: List[str] = list(Con.AREA_METRIC_COLUMNS_MODELING)
RT_MEASURES: List[str] = list(Con.RT_TFD_METRICS)

# The two "last look" families: the area looked at just before the confirming press, and
# just before the last selection press, by letter in the paper's trial table.
LAST_LOOKS = {
    "last_before_confirm": Con.LAST_LBL_BEFORE_CONFIRM,
    "last_before_select": Con.LAST_LBL_BEFORE_SELECT,
}

# Each dataset's answer-screen fixation report.
FIXATION_REPORTS = {"l1": FIX_ANSWERS_PATH, "knowqa": KNOW_QA_FIX_ANSWERS_PATH}

SEQUENCE_FEATURES: List[str] = [
    "selected_switches", "selected_alt_run", "others_before_selected", "others_after_selected",
]
TIMING_FEATURES: List[str] = ["first_look_to_select_ms", "select_to_confirm_ms"]
SELECTED_FEATURES: List[str] = SEQUENCE_FEATURES + TIMING_FEATURES


# ---------------------------------------------------------------------------
# The table
# ---------------------------------------------------------------------------

def area_columns(table: pd.DataFrame, stem: str, sep: str, areas: List[str]) -> pd.DataFrame:
    """The columns `<stem><sep><area>` of `table` for each of `areas`, renamed to the area
    names. For example the four columns `skip_rate__answer_0(top)` .. `__answer_3(bottom)`,
    as columns named `answer_0(top)` .. `answer_3(bottom)`."""
    names = {f"{stem}{sep}{area}": area for area in areas}
    return table[list(names)].rename(columns=names)


def move_to_positions(by_letter: pd.DataFrame, position_of: pd.DataFrame) -> pd.DataFrame:
    """Values kept by answer letter, moved to screen positions.

    `by_letter` has one column per letter (`answer_A` .. `answer_D`). `position_of` has the
    same rows and columns and says where each letter sat on that trial (`answer_0(top)` ..).
    Returns one column per position, holding the value of the letter that sat there.
    """
    by_position = pd.DataFrame(np.nan, index=by_letter.index, columns=POSITIONS)
    for letter in Con.ANSWER_AREAS:
        for position in POSITIONS:
            here = position_of[letter] == position
            by_position.loc[here, position] = by_letter.loc[here, letter]
    return by_position


def three_namings(values: pd.DataFrame, chosen: pd.Series, stem: str, sep: str) -> Dict[str, pd.Series]:
    """One measure's columns under the three namings.

    `values` has one row per trial and one column per screen position (`POSITIONS`).
    `chosen` is the position of the chosen answer on each trial. Returns, in this order: the
    four positions; the chosen answer, the mean of the other three, the chosen minus that
    mean, and the largest and smallest distance from the chosen answer to another answer;
    the largest, mean and smallest value of the four. A missing value is skipped by the
    means, largest and smallest, as in the paper. All are stored as decimal numbers.
    """
    values = values.astype(float)

    # The chosen answer's value, and the other three answers' values in screen order.
    selected = pd.Series(np.nan, index=values.index)
    others = pd.DataFrame(np.nan, index=values.index, columns=["other_1", "other_2", "other_3"])
    for position in POSITIONS:
        here = chosen == position
        other_positions = [p for p in POSITIONS if p != position]
        selected[here] = values.loc[here, position]
        others.loc[here] = values.loc[here, other_positions].to_numpy()
    distances = others.sub(selected, axis=0).abs()

    out = {}
    for position in POSITIONS:
        out[f"{stem}{sep}{position}"] = values[position]
    out[f"{stem}{sep}selected"] = selected
    out[f"{stem}{sep}unselected_mean"] = others.mean(axis=1)
    out[f"{stem}{sep}selected_contrast"] = selected - others.mean(axis=1)
    out[f"{stem}{sep}selected_distance_furthest"] = distances.max(axis=1)
    out[f"{stem}{sep}selected_distance_closest"] = distances.min(axis=1)
    out[f"{stem}{sep}answer_max"] = values.max(axis=1)
    out[f"{stem}{sep}answer_mean"] = values.mean(axis=1)
    out[f"{stem}{sep}answer_min"] = values.min(axis=1)
    return out


def build_answer_hidden_model_df(
    df: pd.DataFrame,
    dataset_key: str,
    keep_cols=(Con.TEXT_ID_WITH_Q_COLUMN,),
    target_col: str = Con.IS_CORRECT_COLUMN,
    optional_keep_cols=(Con.REGIME_COLUMN, Con.SESSION_ID),
) -> pd.DataFrame:
    """The answer-hidden table of `dataset_key` ("l1" or "knowqa"), one row per trial in the
    order of the paper's table. `df` is the wide word-level frame (`build.load_model_input`).
    `keep_cols`, and `optional_keep_cols` where present (Study 2 has them), are carried
    through, as in `build.build_trial_level_model_df`."""
    # One row per trial, in the order of the paper's table, indexed by participant and trial
    # so that every table below lines up with it.
    trials = df.drop_duplicates(KEYS).set_index(KEYS)

    # Where the chosen answer sat on each trial, and where each answer letter sat.
    chosen = pd.Series(
        [POSITIONS[i] for i in trials[Con.SELECTED_ANSWER_POSITION_COLUMN]], index=trials.index
    )
    answer_words = df[df[Con.AREA_LABEL_COLUMN].isin(Con.ANSWER_AREAS)]
    one_word_per_answer = answer_words.drop_duplicates([*KEYS, Con.AREA_LABEL_COLUMN])
    position_of = one_word_per_answer.pivot(
        index=KEYS, columns=Con.AREA_LABEL_COLUMN, values=Con.AREA_SCREEN_LOCATION
    )
    position_of = position_of.reindex(trials.index)

    cols = {}

    # The area measurements and the answers' lengths in words. The word table holds each
    # area's values on all of its words, so they are read by screen position directly, with
    # the paper's own function.
    by_position = build_area_metric_pivot(df, Con.AREA_SCREEN_LOCATION, [*AREA_MEASURES, Con.N_WORDS])
    by_position = by_position.set_index(KEYS).reindex(trials.index)
    for m in AREA_MEASURES:
        cols[f"{m}{SEP}{Con.QUESTION_AREA}"] = by_position[f"{m}{SEP}{Con.QUESTION_AREA}"]
        cols.update(three_namings(area_columns(by_position, m, SEP, POSITIONS), chosen, m, SEP))

    # The reading times. The paper's trial table keeps them by letter (`RT_normalized_answer_B`),
    # so each value is moved to the position its letter held.
    for m in RT_MEASURES:
        cols[f"{m}_{Con.QUESTION_AREA}"] = trials[f"{m}_{Con.QUESTION_AREA}"]
        by_letter = area_columns(trials, m, "_", Con.ANSWER_AREAS)
        cols.update(three_namings(move_to_positions(by_letter, position_of), chosen, m, "_"))

    # The lengths, as `layout.py` defines them: in words and in log2 words, each also relative
    # to the mean of the four answers on the trial. A relative length always averages 0 over
    # the four, so it has no average column.
    n_words = area_columns(by_position, Con.N_WORDS, SEP, POSITIONS).astype(float)
    log2_words = np.log2(n_words)
    lengths = {
        Con.N_WORDS: n_words,
        Con.N_WORDS_REL: n_words.sub(n_words.mean(axis=1), axis=0),
        Con.LOG2_WORDS: log2_words,
        Con.LOG2_WORDS_REL: log2_words.sub(log2_words.mean(axis=1), axis=0),
    }
    for stem, values in lengths.items():
        cols.update(three_namings(values, chosen, stem, SEP))
    del cols[f"{Con.N_WORDS_REL}{SEP}answer_mean"]
    del cols[f"{Con.LOG2_WORDS_REL}{SEP}answer_mean"]

    # Where the chosen answer sat, as 0/1 columns: `at_top__selected` .. `at_bottom__selected`.
    for position, short_name in zip(POSITIONS, Con.POSITIONS):
        cols[f"{layout.AT[short_name]}{SEP}{Con.SELECTED_SUFFIX}"] = (chosen == position).astype(int)

    # The area looked at last before each press: an answer letter, the question, or none.
    # Each letter is replaced by the position it held; then each area gets a 0/1 column, and
    # one more says whether it was the chosen answer.
    for prefix, label_col in LAST_LOOKS.items():
        looked = trials[label_col].copy()
        for letter in Con.ANSWER_AREAS:
            here = trials[label_col] == letter
            looked[here] = position_of.loc[here, letter]
        for area in Con.LOC_CHOICES:
            cols[f"{prefix}_{area}"] = (looked == area).astype(int)
        cols[f"{prefix}_nan"] = looked.isna().astype(int)
        cols[f"{prefix}_{Con.SELECTED_SUFFIX}"] = (looked == chosen).astype(int)

    # The columns taken from the paper's trial table as they are.
    keep = list(keep_cols)
    for col in optional_keep_cols:
        if col in trials.columns:
            keep.append(col)
    as_in_paper = trials[[
        *keep, target_col, *DERIVED_COLS, Con.NUM_OF_SELECTS,
        Con.CONFIRM_FINAL_ANSWER_RT, Con.TOTAL_ANSWERING_RT_NORMALIZED,
    ]]
    as_in_paper = as_in_paper.rename(columns={Con.CONFIRM_FINAL_ANSWER_RT: Con.TOTAL_ANSWERING_RT})

    out = pd.concat([as_in_paper, pd.DataFrame(cols)], axis=1).reset_index()
    out = out.merge(build_trial_level_pattern_features(df, kind="location", window_len=4), on=KEYS, how="left")
    out = out.merge(build_selected_features(df, dataset_key), on=KEYS, how="left")
    return out


# ---------------------------------------------------------------------------
# Six features about the chosen answer
# ---------------------------------------------------------------------------
#
# From the merged sequence of areas visited (`simpl_fix_by_loc`, one entry per visit):
#
#   selected_switches        moves straight between the chosen answer and another answer
#   selected_alt_run         the longest stretch going back and forth between the chosen
#                            answer and one other answer (`longest_alt_answer_run`, limited to
#                            runs that include the chosen answer); the question breaks it
#   others_before_selected   how many other answers were visited before the chosen one was
#                            first reached (0-3)
#   others_after_selected    how many other answers were visited after that (0-3)
#
# From the press times (`button_clicks_data.csv`) and the fixation report, which share one
# clock:
#
#   first_look_to_select_ms  from the start of the first fixation on the chosen answer to the
#                            last selection press; negative if it was selected before it was
#                            looked at
#   select_to_confirm_ms     from the last selection press to the last confirming press
#
# A fixation counts on the word it landed on, else the nearest word (`place_fixations`), so
# the first look is taken from the fixation report: the word table's own first-fixation times
# count only fixations that landed on a word. Study 2 logs most confirms twice, 1 ms apart;
# the latest is the one `CONFIRM_FINAL_ANSWER_RT` measures.
#
# Left missing: the two "others" counts and `first_look_to_select_ms` on a trial where the
# chosen answer was never looked at, and both times on a trial with no selection press.

def sequence_features(seq: List[str], chosen: str) -> Dict[str, float]:
    """The four sequence features of one trial. `seq` is the trial's merged sequence of areas
    visited (`question`, `answer_0(top)` ..), one entry per visit; `chosen` is the position
    of the chosen answer."""
    other_answers = [p for p in POSITIONS if p != chosen]

    # Go through the moves from one visit to the next. A move between the chosen answer and
    # another answer is a switch, recorded by the other answer it involves; any other move
    # is recorded as None.
    switch_partners = []
    for i in range(len(seq) - 1):
        here, next_area = seq[i], seq[i + 1]
        if here == chosen and next_area in other_answers:
            switch_partners.append(next_area)
        elif next_area == chosen and here in other_answers:
            switch_partners.append(here)
        else:
            switch_partners.append(None)
    n_switches = len([p for p in switch_partners if p is not None])

    # The longest back-and-forth: switches one after another, all with the same other answer.
    # Its length counts the visits in it, so a single switch is 2. A trial that reached the
    # chosen answer but never switched has 1, and one that never reached it has 0.
    longest = 1 if chosen in seq else 0
    current = 0
    previous = None
    for partner in switch_partners:
        if partner is not None:
            if partner == previous:
                current = current + 1
            else:
                current = 2
            longest = max(longest, current)
        previous = partner

    # How many of the other answers were visited before the chosen answer was first reached,
    # and how many after that.
    if chosen in seq:
        first_visit = seq.index(chosen)
        before = len([p for p in other_answers if p in seq[:first_visit]])
        after = len([p for p in other_answers if p in seq[first_visit + 1:]])
    else:
        before = np.nan
        after = np.nan

    return {
        "selected_switches": n_switches,
        "selected_alt_run": longest,
        "others_before_selected": before,
        "others_after_selected": after,
    }


def latest_time(times_text) -> float:
    """The latest of a trial's press times. The press table saves them as a list written as
    text, such as "[15204, 18311]". Missing when the trial has no such press."""
    if not isinstance(times_text, str):
        return np.nan
    times = ast.literal_eval(times_text)
    if len(times) == 0:
        return np.nan
    return max(times)


def build_selected_features(df: pd.DataFrame, dataset_key: str) -> pd.DataFrame:
    """`SELECTED_FEATURES` for every trial of `df`, the wide word-level frame of
    `dataset_key`. Reads the dataset's press table and answer-screen fixation report."""
    trials = df.drop_duplicates(KEYS).reset_index(drop=True)
    chosen = [POSITIONS[i] for i in trials[Con.SELECTED_ANSWER_POSITION_COLUMN]]

    # The four sequence features, trial by trial. The sequence is saved as text.
    rows = []
    for seq_text, chosen_position in zip(trials[Con.SIMPLIFIED_FIX_SEQ_BY_LOCATION], chosen):
        rows.append(sequence_features(ast.literal_eval(seq_text), chosen_position))
    out = pd.concat([trials[KEYS], pd.DataFrame(rows)], axis=1)

    # The latest selection press and the latest confirming press of each trial.
    presses = pd.read_csv(
        dataset(dataset_key).button_clicks,
        usecols=[*KEYS, Con.SELECT_ANS_TIMESTAMPS, Con.CONFIRM_TIMESTAMPS],
        dtype={Con.PARTICIPANT_ID: str},
    )
    presses["last_select"] = presses[Con.SELECT_ANS_TIMESTAMPS].map(latest_time)
    presses["last_confirm"] = presses[Con.CONFIRM_TIMESTAMPS].map(latest_time)

    # The first look at the chosen answer: the earliest start of a fixation placed on it.
    fixations = load_fixations(
        FIXATION_REPORTS[dataset_key],
        [Con.CURRENT_FIX_START, Con.CURRENT_FIX_INTEREST_AREA_ID, Con.NEAREST_IA],
    )
    placed = place_fixations(fixations, df, [Con.AREA_SCREEN_LOCATION], label="first look")
    chosen_area = trials[KEYS].copy()
    chosen_area[Con.AREA_SCREEN_LOCATION] = chosen
    on_chosen = placed.merge(chosen_area, on=[*KEYS, Con.AREA_SCREEN_LOCATION])
    first_look = on_chosen.groupby(KEYS, as_index=False)[Con.CURRENT_FIX_START].min()
    first_look = first_look.rename(columns={Con.CURRENT_FIX_START: "first_look"})

    # Both times, in the order of `trials`.
    times = trials[KEYS].merge(presses[[*KEYS, "last_select", "last_confirm"]], on=KEYS, how="left")
    times = times.merge(first_look, on=KEYS, how="left")
    out["first_look_to_select_ms"] = times["last_select"] - times["first_look"]
    out["select_to_confirm_ms"] = times["last_confirm"] - times["last_select"]

    n_never_looked = out["others_before_selected"].isna().sum()
    n_no_select = times["last_select"].isna().sum()
    print(f"{dataset_key}: chosen answer never looked at on {n_never_looked} trials; "
          f"no selection press on {n_no_select}")
    return out


# ---------------------------------------------------------------------------
# Saving and loading, and the list of every feature
# ---------------------------------------------------------------------------

def answer_hidden_path(dataset_key: str) -> Path:
    """Where the table of `dataset_key` is saved: beside the paper's `model_ready.csv`."""
    return dataset(dataset_key).features / "answer_hidden.csv"


def save_answer_hidden(dataset_key: str, path: Path | None = None) -> pd.DataFrame:
    """Build the table of `dataset_key` and save it (to `answer_hidden_path` by default)."""
    table = build_answer_hidden_model_df(load_model_input(dataset(dataset_key)), dataset_key)
    path = Path(path or answer_hidden_path(dataset_key))
    table.to_csv(path, index=False)
    print(f"Saved {len(table)} trials x {len(table.columns)} columns to {path}")
    return table


def load_answer_hidden(dataset_key: str, path: Path | None = None) -> pd.DataFrame:
    """The saved table. `participant_id` is read as text, as in `build.load_model_ready`,
    and every number exactly as it was written ("round_trip")."""
    return pd.read_csv(
        Path(path or answer_hidden_path(dataset_key)),
        dtype={Con.PARTICIPANT_ID: str},
        float_precision="round_trip",
    )


def full_feature_cols(by: str) -> List[str]:
    """Every feature under naming `by`, as `modeling/feature_sets.py::get_full_feature_cols`
    lists the paper's: the area measurements, the sequence statistics, the number of
    selection presses, the last looks, the reading times (each with the question's) and the
    total answering time. Left out, as there: the opening scan and the layout. Also left out,
    the six features about the chosen answer, which the paper's table does not have.

    And left out, the columns that others fix exactly. The last-look columns add up to 1, so
    bottom is left out as the reference, and "none" too. The shares of looking time add up to 1
    over the question and the answers, so one share is left out: the bottom position's, the
    unselected mean's and the selected contrast's, or the average's.
    """
    names = NAMES[by]
    last_looks = {"position": POSITIONS[:-1], "selected": [Con.SELECTED_SUFFIX], "spread": []}[by]
    no_share = {"position": POSITIONS[-1:], "selected": names[1:3], "spread": ["answer_mean"]}[by]
    q = Con.QUESTION_AREA
    cols = [f"{m}{SEP}{a}" for m in AREA_MEASURES for a in (q, *names)
            if not (m == Con.AREA_DWELL_PROPORTION and a in no_share)]
    cols += [*DERIVED_COLS, Con.NUM_OF_SELECTS]
    cols += [f"{p}_{a}" for p in LAST_LOOKS for a in (*last_looks, q)]
    cols += [f"{m}_{a}" for m in RT_MEASURES for a in (q, *names)]
    return cols + [Con.TOTAL_ANSWERING_RT, Con.TOTAL_ANSWERING_RT_NORMALIZED]
