"""Which area the participant looked at last -- three versions.

    last_lbl_before_select        the area looked at just before the final
                                  selection press
    last_lbl_before_confirm       the area looked at just before the
                                  confirming press
    last_answer_area_visited_lbl  the last ANSWER looked at in the trial
                                  (ignoring the question)

The first two take the press times from the button-press table
(`button_clicks_data.csv`, see `ingest/clicks.py`) and the fixations from the
fixation report, placed on words by `fixations.place_fixations`. The third uses
no button times: it is the last answer in the trial's fixation sequence, which
places fixations by the same rule. So the three agree on where each fixation
was; they differ only in which fixation they look at.
"""

import sys

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import ast
import pandas as pd

from src.config import columns as C
from src.config.datasets import BUTTON_CLICKS_PATH
from src.features.fixations import place_fixations


def compute_last_area_labels(
    ia_df: pd.DataFrame,
    fixations: pd.DataFrame,
    trial_level_path: Path = BUTTON_CLICKS_PATH,
    verbose: bool = True,
) -> pd.DataFrame:
    """The word and area looked at just before the last selection press, and
    just before the confirming press. This is what the pipeline uses.

    The press times come from the button-press table at `trial_level_path`.
    `fixations` is the answer screen's fixation table
    (`fixations.load_fixations`); each fixation is placed on a word with
    `fixations.place_fixations`. For each press, the fixation is the last one
    that started at or before it. The area is missing if the trial has no such
    press, no fixation before it, or only a fixation that could not be placed
    on a word.

    Returns one row per trial that is both in `ia_df` and in the press table
    (which also holds practice and excluded trials), in the press table's
    order, with the word and the area for each press (`C.LAST_IA_BEFORE_SELECT`,
    `C.AREA_LABEL_BEFORE_SELECT`, `C.LAST_IA_BEFORE_CONFIRM`,
    `C.AREA_LABEL_BEFORE_CONFIRM`).
    """
    keys = [C.PARTICIPANT_ID, C.TRIAL_ID]
    if verbose:
        print("Finding the fixation before each button press...")

    presses = pd.read_csv(
        trial_level_path, usecols=keys + [C.SELECT_ANS_TIMESTAMPS, C.CONFIRM_TIMESTAMPS]
    )
    out = presses[keys].merge(ia_df[keys].drop_duplicates(), on=keys, how="inner")

    placed = place_fixations(
        fixations, ia_df, [C.AREA_LABEL_COLUMN], label="last look", verbose=verbose
    )
    placed = placed[keys + [C.CURRENT_FIX_START, C.INTEREST_AREA_ID, C.AREA_LABEL_COLUMN]]
    placed = placed.rename(columns={C.CURRENT_FIX_START: "_time"})
    placed["_time"] = placed["_time"].astype("float64")
    placed = placed.sort_values("_time", kind="mergesort")

    for press_col, ia_col, area_col in (
        (C.SELECT_ANS_TIMESTAMPS, C.LAST_IA_BEFORE_SELECT, C.AREA_LABEL_BEFORE_SELECT),
        (C.CONFIRM_TIMESTAMPS, C.LAST_IA_BEFORE_CONFIRM, C.AREA_LABEL_BEFORE_CONFIRM),
    ):
        # The trial's last press of this kind. The press table stores each
        # trial's press times as a text list, e.g. "[45120, 47380]".
        last_press = presses[keys].copy()
        last_press["_time"] = presses[press_col].map(
            lambda s: max(ast.literal_eval(s), default=None) if isinstance(s, str) else None
        ).astype("float64")
        last_press = last_press.dropna(subset=["_time"]).sort_values("_time", kind="mergesort")

        found = pd.merge_asof(
            last_press, placed, on="_time", by=keys, direction="backward"
        ).rename(columns={C.INTEREST_AREA_ID: ia_col, C.AREA_LABEL_COLUMN: area_col})
        out = out.merge(found[keys + [ia_col, area_col]], on=keys, how="left")
        out[ia_col] = out[ia_col].astype("Int64")

    return out[
        keys
        + [
            C.LAST_IA_BEFORE_SELECT,
            C.AREA_LABEL_BEFORE_SELECT,
            C.LAST_IA_BEFORE_CONFIRM,
            C.AREA_LABEL_BEFORE_CONFIRM,
        ]
    ]


# ---------------------------------------------------------------------------
# Registry entry: the last answer looked at, from the fixation sequence
# ---------------------------------------------------------------------------


def create_last_area_and_location_visited(df: pd.DataFrame) -> pd.DataFrame:
    """The last ANSWER looked at in each trial, by meaning and by place.

    Read from the end of the trial's fixation sequences, `fix_by_label` and
    `fix_by_loc` (`sequences.create_fixation_sequence_tags`). So a fixation
    counts where `fixations.place_fixations` puts it: on the word it landed on,
    else on the nearest word. The question is skipped, so if the very last look
    was at the question, this is the last answer before it.

    Both columns are missing on a trial with no fixation placed on any answer.
    The number of such trials is printed.
    """
    keys = [C.TRIAL_ID, C.PARTICIPANT_ID]
    trials = df.drop_duplicates(subset=keys)

    rows = []
    for key, labels, locs in zip(
        trials[keys].itertuples(index=False, name=None),
        trials[C.FIX_SEQUENCE_BY_LABEL],
        trials[C.FIX_SEQUENCE_BY_LOCATION],
    ):
        # The two sequences have one entry per run of fixations on one word, in
        # the same order, so entry i of one is entry i of the other.
        assert len(labels) == len(locs), (
            f"{key}: fix_by_label has {len(labels)} entries, fix_by_loc {len(locs)}"
        )
        answer_entries = [i for i, lab in enumerate(labels) if lab in C.ANSWER_AREAS]
        if answer_entries:
            i = answer_entries[-1]
            rows.append((*key, labels[i], locs[i]))
        else:
            rows.append((*key, None, None))

    out = pd.DataFrame(
        rows, columns=keys + [C.LAST_VISITED_LABEL, C.LAST_VISITED_LOCATION]
    )
    n_none = int(out[C.LAST_VISITED_LABEL].isna().sum())
    print(
        f"  last answer looked at: {n_none:,} of {len(out):,} trial(s) have no "
        f"fixation on any answer; both columns left empty there"
    )
    return out
