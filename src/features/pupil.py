"""Pupil size: convert to millimetres, and z-score against the trial's own
average.

The tracker reports pupil size as an area in its own units. This converts it to
a diameter in mm, then expresses it as a z-score: how many standard deviations
above or below the trial's own average it is.

The average and SD (the "baseline") come from all of the trial's fixations on
one screen, including fixations on the question and outside every area. So a
z-score says how the pupil on one part of the screen compared with the rest of
the same trial. Nothing outside the trial goes into it: not the person's other
trials, and so never a held-out trial. The answer screen and the paragraph
screen each get their own baseline, because they differ in brightness and in
task.

A trial with fewer than two pupil readings on a screen (none at all included),
or with readings that are all equal, has no usable SD. Its z-scores on that
screen are left empty (NaN), and the build prints how many such trials there
are.
"""

import sys

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd

from src.config import columns as C
from src.features import area_metrics as am

# A trial is one participant x TRIAL_INDEX; the baseline is joined on both.
TRIAL_KEYS = list(C.TRIAL_ID_COLS)


def scale_pupil_area_to_mm(
    pupil_area: pd.Series,
    artificial_pupil_width_mm: float = 3.5,
    avg_pupil_area: float = 1804.0,
) -> pd.Series:
    """Convert the tracker's pupil area (its own units) to a diameter in mm.

        diameter_mm = artificial_pupil_width_mm * sqrt(area / avg_pupil_area)

    That is: an artificial pupil 3.5 mm wide reads as an area of 1804, and
    diameter grows with the square root of area. "." (no reading) becomes NaN.
    """
    pupil_area = pupil_area.replace(".", np.nan).astype(float)
    scaling_factor = artificial_pupil_width_mm / np.sqrt(avg_pupil_area)
    return scaling_factor * np.sqrt(pupil_area)


def compute_trial_pupil_stats(fixations: pd.DataFrame) -> pd.DataFrame:
    """Each trial's average and SD of pupil size (in mm), over its fixations on
    one screen.

    `fixations` is that screen's fixation report (one row per fixation), with
    its ids given the word table's types (`fixations.match_key_types`), so the
    result can be joined to the word table. A fixation with no pupil reading is
    left out of the average and SD.

    Returns one row per trial: the trial's ids, `pupil_n` (how many readings),
    `pupil_mean` and `pupil_sd`. `pupil_sd` is NaN with fewer than two readings.
    """
    pupil_mm = scale_pupil_area_to_mm(fixations[C.CURRENT_FIX_PUPIL_SIZE])
    return (
        fixations[TRIAL_KEYS]
        .assign(pupil_mm=pupil_mm.values)
        .groupby(TRIAL_KEYS)["pupil_mm"]
        .agg(pupil_n="count", pupil_mean="mean", pupil_sd="std")
        .reset_index()
    )


def report_trials_without_sd(
    df: pd.DataFrame,
    stats: pd.DataFrame,
    screen_label: str,
) -> int:
    """Print how many of the trials in `df` have no usable pupil SD on this
    screen, so that their pupil z-scores are empty. Returns that number."""
    trials = df[TRIAL_KEYS].drop_duplicates().merge(stats, on=TRIAL_KEYS, how="left")
    no_sd = int((trials["pupil_sd"].isna() | (trials["pupil_sd"] <= 0)).sum())
    print(
        f"  pupil baseline, {screen_label}: one per trial. {no_sd} of "
        f"{len(trials):,} trials have no usable SD (fewer than two pupil "
        f"readings, or all equal), so their pupil z-scores are left empty."
    )
    return no_sd


def zscore_pupil_by_trial(
    df: pd.DataFrame,
    pupil_col: str,
    stats: pd.DataFrame,
    out_col: str = None,
) -> pd.DataFrame:
    """Z-score one pupil column against each trial's baseline.

        pupil_z = (pupil - trial's average) / trial's SD

    `stats` is the baseline table from `compute_trial_pupil_stats`, for the
    same screen as `df`. A trial whose SD is missing or zero gets NaN. So does a
    trial with no fixation on the screen at all: it has no row in `stats`, and
    no pupil value in `df` either.

    Stops with an error if a trial has pupil values in `df` but no row in
    `stats`: the word table saw fixations that the fixation report does not
    have, so the two do not match, and those values would otherwise quietly
    come out empty.
    """
    if out_col is None:
        out_col = f"{pupil_col}_z"

    read = df.loc[df[pupil_col].notna(), TRIAL_KEYS].drop_duplicates()
    unmatched = read.merge(
        stats[TRIAL_KEYS], on=TRIAL_KEYS, how="left", indicator=True
    ).query("_merge == 'left_only'")[TRIAL_KEYS]
    if len(unmatched):
        raise ValueError(
            f"{len(unmatched)} trial(s) have `{pupil_col}` values in the word "
            f"table but no fixation in this screen's fixation report: "
            f"{unmatched.head(10).to_dict('records')}. The report and the word "
            "table do not match. Do not z-score without a baseline."
        )

    out = df.merge(
        stats[TRIAL_KEYS + ["pupil_mean", "pupil_sd"]],
        on=TRIAL_KEYS, how="left", validate="many_to_one",
    )
    usable_sd = out["pupil_sd"].where(out["pupil_sd"] > 0)
    out[out_col] = (out[pupil_col] - out["pupil_mean"]) / usable_sd
    return out.drop(columns=["pupil_mean", "pupil_sd"])

# ---------------------------------------------------------------------------
# Preparing a screen's pupil columns, and the registry entries
# ---------------------------------------------------------------------------


def prepare_screen_pupil(
    df: pd.DataFrame,
    pupil_stats: pd.DataFrame,
    pupil_cols=None,
    screen_label: str = "paragraph screen",
) -> pd.DataFrame:
    """Turn a screen's word columns into numbers, then convert the pupil
    columns to mm and z-score them.

    `pupil_stats` must be this screen's own per-trial baseline, from this
    screen's fixations (`compute_trial_pupil_stats`). Used for the paragraph
    screen.
    """
    from src.config.screens import PUPIL_RAW_COLS
    from src.features import area_metrics as _am

    cols = PUPIL_RAW_COLS if pupil_cols is None else pupil_cols
    out = _am.coerce_ia_columns(df, pupil=True)
    report_trials_without_sd(out, pupil_stats, screen_label)
    for col in cols:
        out[col] = scale_pupil_area_to_mm(out[col])
        out = zscore_pupil_by_trial(
            df=out,
            pupil_col=col,
            stats=pupil_stats,
            out_col=f"{col}_z",
        )
    return out

def add_zscored_pupil_columns(
    df: pd.DataFrame,
    pupil_stats=None,
) -> pd.DataFrame:
    """Answer screen: convert the per-word pupil columns to mm and add `_z`
    versions.

    The mm values replace the raw ones in the same columns. `pupil_stats` is
    required: this dataset's per-trial answer-screen baseline, which
    `ingest/build.py::main` works out from the fixation report and passes in.
    """
    if pupil_stats is None:
        raise ValueError(
            "add_zscored_pupil_columns needs `pupil_stats`: the per-trial "
            "baseline from THIS dataset's answer-screen fixations. main() passes "
            "it in; a direct caller must make it with compute_trial_pupil_stats."
        )
    out = df.copy()
    out = out.reset_index()
    report_trials_without_sd(out, pupil_stats, "answer screen")

    pupil_cols = [
        C.IA_MAX_FIX_PUPIL_SIZE,
        C.IA_MIN_FIX_PUPIL_SIZE,
        C.IA_AVERAGE_FIX_PUPIL_SIZE,
    ]

    for col in pupil_cols:
        out[col] = scale_pupil_area_to_mm(out[col])

        out = zscore_pupil_by_trial(
            df=out,
            pupil_col=col,
            stats=pupil_stats,
            out_col=f"{col}_z",
        )

    return out


def create_mean_pupil_size_metrics(df: pd.DataFrame) -> pd.DataFrame:
    """Average pupil size per answer-screen area, in mm and z-scored.

    The pupil columns are turned into numbers on a copy, so the caller's frame
    is not changed. See `area_metrics.mean_pupil_size`.
    """
    df_local = df.copy()

    mm_cols = [
        C.IA_MAX_FIX_PUPIL_SIZE,
        C.IA_MIN_FIX_PUPIL_SIZE,
        C.IA_AVERAGE_FIX_PUPIL_SIZE,
    ]
    for col in mm_cols + [f"{c}_z" for c in mm_cols]:
        if col in df_local.columns:
            df_local[col] = pd.to_numeric(df_local[col], errors="coerce")

    return am.mean_pupil_size(
        df_local, C.AREA_LABEL_COLUMN, include_raw=True, include_z=True
    )


def create_first_encounter_pupil_size(df: pd.DataFrame) -> pd.DataFrame:
    """Pupil size on each answer-screen area's first word, by position, that
    was looked at -- in mm and z-scored.

    Not necessarily the first word looked at in time; see
    `area_metrics.first_encounter_pupil_size`.
    """
    df_local = df.copy()

    mm_col = C.IA_AVERAGE_FIX_PUPIL_SIZE
    z_col = f"{mm_col}_z"
    df_local[mm_col] = pd.to_numeric(df_local[mm_col], errors="coerce")
    df_local[z_col] = pd.to_numeric(df_local[z_col], errors="coerce")

    return am.first_encounter_pupil_size(
        df_local, C.AREA_LABEL_COLUMN, include_raw=True, include_z=True
    )
