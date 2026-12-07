# answer_loc_data.py

from typing import Sequence, Tuple
import numpy as np
import pandas as pd

from src.config import columns as Con
from src.features.build import build_area_metric_pivot


def build_trial_level_location_table(
    df: pd.DataFrame,
    group_cols: Sequence[str] = (Con.PARTICIPANT_ID, Con.TRIAL_ID),
    last_loc_col: str = Con.LAST_VISITED_LOCATION,
    target_col: str = Con.SELECTED_ANSWER_POSITION_COLUMN,
) -> pd.DataFrame:
    cols = list(group_cols) + [last_loc_col, target_col]
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise KeyError(f"Missing required columns for trial table: {missing}")

    trial_df = df[cols].drop_duplicates()
    # A trial with no answer looked at has no last location, so it cannot be
    # scored here. Say how many trials that leaves out.
    n_before = len(trial_df)
    trial_df = trial_df.dropna(subset=[last_loc_col, target_col]).reset_index(drop=True)
    print(
        f"answer location: {n_before - len(trial_df):,} of {n_before:,} trial(s) "
        f"left out for a missing {last_loc_col} or {target_col}"
    )
    return trial_df


def build_trial_level_with_area_metrics(
    df: pd.DataFrame,
    group_cols: Sequence[str] = (Con.PARTICIPANT_ID, Con.TRIAL_ID),
    area_col: str = Con.AREA_LABEL_COLUMN,
    metric_cols: Sequence[str] = Con.AREA_METRIC_COLUMNS_MODELING,
    last_loc_col: str = Con.LAST_VISITED_LOCATION,
    target_col: str = Con.SELECTED_ANSWER_POSITION_COLUMN,
) -> pd.DataFrame:
    """
    Trial-level table + area metrics, for location prediction.
    """
    trial_core = build_trial_level_location_table(
        df=df,
        group_cols=group_cols,
        last_loc_col=last_loc_col,
        target_col=target_col,
    )

    metrics_pivot = build_area_metric_pivot(
        df=df,
        group_cols=group_cols,
        area_col=area_col,
        metric_cols=metric_cols,
    )

    trial_df = trial_core.merge(metrics_pivot, on=list(group_cols), how="left")
    return trial_df
