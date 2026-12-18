"""Every table and figure of this exploration, for both studies, saved.

    python -m src.explorations.selected_gaze_gap_urgolites_2018.run

Run from the repo root. Under a minute once `explorations/drift_diffusion/data.py` has saved its
placed fixations. Without them it reads Study 1's fixation report (1.8 GB) first, which takes longer.
"""

from __future__ import annotations

from typing import Dict, Optional

import pandas as pd

from src.explorations.selected_gaze_gap_urgolites_2018 import adjusted, effect, plots
from src.explorations.selected_gaze_gap_urgolites_2018.data import STUDY_NAMES, load


def compute(dataset_key: str, *, verbose: bool = True) -> Dict[str, pd.DataFrame]:
    """Every table for one study. The per-trial table comes back too, as `trials`."""
    data = load(dataset_key, verbose=verbose)
    trials = data["trials"]
    people, correlations = adjusted.across_people(trials, dataset_key)
    t = {
        "trials": trials,
        "paper": effect.paper_table(),
        "description": effect.description_table(trials, dataset_key),
        "effect": effect.effect_table(trials, dataset_key),
        "windows": effect.window_table(data["windows"], dataset_key),
        "correct_answer": effect.correct_answer_table(trials, dataset_key),
        "adjusted": adjusted.adjusted_table(trials, dataset_key),
        "time_bins": adjusted.time_bin_table(trials, dataset_key),
        "matched_time": adjusted.matched_time_table(trials, dataset_key),
        "people": people,
        "correlations": correlations,
    }
    if dataset_key == "knowqa":
        t["confidence_levels"] = adjusted.confidence_level_table(trials)
        t["confidence_slopes"] = adjusted.confidence_slope_table(trials, dataset_key)
    return t


def figures(by_study: Dict[str, Dict[str, pd.DataFrame]], *, save: Optional[bool] = True) -> None:
    """Every figure."""
    plots.plot_effect(by_study, save=save, close=True)
    for key, t in by_study.items():
        plots.plot_windows(t, key, save=save, close=True)
    plots.plot_time(by_study, save=save, close=True)
    plots.plot_adjusted(by_study, save=save, close=True)
    plots.plot_confidence(by_study["knowqa"], save=save, close=True)
    plots.plot_across_people(by_study, save=save, close=True)
    plots.plot_correct_answer(by_study, save=save, close=True)


def run(*, save: Optional[bool] = True) -> Dict[str, Dict[str, pd.DataFrame]]:
    """Every table and figure for both studies."""
    by_study = {key: compute(key) for key in STUDY_NAMES}
    figures(by_study, save=save)
    return by_study


if __name__ == "__main__":
    run()
