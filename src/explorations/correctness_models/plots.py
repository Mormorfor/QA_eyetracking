"""The figure only this exploration has: the curved logistic regression's curves.

The other figures are the paper's own (`analyses/correctness_prediction/plots/`), drawn by the
notebook with `save=False`, so nothing from here lands in the paper's report folders.
"""

from __future__ import annotations

from typing import Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.lib.plotting.output import save_output
from src.modeling.provenance import model_folder

ANALYSIS = "explorations/correctness_models"
CURVE_COLOR = "#4C72B0"
ZERO_COLOR = "#888888"


def plot_feature_curves(
    curves: pd.DataFrame,
    *,
    features: Optional[Sequence[str]] = None,
    ncols: int = 4,
    title: Optional[str] = None,
    save: Optional[bool] = None,
    to_paper=None,
    close: Optional[bool] = None,
    **facets,
) -> Tuple[plt.Figure, pd.DataFrame]:
    """One small panel per feature: its effect on the log-odds of a correct answer, by value.

    `curves` is `SplineLogRegModel.feature_curves()`. `features` picks the panels and their
    order; by default every feature, in the table's order. All panels share one y-axis, so
    their heights can be compared. A feature that entered as a straight line is drawn dashed.

    Saved with the plotted rows, in the model's folder, as `feature_curves`. Returns the
    figure and the plotted rows.
    """
    features = list(dict.fromkeys(curves["feature"])) if features is None else list(features)
    plotted = curves[curves["feature"].isin(features)]
    nrows = int(np.ceil(len(features) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.2 * ncols, 2.4 * nrows), sharey=True, squeeze=False)

    for ax, feature in zip(axes.flat, features):
        rows = plotted[plotted["feature"] == feature]
        line = "--" if rows["shape"].iloc[0] == "line" else "-"
        ax.plot(rows["value"], rows["effect"], line, color=CURVE_COLOR, lw=1.8)
        ax.axhline(0, color=ZERO_COLOR, lw=0.8)
        ax.set_title(feature.replace("__", "\n__"), fontsize=8.5)
        ax.tick_params(labelsize=7.5)
        ax.grid(alpha=0.3)
    for ax in axes.flat[len(features):]:
        ax.axis("off")
    for ax in axes[:, 0]:
        ax.set_ylabel("log-odds of correct,\nagainst the median", fontsize=8)

    fig.suptitle(title or "Each feature's effect, between its 1st and 99th percentiles", fontsize=11)
    fig.tight_layout()

    save_output(
        fig,
        analysis=ANALYSIS,
        plot="feature_curves",
        tables={"curves": plotted},
        save=save,
        to_paper=to_paper,
        close=close,
        subdir=model_folder(plotted, facets.pop("subdir", None)),
        **facets,
    )
    return fig, plotted
