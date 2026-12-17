"""A logistic regression with a curve, not a straight line, for each feature.

The logistic regression gives each feature one number: a feature's effect on the log-odds of
a correct answer grows evenly with the feature. Here each feature gets a smooth curve instead
(a spline: short polynomial pieces joined smoothly), and the curves are still added up. So
the model can show an effect that levels off or starts only past some value, and it can still
be read one feature at a time, by its curve. This kind of model is often called a GAM
(generalised additive model). What it cannot show is an interaction: how one feature's effect
depends on another.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import ClassVar, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import SplineTransformer

from src.modeling.models.logreg_model import TrialLevelLogRegModel
from src.modeling.provenance import MODEL_FAMILY_COL

# The training percentiles a curve is drawn and measured between. Outside them the data are
# too thin for the curve to mean much.
CURVE_RANGE = (0.01, 0.99)


@dataclass
class SplineLogRegModel:
    """Logistic regression on spline curves of the features, one row per trial.

    **The same as the logistic regression:** the features are prepared by its own code
    (`TrialLevelLogRegModel._prepare_X`, on an instance held in `prep_`): every NaN filled
    with `fill_value` and counted, then standardised. Then the same regression: sklearn's L2
    penalty with `C` = 1, `class_weight="balanced"`, and a trial predicted correct when its
    probability is above 0.5.

    **The curves.** Each feature becomes a cubic spline with `n_knots` knots at its training
    quantiles (the minimum, quartiles and maximum for 5 knots), so the pieces are shorter
    where the data are dense. The penalty acts on the spline's coefficients. Two rules,
    both fixed:

    * a feature whose knots would not all differ (a 0/1 feature, or a count with a few
      values) enters as a straight line, as in the logistic regression. `linear_features_`
      lists them;
    * beyond the training range a curve goes on as a straight line, with the slope it has at
      the edge. That is an assumption about values the model never saw, so every call
      counts the cells outside the training range, per feature (`extrapolated_counts_`).
    """

    family: ClassVar[str] = "gam"

    name: str = "spline_logreg"
    n_knots: int = 5
    degree: int = 3
    C: float = 1.0
    class_weight: str = "balanced"
    # Put in place of EVERY NaN in the feature matrix, as in the logistic regression.
    fill_value: float = 0.0
    max_iter: int = 100000

    model: LogisticRegression = field(default=None, init=False)
    prep_: Optional[TrialLevelLogRegModel] = field(default=None, init=False)
    splines_: Dict[str, SplineTransformer] = field(default_factory=dict, init=False)
    linear_features_: List[str] = field(default_factory=list, init=False)
    # Which coefficients belong to which feature: a slice of `model.coef_[0]` per feature.
    blocks_: Dict[str, slice] = field(default_factory=dict, init=False)
    # Training quantiles of each feature (standardised), and its range.
    quantiles_: Optional[pd.DataFrame] = field(default=None, init=False)
    extrapolated_counts_: Optional[pd.Series] = field(default=None, init=False)

    @property
    def feature_cols_(self) -> List[str]:
        return [] if self.prep_ is None else list(self.prep_.feature_cols_)

    @property
    def imputed_counts_(self) -> Optional[pd.Series]:
        return None if self.prep_ is None else self.prep_.imputed_counts_

    def _design(self, X: pd.DataFrame) -> np.ndarray:
        """The regression's columns: each feature's spline values, or the feature itself."""
        low, high = self.quantiles_.loc[0.0], self.quantiles_.loc[1.0]
        outside = (X.lt(low) | X.gt(high))[list(self.splines_)].sum()
        self.extrapolated_counts_ = outside[outside > 0].sort_values(ascending=False)
        return np.hstack([
            self.splines_[c].transform(X[[c]]) if c in self.splines_ else X[[c]].to_numpy()
            for c in X.columns
        ])

    def fit(self, train_df: pd.DataFrame, target_col: str, feature_cols: Sequence[str]) -> None:
        self.prep_ = TrialLevelLogRegModel(fill_value=self.fill_value)
        X = self.prep_._prepare_X(train_df, fit=True, feature_cols=feature_cols)
        y = train_df[target_col].astype(int).to_numpy()
        self.quantiles_ = X.quantile([0.0, CURVE_RANGE[0], 0.5, CURVE_RANGE[1], 1.0])

        self.splines_, self.linear_features_, self.blocks_ = {}, [], {}
        start = 0
        for c in X.columns:
            knots = np.quantile(X[c], np.linspace(0, 1, self.n_knots))
            if np.all(np.diff(knots) > 0):
                spline = SplineTransformer(
                    n_knots=self.n_knots, degree=self.degree, knots="quantile",
                    extrapolation="linear", include_bias=False,
                ).fit(X[[c]])
                self.splines_[c] = spline
                width = spline.n_features_out_
            else:
                self.linear_features_.append(c)
                width = 1
            self.blocks_[c] = slice(start, start + width)
            start += width

        self.model = LogisticRegression(C=self.C, class_weight=self.class_weight, max_iter=self.max_iter)
        self.model.fit(self._design(X), y)

    def predict_proba(self, df: pd.DataFrame, feature_cols: Optional[Sequence[str]] = None) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("Model has not been fitted yet.")
        X = self.prep_._prepare_X(df, fit=False, feature_cols=feature_cols)
        return self.model.predict_proba(self._design(X))[:, 1]

    def predict(self, df: pd.DataFrame, feature_cols: Optional[Sequence[str]] = None) -> np.ndarray:
        return (self.predict_proba(df, feature_cols) > 0.5).astype(int)

    def feature_curves(self, n_points: int = 100) -> pd.DataFrame:
        """Each feature's curve: its effect on the log-odds of a correct answer, by value.

        One row per feature and point. `value` is in the feature's own units (after the 0
        fill), on an even grid between its 1st and 99th training percentiles. `effect` is the
        feature's part of the log-odds, set to 0 at the feature's training median, so a curve
        reads as "how much more or less likely a correct answer is than at the median".
        `shape` is "curve" or "line".
        """
        if self.model is None:
            raise RuntimeError("Model has not been fitted yet.")
        coef = self.model.coef_[0]
        scaler = self.prep_.scaler_
        rows = []
        for i, c in enumerate(self.feature_cols_):
            lo, mid, hi = self.quantiles_.loc[[CURVE_RANGE[0], 0.5, CURVE_RANGE[1]], c]
            grid = np.append(np.linspace(lo, hi, n_points), mid)[:, None]
            if c in self.splines_:
                values = self.splines_[c].transform(pd.DataFrame(grid, columns=[c]))
            else:
                values = grid
            effect = values @ coef[self.blocks_[c]]
            rows.append(pd.DataFrame({
                "feature": c,
                "value": grid[:-1, 0] * scaler.scale_[i] + scaler.mean_[i],
                "value_sd": grid[:-1, 0],
                "effect": effect[:-1] - effect[-1],
                "shape": "curve" if c in self.splines_ else "line",
            }))
        return pd.concat(rows, ignore_index=True).assign(**{MODEL_FAMILY_COL: self.family})

    def get_coef_summary(
        self,
        train_df: Optional[pd.DataFrame] = None,
        feature_cols: Optional[Sequence[str]] = None,
        top_k: Optional[int] = None,
        **_interval_kwargs,
    ) -> pd.DataFrame:
        """How far each feature's curve moves, largest first.

        `effect_range` is the highest point of the curve minus the lowest, in log-odds,
        between the feature's 1st and 99th training percentiles: how much the feature can
        change the log-odds of a correct answer over nearly all of its values. It has no
        sign; the curve (`feature_curves`) shows the direction. A 0/1 feature whose rarer
        value is under 1% of the training trials gets 0.

        The interval arguments the logistic regression takes are accepted and ignored, so
        cross-validation runs this model unchanged; there are no intervals.
        """
        curves = self.feature_curves()
        out = (
            curves.groupby("feature", sort=False)
            .agg(effect_range=("effect", lambda e: e.max() - e.min()), shape=("shape", "first"))
            .reset_index()
            .sort_values("effect_range", ascending=False)
            .reset_index(drop=True)
        )
        return out if top_k is None else out.head(int(top_k))
