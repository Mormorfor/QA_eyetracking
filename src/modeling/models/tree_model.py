"""A decision tree predicting `is_correct` from one row per trial, beside the logistic
regression.

The logistic regression adds up one effect per feature. A tree asks a series of yes/no
questions instead ("is the share of looking time on the correct answer above 0.3?"), so it
can find thresholds and interactions the regression cannot. Comparing the two on the same
trials and features says whether that matters here.
"""

from dataclasses import dataclass, field
from typing import ClassVar, List, Optional, Sequence

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from src.modeling.models.logreg_model import TrialLevelLogRegModel


@dataclass
class TrialLevelTreeModel:
    """Decision tree predicting `is_correct` from one row per trial.

    **The same as the logistic regression:**

    * the features are prepared by the logistic regression's own code
      (`TrialLevelLogRegModel._prepare_X`, on an instance held in `prep_`): numeric
      columns, EVERY NaN filled with `fill_value` and counted (`imputed_counts_`,
      `imputed_mask_`), a warning for NaN outside the explained families, then
      standardised. So both models see exactly the same numbers. Standardising does not
      change which trials a split separates; `plots/tree.py` turns the split points back
      into each feature's own units for drawing;
    * `class_weight="balanced"`, so correct and wrong answers count equally although most
      answers are correct;
    * a trial is predicted correct when its probability is above 0.5.

    **What is different:**

    * the tree is at most `max_depth` questions deep (up to 2 ** max_depth leaves), and
      every leaf holds at least `min_samples_leaf` training trials. Both are fixed, not
      searched for;
    * the predicted probability is the class-weighted share of correct answers among the
      training trials in the trial's leaf. So the model gives one probability per leaf,
      at most 16 different values at depth 4, where the regression gives a different one
      for nearly every trial;
    * it has no coefficients. `get_coef_summary` returns each feature's importance
      instead (see there).
    """

    # The folder its outputs are saved in, and `model_family` in its tables
    # (`modeling/provenance.py`).
    family: ClassVar[str] = "tree"

    name: str = "decision_tree"
    max_depth: int = 4
    min_samples_leaf: int = 100
    class_weight: str = "balanced"
    # Put in place of EVERY NaN in the feature matrix, as in the logistic regression.
    fill_value: float = 0.0
    # Two splits that separate the trials equally well are chosen between at random;
    # fixing the seed makes the fit repeatable.
    random_state: int = 0

    model: DecisionTreeClassifier = field(default=None, init=False)
    prep_: Optional[TrialLevelLogRegModel] = field(default=None, init=False)

    # The preparation's bookkeeping lives on `prep_`; these make it readable from here,
    # under the same names as on the logistic regression.
    @property
    def feature_cols_(self) -> List[str]:
        return [] if self.prep_ is None else list(self.prep_.feature_cols_)

    @property
    def scaler_(self) -> Optional[StandardScaler]:
        return None if self.prep_ is None else self.prep_.scaler_

    @property
    def imputed_counts_(self) -> Optional[pd.Series]:
        return None if self.prep_ is None else self.prep_.imputed_counts_

    @property
    def imputed_mask_(self) -> Optional[pd.DataFrame]:
        return None if self.prep_ is None else self.prep_.imputed_mask_

    @property
    def unexpected_imputed_(self) -> Optional[pd.Series]:
        return None if self.prep_ is None else self.prep_.unexpected_imputed_

    def fit(
        self,
        train_df: pd.DataFrame,
        target_col: str,
        feature_cols: Sequence[str],
    ) -> None:
        self.prep_ = TrialLevelLogRegModel(fill_value=self.fill_value)
        X = self.prep_._prepare_X(train_df, fit=True, feature_cols=feature_cols)
        y = train_df[target_col].astype(int)

        self.model = DecisionTreeClassifier(
            max_depth=self.max_depth,
            min_samples_leaf=self.min_samples_leaf,
            class_weight=self.class_weight,
            random_state=self.random_state,
        )
        self.model.fit(X, y)

    def prepare_X(
        self,
        df: pd.DataFrame,
        feature_cols: Optional[Sequence[str]] = None,
    ) -> pd.DataFrame:
        """The feature matrix exactly as the fitted tree sees it: filled and standardised."""
        if self.model is None:
            raise RuntimeError("Model has not been fitted yet.")
        return self.prep_._prepare_X(df, fit=False, feature_cols=feature_cols)

    def predict_proba(
        self,
        df: pd.DataFrame,
        feature_cols: Optional[Sequence[str]] = None,
    ) -> np.ndarray:
        return self.model.predict_proba(self.prepare_X(df, feature_cols))[:, 1]

    def predict(
        self,
        df: pd.DataFrame,
        feature_cols: Optional[Sequence[str]] = None,
    ) -> np.ndarray:
        return (self.predict_proba(df, feature_cols) > 0.5).astype(int)

    def get_coef_summary(
        self,
        train_df: Optional[pd.DataFrame] = None,
        feature_cols: Optional[Sequence[str]] = None,
        top_k: Optional[int] = None,
        **_interval_kwargs,
    ) -> pd.DataFrame:
        """Each feature's importance in the fitted tree, highest first.

        The importance is the feature's share of the tree's total drop in impurity
        (sklearn's `feature_importances_`, class-weighted Gini), summed over the splits
        that use it. The shares add to 1. It describes this fitted tree on its training
        trials. It is not a test, and it has no interval or sign. A feature the tree never
        splits on gets 0, even when it carries signal that another, correlated feature
        already took.

        Columns: `feature` and `importance`. The interval arguments the logistic
        regression takes (`ci_method`, `ci_cluster`, `ci`, `n_boot`, `seed`,
        `target_col`) are accepted and ignored, so cross-validation runs this model
        unchanged. The table has no interval columns, so nothing can be read as one.
        """
        if self.model is None:
            raise RuntimeError("Model has not been fitted yet.")
        out = (
            pd.DataFrame({
                "feature": self.feature_cols_,
                "importance": self.model.feature_importances_,
            })
            .sort_values("importance", ascending=False)
            .reset_index(drop=True)
        )
        if top_k is not None:
            out = out.head(int(top_k))
        return out
