"""Gradient-boosted trees predicting `is_correct`: many small trees added together.

A single decision tree predicts in a few coarse steps. Boosting adds hundreds of small trees,
each one fitted to what the trees before it got wrong, so the model can follow curved effects
and interactions closely. That makes it the direct test of whether anything beyond the
logistic regression's straight sum of features carries signal. The price is that it cannot
be read the way a single tree or a regression can.

**Choosing the number of trees.** Each added tree fits the training trials a little better,
so the count has to be chosen on trials the model was not fitted to. A fifth of the training
*participants* are set aside (`GroupShuffleSplit`), not a fifth of the trials: with trials,
the same person would sit on both sides, and the count would be chosen on what the model
already saw. The count with the lowest log loss on those participants is kept, and the model
is then refitted on all training trials with that count. scikit-learn's own early stopping
sets trials aside at random, so it is switched off.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import ClassVar, List, Optional, Sequence

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import log_loss
from sklearn.model_selection import GroupShuffleSplit
from sklearn.utils.class_weight import compute_sample_weight

from src.config import columns as Con
from src.modeling.models.logreg_model import TrialLevelLogRegModel


@dataclass
class BoostedTreesModel:
    """Gradient-boosted trees (`HistGradientBoostingClassifier`) on one row per trial.

    **The same as the logistic regression:** the features are prepared by its own code
    (`TrialLevelLogRegModel._prepare_X`, on an instance held in `prep_`): every NaN filled
    with `fill_value` and counted, then standardised. So every model in this exploration sees
    the same numbers; standardising changes nothing for trees. Correct and wrong answers are
    weighted to count equally, and a trial is predicted correct when its probability is above
    0.5.

    The settings are fixed, not searched for: the values below. Only the number of trees is
    chosen from the data, on held-out training participants (see the module docstring).
    """

    # The folder its outputs are saved in, and `model_family` in its tables
    # (`modeling/provenance.py`).
    family: ClassVar[str] = "gbm"

    name: str = "boosted_trees"
    learning_rate: float = 0.06
    max_iter: int = 400            # the most trees tried
    max_leaf_nodes: int = 31       # leaves per tree
    min_samples_leaf: int = 40     # training trials per leaf, at least
    l2_regularization: float = 1.0
    class_weight: str = "balanced"
    # Put in place of EVERY NaN in the feature matrix, as in the logistic regression.
    fill_value: float = 0.0
    # The share of training participants set aside to choose the number of trees.
    validation_fraction: float = 0.2
    random_state: int = 0
    # Permutation importance (see `get_coef_summary`). Off by default: it costs a refit and
    # many predictions, and cross-validation does not use it.
    compute_importance: bool = False
    n_permutation_repeats: int = 5

    model: HistGradientBoostingClassifier = field(default=None, init=False)
    prep_: Optional[TrialLevelLogRegModel] = field(default=None, init=False)
    # The number of trees kept, and the held-out log loss after each tree.
    n_iter_: Optional[int] = field(default=None, init=False)
    validation_curve_: Optional[np.ndarray] = field(default=None, init=False)
    importance_: Optional[pd.DataFrame] = field(default=None, init=False)

    @property
    def feature_cols_(self) -> List[str]:
        return [] if self.prep_ is None else list(self.prep_.feature_cols_)

    @property
    def imputed_counts_(self) -> Optional[pd.Series]:
        return None if self.prep_ is None else self.prep_.imputed_counts_

    def _new(self, n_trees: int) -> HistGradientBoostingClassifier:
        return HistGradientBoostingClassifier(
            learning_rate=self.learning_rate,
            max_iter=int(n_trees),
            max_leaf_nodes=self.max_leaf_nodes,
            min_samples_leaf=self.min_samples_leaf,
            l2_regularization=self.l2_regularization,
            class_weight=self.class_weight,
            early_stopping=False,   # the count is chosen by participant, in `fit`
            random_state=self.random_state,
        )

    def fit(self, train_df: pd.DataFrame, target_col: str, feature_cols: Sequence[str]) -> None:
        self.prep_ = TrialLevelLogRegModel(fill_value=self.fill_value)
        X = self.prep_._prepare_X(train_df, fit=True, feature_cols=feature_cols)
        y = train_df[target_col].astype(int).to_numpy()

        splitter = GroupShuffleSplit(
            n_splits=1, test_size=self.validation_fraction, random_state=self.random_state,
        )
        tr, val = next(splitter.split(X, y, groups=train_df[Con.PARTICIPANT_ID].to_numpy()))

        # Held-out log loss after each tree, with correct and wrong answers weighted to count
        # equally, as they do in the fit.
        probe = self._new(self.max_iter).fit(X.iloc[tr], y[tr])
        weights = compute_sample_weight(self.class_weight, y[val])
        self.validation_curve_ = np.array([
            log_loss(y[val], p[:, 1], sample_weight=weights, labels=[0, 1])
            for p in probe.staged_predict_proba(X.iloc[val])
        ])
        self.n_iter_ = int(self.validation_curve_.argmin()) + 1

        if self.compute_importance:
            # Measured with the count just chosen, on the participants set aside, by a model
            # that never saw them.
            stopped = self._new(self.n_iter_).fit(X.iloc[tr], y[tr])
            result = permutation_importance(
                stopped, X.iloc[val], y[val], scoring="balanced_accuracy",
                n_repeats=self.n_permutation_repeats, random_state=self.random_state,
            )
            self.importance_ = pd.DataFrame({
                "feature": list(X.columns),
                "importance": result.importances_mean,
                "importance_std": result.importances_std,
            })

        self.model = self._new(self.n_iter_).fit(X, y)

    def predict_proba(self, df: pd.DataFrame, feature_cols: Optional[Sequence[str]] = None) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("Model has not been fitted yet.")
        X = self.prep_._prepare_X(df, fit=False, feature_cols=feature_cols)
        return self.model.predict_proba(X)[:, 1]

    def predict(self, df: pd.DataFrame, feature_cols: Optional[Sequence[str]] = None) -> np.ndarray:
        return (self.predict_proba(df, feature_cols) > 0.5).astype(int)

    def get_coef_summary(
        self,
        train_df: Optional[pd.DataFrame] = None,
        feature_cols: Optional[Sequence[str]] = None,
        top_k: Optional[int] = None,
        **_interval_kwargs,
    ) -> pd.DataFrame:
        """Permutation importance of each feature, highest first.

        A feature's importance is how much balanced accuracy drops when its values are
        shuffled among the trials of the participants set aside in `fit`, averaged over
        `n_permutation_repeats` shuffles (`importance_std` is their spread). It is measured
        on people the model never saw. Correlated features share their importance: shuffling
        one leaves the others to carry it.

        Empty unless the model was fitted with `compute_importance=True`. The interval
        arguments the logistic regression takes are accepted and ignored, so
        cross-validation runs this model unchanged; there are no intervals.
        """
        if self.model is None:
            raise RuntimeError("Model has not been fitted yet.")
        if self.importance_ is None:
            return pd.DataFrame(columns=["feature", "importance", "importance_std"])
        out = self.importance_.sort_values("importance", ascending=False).reset_index(drop=True)
        return out if top_k is None else out.head(int(top_k))
