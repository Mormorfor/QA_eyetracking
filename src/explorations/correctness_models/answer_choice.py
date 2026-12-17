"""A model of which answer is chosen, read as a prediction of whether it is the correct one.

The logistic regression describes a trial by contrasts (the correct answer against the mean
of the wrong ones) and predicts correct or wrong. This model describes each of the four
answers by its own gaze measures, gives each answer a score, and turns the four scores into
the probability that each answer is chosen (a conditional logit: the probability of an answer
is exp(its score) / the sum of exp over the four). The probability of a correct answer is
then the probability of choosing the correct one. It models the choice itself, which is what
Study 2 suggests the logistic regression is reading.

**What it can use.** Only measures that differ between the four answers of a trial. Anything
about the trial as a whole (the question area, `has_xyx`, the number of presses) is the same
for all four answers, so it cannot change which one is chosen and is left out. A measure
enters with the same weight for every answer. Each kind of answer (B, C, D, against A) also
gets its own constant, as in `explorations/position_bias/choice.py`: how much more or less
that kind is chosen, whatever the gaze.

**Study 1 only, as written.** In Study 1 the answers are named by kind and A is the correct
one: every `__answer_A` column equals its `__correct` column, and a trial is correct exactly
when the chosen answer is A. `fit` checks the second on every training trial.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import ClassVar, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import logsumexp, softmax
from sklearn.utils.class_weight import compute_sample_weight

from src.config import columns as Con
from src.modeling.models.logreg_model import TrialLevelLogRegModel

ANSWERS = ("A", "B", "C", "D")
# A per-answer column is "<measure>answer_<A-D>", with "_" or "__" before "answer".
_PER_ANSWER = re.compile(r"^(?P<measure>.+?)_{1,2}answer_(?P<answer>[ABCD])$")


def answer_measures(feature_cols: Sequence[str]) -> Dict[str, List[str]]:
    """Group per-answer columns by measure: {measure: its four columns, A to D}.

    Stops on a column that is not per-answer, or a measure without all four answers.
    """
    found: Dict[str, Dict[str, str]] = {}
    for col in feature_cols:
        m = _PER_ANSWER.match(col)
        if m is None:
            raise ValueError(f"{col!r} is not a per-answer column (<measure>answer_<A-D>).")
        found.setdefault(m["measure"], {})[m["answer"]] = col
    incomplete = {k: sorted(v) for k, v in found.items() if set(v) != set(ANSWERS)}
    if incomplete:
        raise ValueError(f"Measures without all four answers: {incomplete}")
    return {k: [v[a] for a in ANSWERS] for k, v in found.items()}


def per_answer_cols(df: pd.DataFrame) -> List[str]:
    """Every per-answer column of `df` whose measure has all four answers."""
    found: Dict[str, List[str]] = {}
    for col in df.columns:
        m = _PER_ANSWER.match(col)
        if m is not None:
            found.setdefault(m["measure"], []).append(col)
    return [c for cols in found.values() if len(cols) == len(ANSWERS) for c in sorted(cols)]


@dataclass
class AnswerChoiceModel:
    """Conditional logit over the four answers, one row per trial in and out.

    `feature_cols` are the trial table's per-answer columns, all four of each measure. The
    table must also hold the chosen answer's kind (`chosen_col`) to fit; scoring does not
    need it.

    **The same as the logistic regression:** the measures are prepared by its own code
    (`TrialLevelLogRegModel._prepare_X`), on one row per trial and answer: every NaN filled
    with `fill_value` and counted (so `imputed_counts_` counts trial-answer cells), then
    standardised over all answers, so a weight is per standard deviation of the measure. The
    fit minimises the same thing sklearn's logistic regression does: half the sum of the
    squared weights plus `C` times the weighted log loss, with trials weighted so that
    correct and wrong answers count equally (`class_weight="balanced"`). The answer-kind
    constants are not penalised, as sklearn leaves the intercept alone. A trial is predicted
    correct when the probability of choosing the correct answer is above 0.5.
    """

    family: ClassVar[str] = "choice"

    name: str = "answer_choice"
    correct_answer: str = "A"
    chosen_col: str = Con.SELECTED_ANSWER_LABEL_COLUMN
    C: float = 1.0
    class_weight: str = "balanced"
    # Put in place of EVERY NaN in the measures, as in the logistic regression.
    fill_value: float = 0.0
    max_iter: int = 10000

    feature_cols_: List[str] = field(default_factory=list, init=False)
    measures_: Dict[str, List[str]] = field(default_factory=dict, init=False)
    prep_: Optional[TrialLevelLogRegModel] = field(default=None, init=False)
    coef_: Optional[pd.Series] = field(default=None, init=False)          # per measure
    kind_effects_: Optional[pd.Series] = field(default=None, init=False)  # B, C, D against A
    result_: object = field(default=None, init=False)                     # scipy's report

    @property
    def imputed_counts_(self) -> Optional[pd.Series]:
        return None if self.prep_ is None else self.prep_.imputed_counts_

    def _answers(self, df: pd.DataFrame, *, fit: bool) -> np.ndarray:
        """The measures as an array: trial x answer (A-D) x measure, filled and standardised."""
        long = pd.DataFrame({
            measure: df[cols].to_numpy().reshape(-1) for measure, cols in self.measures_.items()
        })
        X = self.prep_._prepare_X(long, fit=fit, feature_cols=list(self.measures_) if fit else None)
        return X.to_numpy().reshape(len(df), len(ANSWERS), len(self.measures_))

    def _scores(self, X: np.ndarray, params: np.ndarray) -> np.ndarray:
        """Each answer's score: its measures times their weights, plus its kind's constant."""
        k = X.shape[2]
        kinds = np.concatenate([[0.0], params[k:]])
        return X @ params[:k] + kinds

    def fit(self, train_df: pd.DataFrame, target_col: str, feature_cols: Sequence[str]) -> None:
        self.feature_cols_ = list(feature_cols)
        self.measures_ = answer_measures(feature_cols)
        self.prep_ = TrialLevelLogRegModel(fill_value=self.fill_value)
        X = self._answers(train_df, fit=True)

        chosen = train_df[self.chosen_col]
        unknown = sorted(set(chosen) - set(ANSWERS), key=str)
        if unknown:
            raise ValueError(f"{self.chosen_col} holds values that are not an answer: {unknown}")
        y = train_df[target_col].astype(int).to_numpy()
        assert ((chosen == self.correct_answer).astype(int).to_numpy() == y).all(), (
            f"{target_col} is not 'the chosen answer is {self.correct_answer}' on every trial, "
            "so the probability of choosing that answer is not the probability of a correct answer"
        )
        pick = chosen.map({a: i for i, a in enumerate(ANSWERS)}).to_numpy()
        weights = self.C * compute_sample_weight(self.class_weight, y)
        rows = np.arange(len(y))
        k = X.shape[2]

        def loss_and_grad(params):
            scores = self._scores(X, params)
            p = softmax(scores, axis=1)
            loss = 0.5 * params[:k] @ params[:k] + weights @ (logsumexp(scores, axis=1) - scores[rows, pick])
            # d(loss)/d(score) for each trial and answer: weight x (probability - chosen).
            d = p.copy()
            d[rows, pick] -= 1
            d *= weights[:, None]
            grad = np.concatenate([params[:k] + np.einsum("ij,ijk->k", d, X), d[:, 1:].sum(axis=0)])
            return loss, grad

        self.result_ = minimize(
            loss_and_grad, np.zeros(k + len(ANSWERS) - 1), jac=True, method="L-BFGS-B",
            options={"maxiter": self.max_iter},
        )
        if not self.result_.success:
            raise RuntimeError(f"{self.name}: the fit did not converge: {self.result_.message}")
        self.coef_ = pd.Series(self.result_.x[:k], index=list(self.measures_))
        self.kind_effects_ = pd.Series(self.result_.x[k:], index=list(ANSWERS[1:]))

    def choice_proba(self, df: pd.DataFrame) -> pd.DataFrame:
        """The probability of choosing each answer, one row per trial, columns A to D."""
        if self.coef_ is None:
            raise RuntimeError("Model has not been fitted yet.")
        params = np.concatenate([self.coef_.to_numpy(), self.kind_effects_.to_numpy()])
        p = softmax(self._scores(self._answers(df, fit=False), params), axis=1)
        return pd.DataFrame(p, columns=list(ANSWERS), index=df.index)

    def predict_proba(self, df: pd.DataFrame, feature_cols: Optional[Sequence[str]] = None) -> np.ndarray:
        return self.choice_proba(df)[self.correct_answer].to_numpy()

    def predict(self, df: pd.DataFrame, feature_cols: Optional[Sequence[str]] = None) -> np.ndarray:
        return (self.predict_proba(df) > 0.5).astype(int)

    def get_coef_summary(
        self,
        train_df: Optional[pd.DataFrame] = None,
        feature_cols: Optional[Sequence[str]] = None,
        top_k: Optional[int] = None,
        **_interval_kwargs,
    ) -> pd.DataFrame:
        """The weights, largest first: one per measure, then the answer-kind constants.

        A measure's `coef` is the change in an answer's log-odds of being chosen for one
        standard deviation more of that measure on it, the other answers held fixed. A kind's
        `coef` is how much more (or less) that kind is chosen than A at equal gaze. `term`
        says which. There are no intervals; the interval arguments the logistic regression
        takes are accepted and ignored, so cross-validation runs this model unchanged.
        """
        if self.coef_ is None:
            raise RuntimeError("Model has not been fitted yet.")
        out = pd.concat([
            pd.DataFrame({"feature": self.coef_.index, "coef": self.coef_.to_numpy(), "term": "measure"}),
            pd.DataFrame({"feature": [f"kind_{a}" for a in self.kind_effects_.index],
                          "coef": self.kind_effects_.to_numpy(), "term": "answer kind"}),
        ], ignore_index=True)
        out["abs_coef"] = out["coef"].abs()
        out = out.sort_values(["term", "abs_coef"], ascending=[False, False]).reset_index(drop=True)
        return out if top_k is None else out.head(int(top_k))
