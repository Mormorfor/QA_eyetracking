"""Other kinds of model for predicting answer correctness, set against the logistic regression.

The paper's model is a logistic regression: one straight-line effect per feature, added up.
The decision tree beside it (`modeling/models/tree_model.py`, section 5 of
`analyses/correctness_prediction/overview.ipynb`) scores lower on the same features. These
models ask why, and whether another kind of model finds more:

* `boosted_trees.py` -- many small trees added together. Can it beat the logistic
  regression? If not, effects that bend or interact add little here.
* `spline_logreg.py` -- the logistic regression with a curve for each feature instead of a
  straight line. Readable one feature at a time, by its curve.
* `answer_choice.py` -- a model of which of the four answers is chosen, from each answer's
  own gaze; the probability of a correct answer is the probability of choosing it.
* `run.py` -- the feature sets, and every model scored by the paper's comparison and pair test.
* `plots.py` -- the curves of the curved logistic regression.
* `overview.ipynb` -- all of it, showing every figure without saving it.

Every model prepares the features with the logistic regression's own code (every missing
value filled with 0 and counted, then standardised), weights correct and wrong answers to
count equally, and predicts correct above 0.5. Their settings are fixed, not tuned. Only
Study 1 is scored, on the validation half of the paper's ten folds.

**State:** first runs, Study 1 validation half only. Not scored on Study 2.

Imports the paper's comparison, pair test and figures from `analyses/correctness_prediction/`
(`run_model_comparison`, `model_pairs`, `plot_model_comparison`), so the folds, trials and
scores are the paper's. Outputs go to `reports/explorations/correctness_models/`.
"""
