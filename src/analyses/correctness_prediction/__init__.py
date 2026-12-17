"""The paper's headline model: predicting from eye movements whether a participant
picks the correct answer.

* `run.py` -- fit the logistic regression on one train/test split, score it, and
  draw its figures.
* `comparison.py` -- any set of models scored side by side: Study 1 by
  cross-validation, Study 2 by one fit on all of Study 1.
* `model_pairs.py` -- whether one model in a comparison scores higher than another,
  for every pair, by resampling participants.
* `plots/` -- those figures, the cross-validation figures, and the comparisons of
  runs and models.
* `report.py` -- collect saved runs and compare them.
* `participant_level.py` -- the same model fitted on one participant at a time.
* `person_variance/` -- what those per-participant models show.
* `knowledge_regimes/` -- Study 2 (KnowQA).
* `answer_hidden/` -- the same models with the answer key hidden from them, on both
  studies: what they can still predict, and against what needs no eye tracker.
* `mixed_model/` -- the same model with random intercepts per participant and item,
  run through all of the above (`model_builder`), plus what only it has.
* The decision tree (`modeling/models/tree_model.py`) also runs through the above, given
  `model_builder`. Section 5 of `overview.ipynb` sets it against the logistic regression.

The general machinery -- folds, cross-validation, the model, coefficient intervals --
is in `modeling/`. What is here is how this analysis uses it. Outputs go to
`reports/correctness_prediction/`.
"""
