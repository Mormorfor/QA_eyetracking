"""Predicting correctness without telling the model which answer is correct.

The paper's model is told which answer is correct: its features compare the correct answer
with the wrong ones. Here the same models are fitted on features that name the answers
without the answer key -- by screen position, by whether the participant selected them, or
summarised over all four -- so the model sees how the participant looked at the answers
but not which of them is right. Everything is scored by the paper's own comparison
(`comparison.py`), on Study 1 by cross-validation, on the validation half of each fold's
held-out trials only, and on Study 2 by one fit on all of Study 1.

* `table.py` -- reads the answer-hidden trial table and its feature sets. The table, with the
  answers named those three ways, is built by `features/answer_hidden.py`
  (`scripts/build_answer_hidden.py`); the sets, each paper model under each naming, are
  saved in `configs/feature_sets/answer_hidden/`.
* `run.py` -- each paper model and its three answer-hidden versions scored side by side, on
  Study 1 and Study 2; their confusion matrices, predicted probabilities and coefficients.
* `discrimination.py` -- whether right and wrong answers get different probabilities, and
  the models against the participants' own confidence rating.
* `deliberation.py` -- groups of deliberation features added to the selected version, in
  every combination, and the set taken forward from them (`CHOSEN_GROUPS`).
* `matching.py` -- whether the chosen answer stood out on each measure (the "matching"
  idea of `analyses/correctness_by_length`), as features added to the selected version.
* `tracker.py` -- the chosen set against what can be measured without an eye tracker.
* `wrong_trials.py` -- on wrong answers, whether the correct answer got more looking than
  the wrong answers not chosen, with Study 2's no-knowledge regime as the control.
* `showcase.py` -- the paper's model and the chosen set side by side, in simple figures
  for slides.
* `cache.py` -- the slow results, saved once and read back while their inputs are the
  same.
* `overview.ipynb` -- walks through all of the above, with saving off.

Build the answer-hidden tables first, after the paper's tables
(`python scripts/build_answer_hidden.py --dataset l1`, then `--dataset knowqa`).
Each module but `table.py` and `cache.py` has a `main` that saves its
figures and tables: `python -m src.analyses.correctness_prediction.answer_hidden.<module>`.
`discrimination` uses the predictions of `run`, and reads them back if `run` has made them.
Outputs go to `reports/correctness_prediction/answer_hidden/`.
"""
