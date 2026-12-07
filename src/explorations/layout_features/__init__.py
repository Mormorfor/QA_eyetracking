"""Does telling the correctness model where each answer sat on screen, and how long it is, help
it predict whether the participant chose the right answer?

The idea came from Study 2: without knowledge, people choose the top answer and long answers
more often than chance (`explorations/position_bias`). Signs like these might mark a trial as a
guess. They do not help: Study 1, which the model learns from, has no top-answer bias, and in
Study 2 the bias is too weak to tell one trial from another.

What does help, a little, is telling the paper's model where the **correct** answer sat and how
long it is. On their own these predict nothing in Study 1. Alongside the gaze features they
take negative weights, because the top answer and long answers draw more gaze whatever is
chosen: they let the model discount gaze that the layout, not the choice, put there. Giving
every answer's position and length adds nothing beyond the correct answer's two: the model's
weights on them come down to the same two things, the correct answer at the top and its
length against the others'.

* `data.py` -- the features, per trial, joined onto the tables the model is scored on.
  Position and length are built with every other feature (`features/layout.py`) and read
  from the model table; only "reached first" is built here.
* `run.py` -- every feature set scored on Study 1 and Study 2 by the paper's own comparison,
  paired by fold, and within Study 2; and two tables without a model.
* `plots.py` -- the figures.
* `overview.ipynb` -- walks through it all. Shows without saving.

Imports the paper's scoring code (`analyses/correctness_prediction/`, through
`explorations/answer_hidden`) so the sets are scored exactly as the paper scores its own.
Outputs go to `reports/explorations/layout_features/`.
"""
