"""Can a person tell which of their own answers are right, and does the eye-movement model do it
better, person by person?

The paper: Lindsey & Nagel 2015, *Physical Review ST - Physics Education Research* 11, 020103, "Do
students know what they know?". Students rated, before an exam, which questions they could answer.
Across students, the share of questions they felt sure about followed their score. Within a student,
the questions they felt sure about were answered correctly no more often than the others in the
physics course; in the chemistry course they were. Better students were no better at telling the
two apart in either course.

Study 2 is the only data with a confidence rating, so everything here is on Study 2.

* `data.py` -- one row per trial: right or wrong, the confidence rating, the model's probability.
* `replication.py` -- the paper's analyses on our ratings. No model.
* `per_person.py` -- for each person, the AUC of the model's probability, the AUC of their own
  rating, and the difference; whether people really differ, or only by chance; and what goes with
  the difference.
* `plots.py` -- the figures.
* `run.py` -- everything, saved.
* `overview.ipynb` -- walks through it all. Shows without saving.

**Differences from the paper.** Our rating is given right after each answer and is about that
answer. The paper's was given days before the exam, about a similar question. We have 145 answers
per person and 18 people; the paper had 16 or 25 questions per student and about 60 students.

**The three knowledge regimes are kept apart.** People are more confident and more often right when
they were given the knowledge. With the regimes mixed, a rating looks informative even if all it
says is which regime the trial was in.

**The model is told which answer is correct.** Its features are named by the correct answer, so it
can score well by reading which answer was chosen. The person does not have the answer key. So a
higher AUC for the model does not mean it knows better than the person what the person knows.

The model is the paper's, fitted on all of Study 1 and applied to Study 2 unchanged. Study 2 has no
validation half; nothing here is chosen by its score. Outputs go to
`reports/explorations/self_assessment_lindsey_2015/`.
"""
