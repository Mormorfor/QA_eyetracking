"""Do people look more at the answer they choose when it is right? Urgolites et al. (2018) on our data.

The paper: Urgolites, Smith & Squire 2018, *PNAS* 115(29), 7599-7604, "Eye movements support the
link between conscious memory and medial temporal lobe function". People saw three scenes and
chose the one they had studied. The chosen scene got a larger share of the looking time when it
was the right one (49.7%) than when it was not (44.4%). The authors call this the preferential
viewing effect. It was gone once response time and confidence were accounted for, and on trials
rated as pure guesses. They read it as a sign of conscious memory.

Here the same measure is taken on the four answers of both studies, and the paper's analyses are
repeated. Study 1 has no confidence ratings, so there only time can be accounted for.

* `data.py` -- one row per trial: the share of looking time on the chosen answer, whether it was
  right, decision time, confidence, and the length of the chosen answer. Also the same share in
  half-second windows before the choice.
* `effect.py` -- right against wrong trials: the main comparison, the windows, the looking time on
  the correct answer when it was not chosen, and the paper's own numbers.
* `adjusted.py` -- what is left of the difference once time, confidence, answer length or knowledge
  regime is accounted for; right and wrong trials that took equally long; each confidence rating
  on its own; and who shows the effect.
* `plots.py` -- the figures.
* `run.py` -- everything for both studies, saved.
* `overview.ipynb` -- walks through it all. Shows without saving.

**Differences from the paper.** Four options instead of three, so chance is 25% and not 33%.
Answers are sentences to read, not scenes. The paper dropped trials slower than 7 seconds and
trials with very little looking time; here every trial with a choice and a look at an answer
before it is kept.

Uses the answer-screen fixations and decision times of `explorations/drift_diffusion/data.py`.
Outputs go to `reports/explorations/selected_gaze_gap_urgolites_2018/`.
"""
