"""Drift-diffusion models of the answer choice, from the simplest up to ones that use the eyes.

A drift-diffusion model treats a choice as evidence building up, noisily, until it reaches a
threshold; the attentional versions (the aDDM of Krajbich et al. 2010 and Krajbich & Rangel
2011) let an option build up evidence faster while it is looked at. This folder applies that
family to the answer screen, in order of how much the model assumes:

* `signatures.py` -- no model: the gaze-and-choice patterns those papers start from (the
  gaze cascade, choice against relative gaze, the first and last answer looked at, visit
  durations, decision times).
* `ez.py` -- EZ-diffusion: a two-outcome (right / wrong) drift-diffusion model per
  participant, in closed form, without the eyes.
* `glam.py` -- GLAM: a race between the four answers in which gaze scales each answer's
  evidence, fitted exactly per group or knowledge regime and per person, with and without the
  gaze term.
* `addm.py` -- the attentional DDM of Krajbich & Rangel (2011) extended to four answers: a
  pretend reader that decides while its eyes move, fitted to all of a study's groups or regimes at
  once under assumed answer values, so that only the values differ between them, with the
  variations in `VARIANTS`; in some of them the eyes follow the evidence as it comes in.
* `value_recovery.py` -- the aDDM run backwards: many pretend trials are simulated with random
  answer values, a model learns to read the values back from the gaze and the choice, and it is
  then applied to the real trials (after Russek, Callaway & Griffiths 2024).
* `value_networks.py` -- the same with networks that read the looks one by one (GRU, LSTM,
  Transformer), as that paper did, scored beside the trees. Needs PyTorch, which does not load in
  the main environment (its module docstring says why).
* `cv.py` -- cross-validation of the GLAM and aDDM fits: each fit made on four fifths of every
  person's trials and scored on the fifth left out, beside chance and the training data's own
  frequencies. Run on its own; it takes about five times as long as the aDDM fits.
* `held_out.py` -- each person's trials split into training (60%), validation and test (20% each):
  the aDDM fitted on the training trials, scored and checked on the validation trials, and the
  answers' values read off the validation trials. The test trials are left untouched.
* `gaze_process.py` -- the pretend reader's eyes: a value-blind reading habit learned from the
  real visits by place on screen, or each trial's own visits replayed.
* `data.py` -- the answer-screen fixations, the per-trial decision time, choice and gaze shares,
  and where each answer sat on screen.
* `run.py` -- every figure, for one study or both, saved.
* `overview.ipynb` -- walks through all of it up to GLAM, explaining each figure: what is
  plotted, how to read it, and what the models predict. Shows without saving.
* `addm.ipynb` -- the same for the aDDM and its variations.

The decision is the final selection press, and only gaze before it enters a model (`data.py`
says why). Outputs go to `reports/explorations/drift_diffusion/`.
"""
