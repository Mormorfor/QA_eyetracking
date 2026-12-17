"""A four-answer attentional drift-diffusion model (aDDM): the pretend reader.

**The model** -- Krajbich & Rangel (2011), from three options to four. One accumulator per
answer, from 0. Every 10 ms the answer being looked at gains `d * r`, the other three
`theta * d * r` (`r` its value), each plus noise of size `sigma` (per second). Nothing
accumulates while the eyes are on the question or between visits; K&R count that time as
non-decision time. The choice is made when one answer's lead over the best of the others reaches
1 ("best vs next"), and the time from the first fixation is the decision time. Variations swap
in an additive gaze boost (`eta`: the answer looked at gains `d * r + eta`, the others `d * r`),
a race (the first accumulator to reach 1 wins), or a bound that shrinks with time
(`1 / (1 + t / collapse)`, `t` in seconds).

**The eyes** come from `gaze_process.py`: a value-blind reading habit learned from the real
visits of the whole study, all its groups or regimes together, the same habit conditioned on the
answers' values as Krajbich & Rangel sampled their fixations (`kr_eyes`), or each trial's own
visits replayed. In all of them a look lasts longer at a longer text, by as much as it does in the
data. Each simulated trial mirrors one real trial's setting -- its group or regime, participant,
which letter sat where, how many words each text has, and its values -- but not its eye
movements, except in the replay variations.

In all of these the eyes are drawn before the decision and do not depend on it: gaze moves the
evidence, and the evidence never moves gaze. **Eyes driven by the evidence** (`gaze="active"`,
after Callaway, Rangel & Griffiths 2021, where looking goes where it helps the choice most) are
drawn as the evidence comes in (`_run_active`): after each visit, the habit says where the eyes
go next, but the chance of going to an answer is shared among the four in proportion to the
habit's probabilities times `exp(kappa * evidence)`, so the answers ahead get looked at more. How
often the eyes go back to the question stays the habit's. `kappa = 0` is the habit; the larger
`kappa`, the more the looking follows the leaning, which can make the chosen answer the most
looked at without gaze changing the evidence at all. With the read gate (below), an answer not
yet read has no evidence, so the evidence shares out only the chance of going to the answers
already read, and when the next one is read stays the habit's.

**The values** (`value_matrix`), on a 1-4 scale so that every answer is worth something and can
gain from being looked at:

* `assumed` -- Study 1 and partial knowledge: the chosen answer 4, the others 3, 2, 1 in A-B-C-D
  order; no knowledge: all 2.5; full knowledge: A 4, the others 1. In the first case the values
  are built from the response, so which answer is picked is given away and the test is time and
  gaze.
* `fixed_order` -- as `assumed`, but A4 B3 C2 D1 on every Study 1 and partial-knowledge trial,
  whatever was chosen.
* `low_none` -- as `assumed`, but under no knowledge every answer is worth 1, as little as a wrong
  answer under full knowledge: low and equal rather than middling and equal.

**Fitting** (`fit`), one fit per study: all its groups or regimes at once, people pooled. They
share every parameter, the reading habit and the scale of question ease, so the only thing that
tells them apart is the answers' values, as the model says it should be. The objective is the
log-likelihood of each real trial's chosen letter and decision-time decile (the deciles of its own
group or regime) under the simulated copies of its own group or regime, summed over the groups or
regimes: `n_reps` simulated copies of every real trial, with
the same gaze and the same random numbers at every parameter value. With `objective="gaze"` the
chosen answer's share of the looking time at answers (its quartiles in the data) is a third
dimension, which is what lets `theta` or `eta` be fitted at all: on choices and times alone they
trade off with `d`. With `objective="full"` the decision time has 5 bins, crossed with the share
quartiles and with whether the last answer looked at is the chosen one; `objective="full_visits"`
crosses these with the quartiles of the number of answer visits up to the press, so that a fit
cannot reach the right decision times by looking far more often than real readers. A cell no
simulation reaches gets half a count, so no real trial has
probability 0. Nelder-Mead in log (logit for `theta`) space, from the best point of a coarse
grid over `d` and `sigma`. A variation that adds parameters to another (`start_from`) is also
searched from that one's fit, twice: with the added parameters at `START`, and with them as near
to switched off as the log scale allows (`starts_of`). The best end point is kept. Searched from
the grid alone, a variation can end below the one it contains; started from that one's fit, it
ends at most a few points below it, since the search never leaves a point for a worse one. A
variation that is another fitted on a different score is also searched from that one's fit.

**Scoring on fresh draws** (`loglik_fresh`). A fit's own score flatters it: the search tunes the
parameters to the very random numbers it is scored on, and the more parameters, the more it can
-- the per-person variations tune two to every person. So every fit is scored again, on choices
and decision times, on two further sets of simulated trials drawn with other seeds
(`FRESH_SEEDS`) at the fitted parameters. The variations are compared on the mean of the two
(`loglik_fresh`, `aic_fresh`); how far apart the two lie (`fresh_spread`) shows how much a score
moves with the random numbers.

Times are compared on visits on both sides (`gaze_process.py`), so the data's dwell and gaze
shares are recomputed from visits here (`with_visit_dwell`).

**Further pieces**, each a variation of its own and all together in `combined`; `combined_active`
is `combined` with the evidence-driven eyes:

* **A stage between deciding and pressing** (`post`). The press comes `pd_mean` seconds on average
  after the evidence crosses (gamma-distributed, shape `PD_SHAPE`), nothing accumulating in
  between. With probability `pd_p` the eyes go to the chosen answer for that stage (after a
  `PD_GAP_MS` saccade, unless already there); otherwise they follow the habit until the press.
* **An answer is worth nothing until it has been read** (`read_gate`): its total stays at 0, with
  no noise, until its first visit, and it cannot be chosen before then. Unread answers count as 0
  in the comparison with the best of the others. On its own it lowers the fit wherever the
  answers differ in value, as the one answer read so far wins by default. With `theta = 1`, as in
  `combined` and `combined_active`, every answer builds up at its full value whether looked at or
  not, and the gate is what makes an answer count only once it has been read; there it raises the
  fit on choices and decision times in every group and regime, clearly in Study 1 and full
  knowledge, by little more than the noise in no and partial knowledge.
* **No-knowledge values from the Prolific guesses** (`values="guess"`): each answer of a question
  is worth 10 times its smoothed share of guesses, `(n + 1) / (N + 4)` over the `N` guesses at
  that question in `guess.tsv` (`explorations/guessability/pooled.py` matches them to the
  experiment's questions). With no guesses this gives 2.5 for every answer, the equal values.
* **Questions differ in difficulty** (`difficulty`): `d` is multiplied by the question's ease to
  the power `gamma`, the ease being Study 1's smoothed accuracy at that question, `(k + 1) /
  (n + 2)`, over its mean in the study. On Study 1 it comes from the other group
  (hunters' trials take the gatherers' accuracy, and the other way round), so a trial's own
  answers never enter; on Study 2 from all of Study 1.
* **The spacing of A > B > C > D fitted** (`r2`, `r3`, `r4`): the four ranks are worth 4,
  `4 * r2`, `4 * r2 * r3` and `4 * r2 * r3 * r4`, each a fraction of the one above; 4, 3, 2, 1 is
  `r2 = 0.75, r3 = 2/3, r4 = 0.5`. Fitted only where some values are ranked (Study 1, partial
  knowledge), and only those trials use them.
* **Speed and noise per person** (`per_person`): `d` and `sigma` refitted to each person's own
  trials, all their regimes at once, everything else held at the study's fit.
* **A reading pace per trial** (`pace_looks`, `pace_trial`, each on top of `combined_active`): a
  trial's pace is `exp(pace_sd * z)`, `z` standard normal and drawn once per simulated trial, so a
  typical trial keeps its timing and the fitted `pace_sd` sets how much trials differ. In
  `pace_looks` the trial's looks last `pace` times as long, the evidence building up per second
  as before; in `pace_trial` the whole trial runs `pace` times slower -- its looks, the gaps, the
  evidence and the stage after deciding -- so a slowly read trial also decides later. Real
  readers read a slow trial slowly from its first look on, by more than its text explains.
* **The worth of an answer not yet read** (`v0`, in `unread_value`): every answer builds up
  `d * (r - v0)` rather than `d * r`, so `v0` is what an answer is taken to be worth before it is
  read. An answer read and found worse than that falls below the ones still unread (which stay at
  0); one found better gets ahead of them. With `v0 = 0`, as in the other variations, every
  answer read gains on the unread ones, whatever it is worth, so the first answer read leads by
  default. Under full knowledge, with the right answer far above `v0` and the wrong ones below
  it, the reader can decide on the right answer once read, as real readers do; under no
  knowledge, with every answer near `v0`, the evidence builds up slowly.
* **Reading at the pace of the evidence** (`lam`, `g0`, in `settle_reading`): a look at an
  answer before the decision uses up the habit's look length at `exp(lam * (g - g0))` times the
  clock, `g` being how far that answer's evidence is from the best of the others (`_run_active`).
  So an answer that is clearly ahead or clearly behind is read faster than the habit, and one
  close to the best other more slowly. In the data, under full knowledge the wrong answers are
  read at about 120 ms a word and the right one at about 170, against about 205 for every answer
  under no knowledge; the value-blind habit reads them all alike. With `pace_side="behind"`
  (`reject_reading`), only falling behind speeds the reading, and the answer in the lead is read
  as slowly as one level with the best other.
* **No question ease without the text** (`difficulty="text"`, in `settle_text` and
  `reject_reading`): the ease is Study 1's accuracy at the question, measured on readers who had
  the text, so a reader without it (no knowledge) is given the average ease.
* **A margin over the answers not yet read** (`u`, in `unread_doubt`): an unread answer counts as
  `u` rather than 0 when the leader's lead is measured, so before every answer has been read the
  leader needs `u` more to be chosen, as an answer not yet read could still turn out better.
  Real readers under no knowledge read all four answers before choosing on 91% of trials.

**Run time and caching.** The best variation, the one it builds on and the one its search starts
from take minutes per study (most of an hour on Study 1); all the variations together take hours.
So `run_variants` fits only those three (`RUN`) unless asked for more, and saves every fit's parameters, and its scores on fresh draws, under
`reports/_cache/drift_diffusion/addm/` and reads them back on a later run with the same inputs,
as `analyses/correctness_prediction/answer_hidden/cache.py`
does. The inputs are fingerprinted: the variation's settings, the number of simulated copies and
the seed, each group's or regime's trials and visits and the answer layout (by their contents),
the guesses where the values come from them, and the code that simulates, scores and fits (the
functions listed in `_code_digest`, and all of `gaze_process.py`, as they were when this module was
imported, so a kernel left running while the file changes keeps to its own code's fits). Only the
simulator a variation uses is in its fingerprint: the evidence-driven eyes (`_run_active`) or the
eyes drawn beforehand (`_run`, `_post`), so changing one keeps the fits made with the other. Any
change to these is a new fingerprint and a new fit, so an old fit can never be read back for new
inputs or new code; changing a plot or adding a variation keeps the fits already saved. The
scores on fresh draws have a fingerprint of their own (the fit's inputs and parameters, the seeds,
and `loglik_fresh`), so changing how they are scored rescores the fits without refitting them.
Only these numbers are saved: the simulated trials are rebuilt from the parameters each run,
which takes seconds per variation and comes out the same, the random numbers being seeded.
`rerun=True` fits and scores again and replaces what was saved.
"""

from __future__ import annotations

import hashlib
import inspect
import json
import time
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable, Dict, Mapping, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from numba import njit, prange
from scipy.optimize import minimize

from src.config import columns as Con
from src.config.datasets import dataset
from src.config.outputs import CACHE_ROOT
from src.lib.plotting.output import save_output
from src.explorations.drift_diffusion import gaze_process as G
from src.explorations.drift_diffusion.data import (
    CONDITION, CONDITION_ORDER, DWELL_COLS, GAZE_COLS, KEYS, LABELS, usable,
)
from src.explorations.drift_diffusion.signatures import (
    ANALYSIS, CONDITION_COLOURS, LABEL_COLOURS, _participant_mean, answer_visits, answers_long, cascade_table,
    first_last_table, gaze_bias_table, gaze_timecourse,
)

DT_MS = 10
N_STEPS = int(G.MAX_MS // DT_MS)
KNOWS = {"hunters", "gatherers", "partial knowledge"}  # A > B > C > D, by the person's own ordering
RULES = {"next": 0, "race": 1}
PD_SHAPE = 2.0     # the gamma shape of the time between deciding and pressing
PD_GAP_MS = 50     # the saccade to the chosen answer after deciding
R_KEYS = ["r2", "r3", "r4"]
LOGIT_KEYS = {"theta", "pd_p", "r2", "r3", "r4"}  # fitted on the logit scale, the rest on the log scale
NEW_KEYS = {"pd_mean", "pd_p", "gamma", "kappa", "pace_sd", "v0", "lam", "g0", "u", *R_KEYS}  # the further pieces' parameters

# Every parameter's value when it is not fitted, and where a fit starts when it is.
DEFAULTS = dict(theta=0.3, eta=0.0, collapse=0.0, pd_mean=0.0, pd_p=0.0, gamma=0.0, r2=0.75, r3=2 / 3, r4=0.5,
                kappa=0.0, pace_sd=0.0, v0=0.0, lam=0.0, g0=0.0, u=0.0)
START = dict(d=0.3, sigma=0.5, theta=0.3, eta=0.3, collapse=20.0, pd_mean=0.5, pd_p=0.5, gamma=1.0,
             r2=0.75, r3=2 / 3, r4=0.5, kappa=2.0, pace_sd=0.3, v0=2.0, lam=1.0, g0=0.5, u=0.5)
# What a simulation is scored against: decision-time bins, then whether the chosen answer's share
# of looking (quartiles), whether the last answer looked at being the chosen one, and the number of
# answer visits up to the press (quartiles) are added.
OBJECTIVES = {"choice": (10, False, False, False), "gaze": (10, True, False, False), "last": (10, False, True, False),
              "full": (5, True, True, False), "full_visits": (5, True, True, True)}
# Every fit is scored again on two further sets of simulated trials, drawn with the fit's own seeds
# plus these (`loglik_fresh`).
FRESH_SEEDS = (500_000, 900_000)

# Each variation changes one thing from `main`. `free` are fitted; the rest are held at `fixed`,
# on top of `DEFAULTS`.
BASE = dict(rule="next", gaze="generated", cut_ms=0.0, values="assumed", objective="choice",
            read_gate=False, post=False, difficulty=False, per_person=None, pace=None, pace_side="both",
            start_from=None, free=["d", "sigma"], fixed=dict(theta=0.3, eta=0.0, collapse=0.0))
VARIANTS = {
    "main": {},
    "theta_1": dict(fixed=dict(theta=1.0, eta=0.0, collapse=0.0)),
    "theta_fit": dict(free=["d", "sigma", "theta"], objective="gaze"),
    "additive": dict(free=["d", "sigma", "eta"], fixed=dict(theta=1.0, eta=0.0, collapse=0.0), objective="gaze"),
    "race": dict(rule="race"),
    "collapse": dict(free=["d", "sigma", "collapse"]),
    "replay": dict(gaze="replay"),
    "replay_trim": dict(gaze="replay", cut_ms=500.0),
    "fixed_order": dict(values="fixed_order"),
    "kr_eyes": dict(gaze="valued"),
    "kr_eyes_theta_fit": dict(gaze="valued", free=["d", "sigma", "theta"], objective="gaze"),
    # Study 2 with no-knowledge answers worth as little as a wrong one under full knowledge: does
    # gaze then matter most where the values are equal, as in the data?
    "low_none": dict(values="low_none"),
    "additive_low_none": dict(values="low_none", free=["d", "sigma", "eta"],
                              fixed=dict(theta=1.0, eta=0.0, collapse=0.0), objective="gaze"),
    # The further pieces, one at a time, then together.
    "post_decision": dict(post=True, free=["d", "sigma", "pd_mean", "pd_p"], objective="last"),
    "read_gate": dict(read_gate=True),
    "guess_values": dict(values="guess"),
    "difficulty": dict(difficulty=True, free=["d", "sigma", "gamma"]),
    "spacing": dict(free=["d", "sigma", *R_KEYS]),
    "per_person": dict(per_person="main"),
    # The read gate on its own lowers the fit wherever the answers differ in value (the one answer
    # read so far wins by default). Here `theta = 1`, so without it every answer would build up at
    # its full value before it has been read; with it the fit on choices and decision times is
    # better in every group and regime, clearly in Study 1 and full knowledge, by little more than
    # the noise in no and partial knowledge (here and in `combined_active`).
    "combined": dict(values="guess", read_gate=True, post=True, difficulty=True, objective="full",
                     free=["d", "sigma", "eta", "pd_mean", "pd_p", "gamma", *R_KEYS],
                     fixed=dict(theta=1.0, eta=0.0, collapse=0.0)),
    "combined_per_person": dict(values="guess", read_gate=True, post=True, difficulty=True, objective="full",
                                free=["d", "sigma", "eta", "pd_mean", "pd_p", "gamma", *R_KEYS],
                                fixed=dict(theta=1.0, eta=0.0, collapse=0.0), per_person="combined"),
    # Eyes driven by the evidence so far (`kappa`), on their own, with everything else, and that
    # with speed and noise per person. Beside `theta` the link between looking and choosing runs
    # both ways: looking moves the evidence (`theta` below 1) and the evidence moves the looking
    # (`kappa` above 0). `active_theta_1` leaves only the second, `active_theta_fit` lets the data
    # weigh the two.
    "active_eyes": dict(gaze="active", free=["d", "sigma", "kappa"], objective="gaze"),
    "active_theta_1": dict(gaze="active", free=["d", "sigma", "kappa"], fixed=dict(theta=1.0, eta=0.0, collapse=0.0),
                           objective="gaze"),
    "active_theta_fit": dict(gaze="active", free=["d", "sigma", "theta", "kappa"], objective="gaze"),
    "combined_active": dict(values="guess", gaze="active", read_gate=True, post=True, difficulty=True, objective="full",
                            free=["d", "sigma", "eta", "kappa", "pd_mean", "pd_p", "gamma", *R_KEYS],
                            fixed=dict(theta=1.0, eta=0.0, collapse=0.0)),
    "combined_active_per_person": dict(values="guess", gaze="active", read_gate=True, post=True, difficulty=True,
                                       objective="full",
                                       free=["d", "sigma", "eta", "kappa", "pd_mean", "pd_p", "gamma", *R_KEYS],
                                       fixed=dict(theta=1.0, eta=0.0, collapse=0.0), per_person="combined_active"),
    # A reading pace per trial on top of `combined_active`, then with speed and noise per person:
    # real readers read a slow trial slowly from its first look on, by more than the length of its
    # text explains. In `pace_looks` only the trial's looks stretch, the evidence building up per
    # second as before; in `pace_trial` the whole trial runs slower, so a slowly read trial also
    # decides later.
    "pace_looks": dict(values="guess", gaze="active", read_gate=True, post=True, difficulty=True, objective="full",
                       pace="looks", free=["d", "sigma", "eta", "kappa", "pd_mean", "pd_p", "gamma", "pace_sd", *R_KEYS],
                       fixed=dict(theta=1.0, eta=0.0, collapse=0.0)),
    "pace_looks_per_person": dict(values="guess", gaze="active", read_gate=True, post=True, difficulty=True,
                                  objective="full", pace="looks",
                                  free=["d", "sigma", "eta", "kappa", "pd_mean", "pd_p", "gamma", "pace_sd", *R_KEYS],
                                  fixed=dict(theta=1.0, eta=0.0, collapse=0.0), per_person="pace_looks"),
    "pace_trial": dict(values="guess", gaze="active", read_gate=True, post=True, difficulty=True, objective="full",
                       pace="trial", free=["d", "sigma", "eta", "kappa", "pd_mean", "pd_p", "gamma", "pace_sd", *R_KEYS],
                       fixed=dict(theta=1.0, eta=0.0, collapse=0.0)),
    "pace_trial_per_person": dict(values="guess", gaze="active", read_gate=True, post=True, difficulty=True,
                                  objective="full", pace="trial",
                                  free=["d", "sigma", "eta", "kappa", "pd_mean", "pd_p", "gamma", "pace_sd", *R_KEYS],
                                  fixed=dict(theta=1.0, eta=0.0, collapse=0.0), per_person="pace_trial"),
    # On top of `combined_active`: the evidence counted from what an answer not yet read is taken
    # to be worth (`v0`), so that an answer read and found worse than that falls below the ones
    # not yet read, instead of every answer read gaining on them; then also a reading pace set by
    # the evidence (`lam`, `g0`), so that a look at an answer clearly ahead or clearly behind ends
    # sooner and one at an answer close to the best other lasts longer; then that with speed and
    # noise per person.
    "unread_value": dict(values="guess", gaze="active", read_gate=True, post=True, difficulty=True, objective="full",
                         free=["d", "sigma", "eta", "kappa", "pd_mean", "pd_p", "gamma", "v0", *R_KEYS],
                         fixed=dict(theta=1.0, eta=0.0, collapse=0.0), start_from="combined_active"),
    "settle_reading": dict(values="guess", gaze="active", read_gate=True, post=True, difficulty=True, objective="full",
                           free=["d", "sigma", "eta", "kappa", "pd_mean", "pd_p", "gamma", "v0", "lam", "g0", *R_KEYS],
                           fixed=dict(theta=1.0, eta=0.0, collapse=0.0), start_from="combined_active"),
    "settle_reading_per_person": dict(values="guess", gaze="active", read_gate=True, post=True, difficulty=True,
                                      objective="full",
                                      free=["d", "sigma", "eta", "kappa", "pd_mean", "pd_p", "gamma", "v0", "lam", "g0",
                                            *R_KEYS],
                                      fixed=dict(theta=1.0, eta=0.0, collapse=0.0), per_person="settle_reading"),
    # On top of `settle_reading`: before every answer has been read, the leader needs a further
    # `u` over the answers not yet read, as one of them could still turn out better. Real readers
    # under no knowledge read all four answers before choosing on 91% of trials; `settle_reading`
    # on 66%, and so decides too early.
    "unread_doubt": dict(values="guess", gaze="active", read_gate=True, post=True, difficulty=True, objective="full",
                         free=["d", "sigma", "eta", "kappa", "pd_mean", "pd_p", "gamma", "v0", "lam", "g0", "u", *R_KEYS],
                         fixed=dict(theta=1.0, eta=0.0, collapse=0.0), start_from="combined_active"),
    "unread_doubt_per_person": dict(values="guess", gaze="active", read_gate=True, post=True, difficulty=True,
                                    objective="full",
                                    free=["d", "sigma", "eta", "kappa", "pd_mean", "pd_p", "gamma", "v0", "lam", "g0",
                                          "u", *R_KEYS],
                                    fixed=dict(theta=1.0, eta=0.0, collapse=0.0), per_person="unread_doubt"),
    # On top of `settle_reading`: only falling behind speeds the reading (`pace_side="behind"`),
    # the answer in the lead being read as slowly as one level with the best other, as real
    # readers under full knowledge read the right answer more slowly than the wrong ones; and the
    # question's ease, measured with the text, left out where there is no text
    # (`difficulty="text"`).
    "reject_reading": dict(values="guess", gaze="active", read_gate=True, post=True, difficulty="text",
                           pace_side="behind", objective="full",
                           free=["d", "sigma", "eta", "kappa", "pd_mean", "pd_p", "gamma", "v0", "lam", "g0", *R_KEYS],
                           fixed=dict(theta=1.0, eta=0.0, collapse=0.0), start_from="combined_active"),
    "reject_reading_per_person": dict(values="guess", gaze="active", read_gate=True, post=True, difficulty="text",
                                      pace_side="behind", objective="full",
                                      free=["d", "sigma", "eta", "kappa", "pd_mean", "pd_p", "gamma", "v0", "lam", "g0",
                                            *R_KEYS],
                                      fixed=dict(theta=1.0, eta=0.0, collapse=0.0), per_person="reject_reading"),
    # `settle_reading` with the question's ease left out where there is no text, and that with
    # speed and noise per person.
    "settle_text": dict(values="guess", gaze="active", read_gate=True, post=True, difficulty="text", objective="full",
                        free=["d", "sigma", "eta", "kappa", "pd_mean", "pd_p", "gamma", "v0", "lam", "g0", *R_KEYS],
                        fixed=dict(theta=1.0, eta=0.0, collapse=0.0), start_from="combined_active"),
    "settle_text_per_person": dict(values="guess", gaze="active", read_gate=True, post=True, difficulty="text",
                                   objective="full",
                                   free=["d", "sigma", "eta", "kappa", "pd_mean", "pd_p", "gamma", "v0", "lam", "g0",
                                         *R_KEYS],
                                   fixed=dict(theta=1.0, eta=0.0, collapse=0.0), per_person="settle_text"),
    # `combined_active` and `settle_text` fitted on choices and decision times alone
    # (`objective="choice"`), the score the variations are compared on, and these with speed and
    # noise per person. How the looking is shared and which answer is looked at last no longer
    # enter the fit, so the parameters that mostly move the eyes (`kappa`, `eta`) are only loosely
    # set by it.
    "combined_active_choice": dict(values="guess", gaze="active", read_gate=True, post=True, difficulty=True,
                                   objective="choice",
                                   free=["d", "sigma", "eta", "kappa", "pd_mean", "pd_p", "gamma", *R_KEYS],
                                   fixed=dict(theta=1.0, eta=0.0, collapse=0.0), start_from="combined_active"),
    "combined_active_choice_per_person": dict(values="guess", gaze="active", read_gate=True, post=True,
                                              difficulty=True, objective="choice",
                                              free=["d", "sigma", "eta", "kappa", "pd_mean", "pd_p", "gamma", *R_KEYS],
                                              fixed=dict(theta=1.0, eta=0.0, collapse=0.0),
                                              per_person="combined_active_choice"),
    "settle_text_choice": dict(values="guess", gaze="active", read_gate=True, post=True, difficulty="text",
                               objective="choice",
                               free=["d", "sigma", "eta", "kappa", "pd_mean", "pd_p", "gamma", "v0", "lam", "g0",
                                     *R_KEYS],
                               fixed=dict(theta=1.0, eta=0.0, collapse=0.0), start_from="combined_active_choice"),
    "settle_text_choice_per_person": dict(values="guess", gaze="active", read_gate=True, post=True, difficulty="text",
                                          objective="choice",
                                          free=["d", "sigma", "eta", "kappa", "pd_mean", "pd_p", "gamma", "v0", "lam",
                                                "g0", *R_KEYS],
                                          fixed=dict(theta=1.0, eta=0.0, collapse=0.0),
                                          per_person="settle_text_choice"),
    # `combined_active` and `settle_text` fitted with the number of answer visits added to the full
    # score (`objective="full_visits"`), and these with speed and noise per person. Fitted on
    # choices and decision times alone, `settle_text` reaches the regimes' decision times by reading
    # far faster and looking far more often than real readers; here that costs it.
    "combined_active_visits": dict(values="guess", gaze="active", read_gate=True, post=True, difficulty=True,
                                   objective="full_visits",
                                   free=["d", "sigma", "eta", "kappa", "pd_mean", "pd_p", "gamma", *R_KEYS],
                                   fixed=dict(theta=1.0, eta=0.0, collapse=0.0), start_from="combined_active"),
    "combined_active_visits_per_person": dict(values="guess", gaze="active", read_gate=True, post=True,
                                              difficulty=True, objective="full_visits",
                                              free=["d", "sigma", "eta", "kappa", "pd_mean", "pd_p", "gamma", *R_KEYS],
                                              fixed=dict(theta=1.0, eta=0.0, collapse=0.0),
                                              per_person="combined_active_visits"),
    "settle_text_visits": dict(values="guess", gaze="active", read_gate=True, post=True, difficulty="text",
                               objective="full_visits",
                               free=["d", "sigma", "eta", "kappa", "pd_mean", "pd_p", "gamma", "v0", "lam", "g0",
                                     *R_KEYS],
                               fixed=dict(theta=1.0, eta=0.0, collapse=0.0), start_from="combined_active_visits"),
    "settle_text_visits_per_person": dict(values="guess", gaze="active", read_gate=True, post=True, difficulty="text",
                                          objective="full_visits",
                                          free=["d", "sigma", "eta", "kappa", "pd_mean", "pd_p", "gamma", "v0", "lam",
                                                "g0", *R_KEYS],
                                          fixed=dict(theta=1.0, eta=0.0, collapse=0.0),
                                          per_person="settle_text_visits"),
}
# The best-scoring variation and the one it builds on.
BEST = ["settle_text", "settle_text_per_person"]
# What `run_variants` fits unless asked for more: `BEST`, after the variation its search also starts
# from.
RUN = ["combined_active", *BEST]


def spec_of(variant: str) -> dict:
    spec = {**BASE, **VARIANTS[variant]}
    spec["fixed"] = {**DEFAULTS, **spec["fixed"]}
    assert spec["pace"] in (None, "looks", "trial"), f"{variant}: no reading pace {spec['pace']!r}"
    assert spec["pace_side"] in ("both", "behind"), f"{variant}: no pace side {spec['pace_side']!r}"
    assert spec["difficulty"] in (False, True, "text"), f"{variant}: no difficulty {spec['difficulty']!r}"
    assert spec["pace"] is None or spec["gaze"] == "active", f"{variant}: a reading pace needs the evidence-driven eyes"
    assert not {"lam", "u"} & set(spec["free"]) or spec["gaze"] == "active", (
        f"{variant}: reading at the evidence's pace and the margin over unread answers need the evidence-driven eyes")
    assert spec["start_from"] is None or VARIANTS[spec["start_from"]].get("per_person") is None, (
        f"{variant}: a search can start only from a variation fitted to the whole study")
    assert not OBJECTIVES[spec["objective"]][3] or spec["gaze"] == "active", (
        f"{variant}: only the evidence-driven eyes count their visits while fitting")
    return spec


def starts_of(spec: dict, earlier: Mapping[str, float]) -> list:
    """Where the search for `spec` starts besides the grid's best point: `earlier`, the fit of the
    variation it adds parameters to (`start_from`), once with the added parameters at `START` and
    once with them at their value when not fitted (`DEFAULTS`), or 1e-6 where that is 0, which the
    log scale cannot reach. Where `spec` contains that variation, the second start scores within a
    few points of the earlier fit (on Study 1, 2.7 below it: a parameter at 1e-6 rather than 0 now
    and then moves a look by a step, which reshuffles that trial's random numbers), so the search
    cannot end further below it. Where `spec` adds no parameters (the same model fitted on another
    score), only `earlier` itself."""
    before = set(spec_of(spec["start_from"])["free"])
    added = [k for k in spec["free"] if k not in before]
    shared = {k: float(earlier[k]) for k in spec["free"] if k in before}
    if not added:
        return [shared]
    return [shared, {**shared, **{k: DEFAULTS[k] or 1e-6 for k in added}}]


# --- Caching the fits ----------------------------------------------------------------------------

CACHE_DIR = CACHE_ROOT / "drift_diffusion" / "addm"


def _table_digest(df: pd.DataFrame) -> str:
    """A fingerprint of a table's contents: its column names and every value, in order."""
    h = hashlib.sha1()
    h.update("\x1f".join(map(str, df.columns)).encode())
    h.update(pd.util.hash_pandas_object(df, index=False).to_numpy().tobytes())
    return h.hexdigest()[:16]


def _code_digest(active: bool) -> str:
    """A fingerprint of the code a fit is made by: all of `gaze_process.py`, the simulator the fit
    uses (`_run_active` and `_draw` where `active`, the evidence-driven eyes; `_run` and `_post`
    otherwise), and the functions and constants of this module that build the simulated trials,
    score and fit. The plots, the table of variations, this module's docstring and the other
    simulator are left out, so changing them keeps the saved fits; a change to anything that could
    change a fit does not."""
    h = hashlib.sha1(Path(G.__file__).read_bytes())
    simulator = [_run_active.py_func, _draw.py_func] if active else [_run.py_func, _post.py_func]
    for f in [*simulator, make_sims, valued_habit, simulate, fit, fit_per_person, _person_spec, _person_sims,
              value_parts, values_of, value_matrix, guess_values, trial_items, item_ease, _target, _cells,
              _sim_cells, _loglik, _to_params, _from_params]:
        h.update(inspect.getsource(f).encode())
    constants = dict(DT_MS=DT_MS, N_STEPS=N_STEPS, KNOWS=sorted(KNOWS), RULES=RULES, PD_SHAPE=PD_SHAPE,
                     PD_GAP_MS=PD_GAP_MS, R_KEYS=R_KEYS, LOGIT_KEYS=sorted(LOGIT_KEYS), NEW_KEYS=sorted(NEW_KEYS),
                     DEFAULTS=DEFAULTS, START=START, OBJECTIVES=OBJECTIVES)
    h.update(json.dumps(constants, sort_keys=True).encode())
    return h.hexdigest()[:16]


def _cached(name: str, inputs: Mapping[str, Any], compute: Callable[[], Any], *, rerun: bool, verbose: bool) -> Any:
    """`compute()`, saved under `name` and the fingerprint of `inputs`, or what an earlier call
    with the same inputs saved. Beside each pickle a JSON names what it was made from."""
    blob = json.dumps(inputs, sort_keys=True)
    path = CACHE_DIR / f"{name}__{hashlib.sha1(blob.encode()).hexdigest()[:12]}.pkl"
    if path.exists() and not rerun:
        if verbose:
            print(f"  [cache] {name}: read {path.name}")
        return pd.read_pickle(path)
    start = time.perf_counter()
    result = compute()
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    pd.to_pickle(result, path)
    path.with_suffix(".json").write_text(json.dumps(inputs, sort_keys=True, indent=1), encoding="utf-8")
    if verbose:
        print(f"  [cache] {name}: saved {path.name}, made in {(time.perf_counter() - start) / 60:.1f} min")
    return result


# --- Values --------------------------------------------------------------------------------

@lru_cache(maxsize=1)
def _guess_counts() -> pd.DataFrame:
    """How many Prolific guessers chose each answer (A-D) of each question (`question_key`), from
    `guess.tsv` as `explorations/guessability/pooled.py` matches it to the experiment."""
    from src.explorations.guessability import pooled as P
    g, _ = P.matched_guesses("guess", P.experiment_texts())
    return g.groupby([P.QUESTION_KEY, "chosen_label"]).size().unstack(fill_value=0).reindex(columns=LABELS, fill_value=0)


def guess_values(items: pd.Series) -> np.ndarray:
    """No-knowledge values from the guesses: 10 times each answer's smoothed share of the guesses
    at that question, `(n + 1) / (N + 4)`, so 2.5 each where nobody guessed it."""
    from src.explorations.guessability.pooled import question_key
    counts = _guess_counts().reindex(question_key(items.reset_index(drop=True))).fillna(0).to_numpy()
    return 10 * (counts + 1) / (counts.sum(axis=1, keepdims=True) + 4)


def value_parts(trials: pd.DataFrame, structure: str):
    """The values of every usable trial of `trials`, in order, as two parts: `rank` (n x 4), each
    answer's place in the person's own ordering (0 for the top) where the values are ranked
    (Study 1, partial knowledge) and -1 elsewhere, and `base` (n x 4), the values of the other
    trials. `values_of` turns them into values."""
    if structure not in ("assumed", "fixed_order", "low_none", "guess"):
        raise ValueError(f"no value structure {structure!r}")
    tr = usable(trials).reset_index(drop=True)
    rank = np.full((len(tr), 4), -1)
    base = np.zeros((len(tr), 4))
    none = (tr[CONDITION] == "no knowledge").to_numpy()
    if none.any():
        base[none] = guess_values(tr.loc[none, "item"]) if structure == "guess" else (1.0 if structure == "low_none" else 2.5)
    for i, (cond, chosen) in enumerate(zip(tr[CONDITION], tr["chosen"])):
        if cond in KNOWS:
            order = LABELS if structure == "fixed_order" else [chosen] + [l for l in LABELS if l != chosen]
            rank[i, [LABELS.index(l) for l in order]] = [0, 1, 2, 3]
        elif cond == "full knowledge":
            base[i] = [4.0, 1.0, 1.0, 1.0]
        elif cond != "no knowledge":
            raise ValueError(f"no value structure for {cond!r}")
    return rank, base


def values_of(rank: np.ndarray, base: np.ndarray, p: dict) -> np.ndarray:
    """The values: the ranked answers worth 4, `4 r2`, `4 r2 r3`, `4 r2 r3 r4`, the rest `base`."""
    ladder = 4.0 * np.cumprod([1.0, p["r2"], p["r3"], p["r4"]])
    return np.ascontiguousarray(np.where(rank >= 0, ladder[np.maximum(rank, 0)], base))


def value_matrix(trials: pd.DataFrame, structure: str) -> np.ndarray:
    """The four answers' values (A-D) on every usable trial of `trials`, in order, with the
    ranked ones at 4, 3, 2, 1."""
    return values_of(*value_parts(trials, structure), DEFAULTS)


def trial_items(trials: pd.DataFrame, dataset_key: str) -> pd.DataFrame:
    """`trials` with each trial's question (`item`, its `text_id_with_q`)."""
    items = pd.read_csv(dataset(dataset_key).trials, usecols=[*KEYS, Con.TEXT_ID_WITH_Q_COLUMN],
                        dtype={Con.PARTICIPANT_ID: str}).rename(columns={Con.TEXT_ID_WITH_Q_COLUMN: "item"})
    out = trials.merge(items, on=KEYS, how="left")
    assert out["item"].notna().all(), f"{dataset_key}: a trial without its question"
    return out


def item_ease(trials: pd.DataFrame, dataset_key: str) -> np.ndarray:
    """How easy each usable trial's question was, from Study 1's accuracy at it, `(k + 1) /
    (n + 2)`: from the other group on Study 1, from all of Study 1 on Study 2. Divided by its
    mean over `trials`, so the average trial keeps `d`."""
    l1 = pd.read_csv(dataset("l1").trials, usecols=[Con.TEXT_ID_WITH_Q_COLUMN, Con.QUESTION_PREVIEW_COLUMN,
                                                    Con.IS_CORRECT_COLUMN]).rename(columns={Con.TEXT_ID_WITH_Q_COLUMN: "item"})
    tr = usable(trials).reset_index(drop=True)
    if dataset_key == "l1":
        acc = l1.groupby(["item", Con.QUESTION_PREVIEW_COLUMN])[Con.IS_CORRECT_COLUMN].agg(["sum", "size"]).reset_index()
        own = tr[CONDITION].map({"hunters": True, "gatherers": False})
        assert own.notna().all(), "a Study 1 trial outside hunters and gatherers"
        key = pd.DataFrame({"item": tr["item"], Con.QUESTION_PREVIEW_COLUMN: ~own.astype(bool)})
        m = key.merge(acc, on=["item", Con.QUESTION_PREVIEW_COLUMN], how="left")
    else:
        acc = l1.groupby("item")[Con.IS_CORRECT_COLUMN].agg(["sum", "size"]).reset_index()
        m = tr[["item"]].merge(acc, on="item", how="left")
    assert m["size"].notna().all(), f"{dataset_key}: a question nobody in Study 1 answered"
    ease = ((m["sum"] + 1) / (m["size"] + 2)).to_numpy()
    return ease / ease.mean()


# --- The simulator ---------------------------------------------------------------------------

@njit(parallel=True, cache=True)
def _run(code, start, end, offsets, values, dscale, d, theta, eta, sigma, collapse, rule, read_gate, dt, n_steps,
         seeds):
    """One decision per sequence of visits. `code` 0-3 is the answer looked at (A-D), 4 the
    question; `start`/`end` are steps; `dscale` multiplies `d` per trial. With `read_gate` an
    answer stays at 0 until its first visit and cannot be chosen before it. Returns the choice
    (-1: none by `n_steps`), the step the evidence crosses, and the steps spent on each answer up
    to it."""
    n = offsets.size - 1
    choice = np.full(n, -1, np.int64)
    rt = np.full(n, n_steps, np.int64)
    dwell = np.zeros((n, 4), np.int64)
    sq = np.sqrt(dt)
    for i in prange(n):
        np.random.seed(seeds[i])
        e = np.zeros(4)
        read = np.full(4, not read_gate)
        dd = d * dscale[i]
        done = False
        for k in range(offsets[i], offsets[i + 1]):
            c = code[k]
            if c > 3:
                continue
            read[c] = True
            for s in range(start[k], min(end[k], n_steps)):
                dwell[i, c] += 1
                for j in range(4):
                    # One draw per answer and step whether it is read or not, so the random
                    # numbers stay the same with and without the read gate.
                    z = np.random.standard_normal()
                    if read[j]:
                        mu = dd * values[i, j] + eta if j == c else theta * dd * values[i, j]
                        e[j] += mu * dt + sigma * sq * z
                bound = 1.0 if collapse <= 0.0 else 1.0 / (1.0 + (s + 1) * dt / collapse)
                best = -1
                for j in range(4):
                    if read[j] and (best < 0 or e[j] > e[best]):
                        best = j
                if rule == 0:
                    second = -1e300
                    for j in range(4):
                        if j != best:
                            other = e[j] if read[j] else 0.0
                            if other > second:
                                second = other
                    lead = e[best] - second
                else:
                    lead = e[best]
                if lead >= bound:
                    choice[i] = best
                    rt[i] = s + 1
                    done = True
                    break
            if done:
                break
    return choice, rt, dwell


@njit(parallel=True, cache=True)
def _post(code, start, end, offsets, choice, cross, press, confirm, gap):
    """The looking from the decision to the press. Where `confirm`, the eyes go to the chosen
    answer at the crossing (after `gap` steps, unless already on it) and stay until the press;
    elsewhere the visits carry on until the press. Returns the steps on each answer up to the
    press and the last answer looked at before it (-1: none)."""
    n = offsets.size - 1
    dwell = np.zeros((n, 4), np.int64)
    last = np.full(n, -1, np.int64)
    for i in prange(n):
        if choice[i] < 0:
            continue
        cut = cross[i] if confirm[i] else press[i]
        on_chosen = False
        for k in range(offsets[i], offsets[i + 1]):
            if start[k] >= cut:
                break
            c = code[k]
            if c > 3:
                continue
            stop = min(end[k], cut)
            if stop > start[k]:
                dwell[i, c] += stop - start[k]
            last[i] = c
            on_chosen = c == choice[i] and end[k] >= cut
        if confirm[i]:
            ch = choice[i]
            if on_chosen:
                dwell[i, ch] += press[i] - cross[i]
                last[i] = ch
            elif press[i] > cross[i] + gap:
                dwell[i, ch] += press[i] - cross[i] - gap
                last[i] = ch
    return dwell, last


@njit(cache=True)
def _draw(p):
    """One draw from the probabilities `p` (summing to 1)."""
    u = np.random.random()
    acc = 0.0
    for k in range(p.size - 1):
        acc += p[k]
        if u < acc:
            return k
    return p.size - 1


@njit(parallel=True, cache=True)
def _run_active(letters, values, dscale, d, theta, eta, sigma, collapse, rule, read_gate, kappa, lam, g0, behind, u,
                first, trans, pool, pool_off, gaps, look_scale, wait, confirm, gap_steps, dt, dt_ms, n_steps, seeds,
                offsets, vs, v0, v1):
    """The decision and the eyes together. After each visit the next place is drawn from the
    habit's probabilities (`trans`, by place and number of answers seen), and the chance of going
    to an answer at all is kept, but it is shared out among the answers in proportion to the
    habit's probabilities times `exp(kappa * evidence)`: the answers ahead are looked at more. The
    visit lengths are drawn from the real ones brought to a reference text length (`pool`) and
    stretched to the text at the place looked at (`look_scale`, n x 5 x 2: place, first visit or
    return), and the gaps from the real ones (`gaps`), so `kappa = 0` is the value-blind habit.
    After the crossing nothing accumulates, and the press comes `wait` steps
    later, the eyes going to the chosen answer where `confirm` and carrying on as before
    elsewhere.

    With `read_gate`, as in `_run`, an answer stays at 0 until its first visit and cannot be
    chosen before it. Such an answer has no evidence yet, so the evidence shares out only the
    chance of going to the answers already read; when an unread one is read stays the habit's.

    With `lam` above 0, a look at an answer before the decision is read at a pace set by the
    evidence: the habit's look length is used up at `exp(lam * (g - g0))` times the clock, `g`
    being how far the answer looked at is from the best of the others (an unread one counting as
    0). A look at an answer close to the best other lasts longer than the habit's, one at an
    answer clearly ahead or clearly behind ends sooner. With `behind`, `g` is only how far the
    answer is behind the best other (0 when it is ahead): an answer falling behind is read faster,
    the one in the lead as slowly as one level with the best other. `lam = 0` is the habit's pace.

    With the read gate, an answer not yet read counts as `u` rather than 0 when the leader's lead
    over the best other is measured: before every answer has been read, the leader needs `u` more
    to be chosen. `u = 0` is `_run`'s rule.

    Returns the choice (-1: none by `n_steps`), the crossing and the press (steps), the steps on
    each answer up to the press and the last answer looked at (zeros and -1 with no decision, as
    `_post`), and the number of visits up to the press, to any place and to the answers. Given
    `offsets` (n + 1), the visits are also written down from `offsets[i]` on: place 0-4 (`vs`),
    start and end in steps (`v0`, `v1`); a first call with empty arrays counts them, a second with
    the same seeds writes them."""
    n = letters.shape[0]
    record = offsets.size > 0
    choice = np.full(n, -1, np.int64)
    cross = np.full(n, n_steps, np.int64)
    press = np.full(n, n_steps, np.int64)
    dwell = np.zeros((n, 4), np.int64)
    last = np.full(n, -1, np.int64)
    nv = np.zeros(n, np.int64)
    na = np.zeros(n, np.int64)
    sq = np.sqrt(dt)
    for i in prange(n):
        np.random.seed(seeds[i])
        e = np.zeros(4)
        read = np.full(4, not read_gate)  # by letter: has evidence
        steer = np.zeros(4, np.bool_)     # by place: an answer the evidence steers the next look to or from
        p = np.empty(5)
        seen = np.zeros(4, np.bool_)
        seen_q = False
        n_seen = 0
        dd = d * dscale[i]
        s = _draw(first)
        t_ms = 0.0
        decided = False
        stop = n_steps  # the press, once decided
        while True:
            ret = seen_q if s == 0 else seen[s - 1]
            k = 2 * s + (1 if ret else 0)
            dur = pool[pool_off[k] + np.random.randint(0, pool_off[k + 1] - pool_off[k])] * look_scale[i, s, 1 if ret else 0]
            a = int(t_ms // dt_ms)
            b = int((t_ms + dur) // dt_ms)
            if a >= stop:
                break
            end = min(b, stop)
            then = -1  # the start of the look at the chosen answer after deciding, if there is one
            paced = False  # this look read at the evidence's pace (`lam`), ending at `t_end` ms
            t_end = 0.0
            if s == 0:
                seen_q = True
            else:
                if not seen[s - 1]:
                    seen[s - 1] = True
                    n_seen += 1
                if not decided:
                    c = letters[i, s - 1]
                    read[c] = True
                    paced = lam != 0.0
                    # With `paced`: the ms of the habit's look still to read, counted from the start
                    # of the step the look begins in, as at the habit's pace a look covers the steps
                    # that end before it does.
                    left = t_ms + dur - a * dt_ms
                    pace = 1.0
                    step = a
                    while step < n_steps and (paced or step < b):
                        if paced:
                            # The evidence as the step begins sets its pace; the step is read only
                            # if the look has that much left.
                            rival = -1e300
                            for j in range(4):
                                if j != c:
                                    other = e[j] if read[j] else 0.0
                                    if other > rival:
                                        rival = other
                            g = rival - e[c] if behind else abs(e[c] - rival)
                            pace = np.exp(lam * (max(g, 0.0) - g0))
                            if left < dt_ms * pace:
                                break
                            left -= dt_ms * pace
                        for j in range(4):
                            # One draw per answer and step whether it is read or not, as in `_run`.
                            z = np.random.standard_normal()
                            if read[j]:
                                mu = dd * values[i, j] + eta if j == c else theta * dd * values[i, j]
                                e[j] += mu * dt + sigma * sq * z
                        bound = 1.0 if collapse <= 0.0 else 1.0 / (1.0 + (step + 1) * dt / collapse)
                        best = -1
                        for j in range(4):
                            if read[j] and (best < 0 or e[j] > e[best]):
                                best = j
                        if rule == 0:
                            second = -1e300
                            for j in range(4):
                                if j != best:
                                    other = e[j] if read[j] else u
                                    if other > second:
                                        second = other
                            lead = e[best] - second
                        else:
                            lead = e[best]
                        if lead >= bound:
                            decided = True
                            choice[i] = best
                            cross[i] = step + 1
                            stop = step + 1 + wait[i]
                            break
                        step += 1
                    if paced:
                        # The look ends where its reading runs out, the part of a step left over
                        # read at the pace it was going; if the decision came first, the rest goes
                        # at the habit's pace, as nothing accumulates after it. With `lam` near 0
                        # this is the habit's look.
                        if decided:
                            b = cross[i] + int(left // dt_ms)
                            t_end = cross[i] * dt_ms + left
                        else:
                            b = step
                            t_end = step * dt_ms + left / pace
                        end = min(b, stop)
                    if decided:
                        end = min(b, stop)
                        if confirm[i]:
                            # The eyes go to the chosen answer until the press: this visit carries
                            # on if it is on it, and otherwise ends here and a saccade follows.
                            if c == choice[i]:
                                end = stop
                            else:
                                end = cross[i]
                                if stop > cross[i] + gap_steps:
                                    then = cross[i] + gap_steps
            for w in range(2):
                if w == 0:
                    place, w0, w1 = s, a, end
                elif then >= 0:
                    place, w0, w1 = 0, then, stop
                    for q in range(4):
                        if letters[i, q] == choice[i]:
                            place = q + 1
                else:
                    break
                if record:
                    vs[offsets[i] + nv[i]] = place
                    v0[offsets[i] + nv[i]] = w0
                    v1[offsets[i] + nv[i]] = w1
                nv[i] += 1
                if place > 0:
                    na[i] += 1
                    dwell[i, letters[i, place - 1]] += w1 - w0
                    last[i] = letters[i, place - 1]
            if decided and (confirm[i] or b >= stop):
                break
            if paced:
                t_ms = t_end + gaps[np.random.randint(0, gaps.size)]
            else:
                t_ms += dur + gaps[np.random.randint(0, gaps.size)]
            if int(t_ms // dt_ms) >= stop:
                break
            for q in range(5):
                p[q] = trans[s, n_seen, q]
            if kappa != 0.0:
                # The answers that can be looked at next and have evidence; their chance in all is
                # kept and shared out by the evidence, weighed against the best of them so that at
                # least one weight is 1 and none underflows to nothing.
                mass = 0.0
                top = -1e300
                for q in range(4):
                    steer[q] = p[q + 1] > 0.0 and read[letters[i, q]]
                    if steer[q]:
                        mass += p[q + 1]
                        if e[letters[i, q]] > top:
                            top = e[letters[i, q]]
                if mass > 0.0:
                    wsum = 0.0
                    for q in range(4):
                        if steer[q]:
                            p[q + 1] *= np.exp(kappa * (e[letters[i, q]] - top))
                            wsum += p[q + 1]
                    for q in range(4):
                        if steer[q]:
                            p[q + 1] *= mass / wsum
            s = _draw(p)
        if decided:
            press[i] = stop
        else:
            dwell[i, :] = 0
            last[i] = -1
    return choice, cross, press, dwell, last, nv, na


def valued_habit(trials: pd.DataFrame, visits: pd.DataFrame, layout: pd.DataFrame, values: str) -> dict:
    """The reading habit conditioned on the answers' values (`kr_eyes`), learned from the visits of
    every usable trial of `trials` with the values `values` gives them."""
    tr = usable(trials).reset_index(drop=True)
    place_values = np.take_along_axis(value_matrix(tr, values), G.letter_of_place(tr, layout), axis=1)
    pv = pd.DataFrame(place_values, columns=G.STATES[1:]).assign(**{k: tr[k].to_numpy() for k in KEYS})
    return G.fit_habit(visits.merge(tr[KEYS], on=KEYS), pv)


def make_sims(trials: pd.DataFrame, visits: pd.DataFrame, layout: pd.DataFrame, habit: dict, *, n_reps: int,
              gaze: str, cut_ms: float, values: str, seed: int) -> dict:
    """`n_reps` simulated copies of every usable trial of `trials` (one group or regime): their
    gaze, as steps for `_run`, its looks stretched to the text at each place; the letters at each
    place, the values (as `value_parts`), each trial's question ease if `trials` carries it
    (`ease`), the draws behind the stage between deciding and pressing, and the random seeds. For
    the evidence-driven eyes, drawn in the simulator, how much each look is stretched instead
    (`look_scale`). With `gaze="valued"`, `habit` is the value-conditioned habit
    (`valued_habit`)."""
    tr = usable(trials).reset_index(drop=True)
    n = len(tr)
    rng = np.random.default_rng(seed)
    words = np.tile(G.place_words(tr, layout), (n_reps, 1))  # the text at each place, per simulated trial
    if gaze == "generated":
        vis = G.generate(habit, n * n_reps, rng, words=words)
    elif gaze == "valued":
        # Sequences generated with each mirrored trial's values at each place.
        place_values = np.take_along_axis(value_matrix(tr, values), G.letter_of_place(tr, layout), axis=1)
        vis = G.generate(habit, n * n_reps, rng, words=words, place_values=np.tile(place_values, (n_reps, 1)))
    elif gaze == "replay":
        vis = pd.concat([G.replay(visits, tr, habit, rng, words=words[:n], cut_ms=cut_ms)
                         .assign(seq=lambda x, r=r: x["seq"] + r * n) for r in range(n_reps)], ignore_index=True)
    elif gaze == "active":
        vis = None  # drawn inside the simulator, as the evidence comes in (`_run_active`)
    else:
        raise ValueError(gaze)
    mirror = np.tile(np.arange(n), n_reps)
    letters = G.letter_of_place(tr, layout)[mirror]
    steps = dict(code=None, start=None, end=None, offsets=None)
    if vis is not None:
        vis = vis.sort_values(["seq", "start"], kind="stable").reset_index(drop=True)
        seq = vis["seq"].to_numpy()
        st = vis["state"].to_numpy()
        steps = dict(
            code=np.where(st == G.QUESTION, 4, letters[seq, np.maximum(st - 1, 0)]).astype(np.int64),
            start=(vis["start"].to_numpy() // DT_MS).astype(np.int64),
            end=(vis["end"].to_numpy() // DT_MS).astype(np.int64),
            offsets=np.searchsorted(seq, np.arange(n * n_reps + 1)).astype(np.int64),
        )
    rank, base = value_parts(tr, values)
    # Drawn from their own generator, after the gaze, so the gaze is the same as without them.
    post_rng = np.random.default_rng(seed + 7_919)
    return {
        "trials": tr, "mirror": mirror, "letters": np.ascontiguousarray(letters), "visits": vis, "habit": habit,
        **steps, "habit_arrays": G.habit_arrays(habit) if gaze == "active" else None,
        "look_scale": G.look_scale(habit, words) if gaze == "active" else None,
        "rank": rank[mirror], "base": base[mirror],
        "ease": tr["ease"].to_numpy(float)[mirror] if "ease" in tr else np.ones(n * n_reps),
        "text": (tr[CONDITION] != "no knowledge").to_numpy()[mirror],  # read with the text
        "pd_draw": post_rng.gamma(PD_SHAPE, 1 / PD_SHAPE, n * n_reps),  # mean 1, scaled by pd_mean
        "pd_u": post_rng.random(n * n_reps),                              # below pd_p: look at the chosen answer
        "pace_z": post_rng.standard_normal(n * n_reps),                   # the reading pace, exp(pace_sd * pace_z)
        "seeds": (seed * 1_000_003 + np.arange(n * n_reps)).astype(np.int64),
    }


def simulate(sims: dict, p: dict, spec: dict, *, visits: bool = False) -> dict:
    """The decisions of every simulated trial under parameters `p` and the pieces `spec` turns
    on: the choice, the press (`rt_ms`), the crossing (`cross_ms`), the time on each answer up to
    the press, the last answer looked at before it, and whether the eyes went to the chosen
    answer after deciding (`confirm`). With the evidence-driven eyes the visits are made by the
    simulation itself; `visits=True` writes them down as well (`visit_steps`, in steps, to be
    multiplied by `stretch`, the reading pace where the whole trial slows), which `sim_tables`
    needs and the fit does not."""
    n = len(sims["seeds"])
    dscale = sims["ease"] ** p["gamma"] if spec["difficulty"] else np.ones(n)
    if spec["difficulty"] == "text":
        # The ease is Study 1's accuracy at the question, with the text; a reader without the text
        # (no knowledge) gets the average.
        dscale = np.where(sims["text"], dscale, 1.0)
    if spec["gaze"] == "active":
        wait =(np.round(p["pd_mean"] * sims["pd_draw"] * 1000 / DT_MS).astype(np.int64) if spec["post"]
                else np.zeros(n, np.int64))
        confirm = sims["pd_u"] < p["pd_p"] if spec["post"] else np.zeros(n, bool)
        h = sims["habit_arrays"]
        # A reading pace per trial: its looks (`looks`), or the whole trial (`trial`), run
        # exp(pace_sd * pace_z) times slower, so a typical trial keeps its timing.
        pace = np.exp(p["pace_sd"] * sims["pace_z"]) if spec["pace"] else None
        scale = sims["look_scale"] * pace[:, None, None] if spec["pace"] == "looks" else sims["look_scale"]
        args = (sims["letters"], values_of(sims["rank"], sims["base"], p) - p["v0"], np.ascontiguousarray(dscale),
                float(p["d"]), float(p["theta"]), float(p["eta"]), float(p["sigma"]), float(p["collapse"]),
                RULES[spec["rule"]], bool(spec["read_gate"]), float(p["kappa"]), float(p["lam"]), float(p["g0"]),
                spec["pace_side"] == "behind", float(p["u"]),
                h["first"], h["trans"], h["pool"],
                h["pool_off"], h["gaps"], np.ascontiguousarray(scale),
                wait, confirm, PD_GAP_MS // DT_MS, DT_MS / 1000, float(DT_MS), N_STEPS, sims["seeds"])
        none = np.zeros(0, np.int64)
        choice, cross, press, dwell, last, nv, na = _run_active(*args, none, none, none, none)
        out = {"choice": choice, "rt_ms": press * DT_MS, "cross_ms": cross * DT_MS, "dwell_ms": dwell * DT_MS,
               "last": last, "confirm": confirm, "stretch": np.ones(n), "n_answer_visits": na}
        if spec["pace"] == "trial":
            # The simulated trial's timeline stretched: its looks, gaps, evidence and the stage
            # after deciding alike, the choice and the order of the looks as they were.
            out.update(rt_ms=out["rt_ms"] * pace, cross_ms=out["cross_ms"] * pace,
                       dwell_ms=out["dwell_ms"] * pace[:, None], stretch=pace)
        if visits:
            # The same trials again, with the same random numbers, now writing their visits down.
            offsets = np.concatenate([[0], np.cumsum(nv)]).astype(np.int64)
            vs, v0, v1 = (np.empty(offsets[-1], np.int64) for _ in range(3))
            again = _run_active(*args, offsets, vs, v0, v1)
            assert all(np.array_equal(x, y) for x, y in zip(again, (choice, cross, press, dwell, last, nv, na))), (
                "the second pass of the evidence-driven eyes did not repeat the first")
            out["visit_steps"] = (offsets, vs, v0, v1)
        return out
    choice, cross, _ = _run(sims["code"], sims["start"], sims["end"], sims["offsets"],
                            values_of(sims["rank"], sims["base"], p) - p["v0"], np.ascontiguousarray(dscale),
                            float(p["d"]), float(p["theta"]), float(p["eta"]), float(p["sigma"]),
                            float(p["collapse"]), RULES[spec["rule"]], bool(spec["read_gate"]), DT_MS / 1000,
                            N_STEPS, sims["seeds"])
    if spec["post"]:
        wait = np.round(p["pd_mean"] * sims["pd_draw"] * 1000 / DT_MS).astype(np.int64)
        press = np.where(choice >= 0, cross + wait, cross)
        confirm = sims["pd_u"] < p["pd_p"]
    else:
        press, confirm = cross, np.zeros(n, bool)
    dwell, last = _post(sims["code"], sims["start"], sims["end"], sims["offsets"], choice, cross, press, confirm,
                        PD_GAP_MS // DT_MS)
    return {"choice": choice, "rt_ms": press * DT_MS, "cross_ms": cross * DT_MS, "dwell_ms": dwell * DT_MS,
            "last": last, "confirm": confirm}


# --- The objective and the fit ----------------------------------------------------------------

def with_visit_dwell(trials: pd.DataFrame, visits: pd.DataFrame) -> pd.DataFrame:
    """`trials` with the dwell on each answer, the gaze shares and the number of answer visits
    (`n_answer_visits`) recomputed from visits, as the simulations count them."""
    v = visits[visits["area"] != Con.QUESTION_AREA]
    dw = (v.assign(t=v["end"] - v["start"], label=v["area"].str.removeprefix(Con.ANSWER_PREFIX))
          .pivot_table(index=KEYS, columns="label", values="t", aggfunc="sum", fill_value=0)
          .reindex(columns=LABELS, fill_value=0).add_prefix("dwell_").reset_index())
    out = trials.drop(columns=[*DWELL_COLS, *GAZE_COLS]).merge(dw, on=KEYS, how="left")
    out = out.merge(v.groupby(KEYS).size().rename("n_answer_visits").reset_index(), on=KEYS, how="left")
    # A trial with no visit to an answer has no dwell on any and no answer visits.
    out[[*DWELL_COLS, "n_answer_visits"]] = out[[*DWELL_COLS, "n_answer_visits"]].fillna(0)
    total = out[DWELL_COLS].sum(axis=1)
    for dcol, gcol in zip(DWELL_COLS, GAZE_COLS):
        out[gcol] = out[dcol] / total.where(total > 0)
    return out


def _target(tr: pd.DataFrame, objective: str) -> dict:
    """What a simulation is scored against for one group or regime (`OBJECTIVES`): the
    decision-time bins, the chosen-answer gaze-share quartiles, whether the last answer looked at
    is the chosen one, the quartiles of the number of answer visits, and each real trial's cell."""
    n_rt, use_share, use_last, use_visits = OBJECTIVES[objective]
    rt = tr["decision_ms"].to_numpy(float)
    lab = tr["chosen"].map({l: i for i, l in enumerate(LABELS)}).to_numpy()
    share = tr[GAZE_COLS].to_numpy()[np.arange(len(tr)), lab] if use_share else None
    last = (tr["last_answer"] == tr["chosen"]).to_numpy().astype(int) if use_last else None
    visits = tr["n_answer_visits"].to_numpy() if use_visits else None
    t = {"edges": np.quantile(rt, np.linspace(1 / n_rt, 1 - 1 / n_rt, n_rt - 1)), "n_rt": n_rt,
         "g_edges": np.quantile(share, [0.25, 0.5, 0.75]) if use_share else np.zeros(0), "n_l": 2 if use_last else 1,
         "v_edges": np.quantile(visits, [0.25, 0.5, 0.75]) if use_visits else np.zeros(0)}
    t["n_g"] = len(t["g_edges"]) + 1
    t["n_v"] = len(t["v_edges"]) + 1
    t["n_cells"] = 4 * n_rt * t["n_g"] * t["n_l"] * t["n_v"] + 1
    t["cells"] = _cells(lab, rt, share, last, t, visits)
    return t


def _cells(label, rt_ms, share, last, t, visits=None) -> np.ndarray:
    """The cell of each trial: chosen letter x decision-time bin (x chosen-answer share quartile)
    (x last answer looked at is the chosen one) (x answer-visit quartile); the last cell holds
    simulated trials with no decision. The number of visits takes whole values, so two of its
    quartiles can coincide, leaving a bin that neither the data nor the simulations reach."""
    rt_bin = np.searchsorted(t["edges"], rt_ms, side="right")
    g_bin = np.zeros(len(label), int) if share is None else np.searchsorted(t["g_edges"], share, side="right")
    l_bin = np.zeros(len(label), int) if last is None else last
    v_bin = np.zeros(len(label), int) if visits is None else np.searchsorted(t["v_edges"], visits, side="right")
    cell = (((label * t["n_rt"] + rt_bin) * t["n_g"] + g_bin) * t["n_l"] + l_bin) * t["n_v"] + v_bin
    return np.where(label < 0, t["n_cells"] - 1, cell)


def _sim_cells(out: dict, t: dict, objective: str) -> np.ndarray:
    _, use_share, use_last, use_visits = OBJECTIVES[objective]
    share = None
    if use_share:
        dw = out["dwell_ms"]
        tot = dw.sum(axis=1)
        pick = np.maximum(out["choice"], 0)
        share = np.where(tot > 0, dw[np.arange(len(dw)), pick] / np.maximum(tot, 1), 0.0)
    last = (out["last"] == out["choice"]).astype(int) if use_last else None
    visits = out["n_answer_visits"] if use_visits else None
    return _cells(out["choice"], out["rt_ms"], share, last, t, visits)


def _loglik(t: dict, sim_cells: np.ndarray) -> float:
    counts = np.bincount(sim_cells, minlength=t["n_cells"])
    p = (counts + 0.5) / (counts.sum() + 0.5 * t["n_cells"])
    return float(np.log(p[t["cells"]]).sum())


def _to_params(x, free, fixed) -> dict:
    p = dict(fixed)
    for k, v in zip(free, x):
        p[k] = 1 / (1 + np.exp(-v)) if k in LOGIT_KEYS else np.exp(v)
    return p


def _from_params(p, free) -> np.ndarray:
    return np.array([np.log(p[k] / (1 - p[k])) if k in LOGIT_KEYS else np.log(p[k]) for k in free])


def fit(spec: dict, sims: Dict[str, dict], data: Dict[str, pd.DataFrame], starts=()) -> dict:
    """Fit the free parameters of `spec` to the groups or regimes in `data` (one set of
    parameters for all of them; pass one at a time for one fit each). `sims` holds each one's
    simulated copies. The search runs from the best point of a grid over `d` and `sigma` and from
    each of `starts` (parameter values, the rest taken from `START`), and the best end point is
    kept. Returns the parameters, the log-likelihood on the fitted objective and on the
    choice-and-time objective, the number of free parameters, where each search ended
    (`loglik_by_start`, the grid's first) and the evaluations of all the searches together."""
    targets = {c: _target(data[c], spec["objective"]) for c in data}
    base = {c: _target(data[c], "choice") for c in data} if spec["objective"] != "choice" else targets
    free, fixed = spec["free"], {**START, **spec["fixed"]}
    fixed = {k: v for k, v in fixed.items() if k not in free}

    def by_cond(p, tg, objective):
        return {c: _loglik(tg[c], _sim_cells(simulate(sims[c], p, spec), tg[c], objective)) for c in data}

    def nll(x):
        return -sum(by_cond(_to_params(x, free, fixed), targets, spec["objective"]).values())

    best = None
    for d in np.geomspace(0.02, 3.0, 6):
        for s in np.geomspace(0.08, 2.0, 6):
            x0 = _from_params({**START, **fixed, "d": d, "sigma": s}, free)
            f0 = nll(x0)
            if best is None or f0 < best[1]:
                best = (x0, f0)
    # Nelder-Mead's default iteration cap (200 per parameter) grows with the number of parameters;
    # 250 suffices for two or three, and the combined fits with nine get their default.
    maxiter = 250 if len(free) <= 3 else 200 * len(free)

    def search(x0):
        options = dict(xatol=1e-3, fatol=0.1, maxiter=maxiter)
        if NEW_KEYS & set(free):
            # Nelder-Mead's own first simplex steps 5% of each coordinate, and 0.00025 where it is 0
            # (pd_p = 0.5, gamma = 1, r4 = 0.5 on their scales): too small to change any simulated
            # count, so those parameters would never move. Steps of at least 0.3 here; the earlier
            # variations keep the default, so their fits are unchanged.
            steps = np.maximum(0.05 * np.abs(x0), 0.3)
            options["initial_simplex"] = np.vstack([x0, x0 + np.diag(steps)])
        return minimize(nll, x0, method="Nelder-Mead", options=options)

    runs = [search(best[0])] + [search(_from_params({**START, **fixed, **s}, free)) for s in starts]
    res = min(runs, key=lambda r: r.fun)
    p = _to_params(res.x, free, fixed)
    return {**{k: p[k] for k in ["d", "sigma", *DEFAULTS]},
            "loglik": -res.fun, "loglik_choice_time": by_cond(p, base, "choice"),
            "n_free": len(free), "nm_success": bool(res.success), "nm_evals": sum(r.nfev for r in runs),
            "loglik_by_start": " | ".join(f"{-r.fun:.1f}" for r in runs)}


# --- Simulated trials as tables -----------------------------------------------------------------

def sim_tables(sims: dict, out: dict, condition: str) -> Dict[str, pd.DataFrame]:
    """The simulated trials in the data's forms: a trial table as `data.load_trials` gives and
    visit rows as `gaze_process.visit_rows` gives, so `signatures.py` reads both alike."""
    tr = sims["trials"]
    m = sims["mirror"]
    n = len(m)
    sim_id = np.array([f"{t}~{r}" for t, r in zip(tr[Con.TRIAL_ID].astype(str).to_numpy()[m], np.arange(n) // len(tr))])
    rt = out["rt_ms"].astype(float)
    decided = out["choice"] >= 0
    chosen = np.where(decided, np.array(LABELS)[np.maximum(out["choice"], 0)], None)
    dwell = out["dwell_ms"].astype(float)
    trials = pd.DataFrame({
        Con.PARTICIPANT_ID: tr[Con.PARTICIPANT_ID].to_numpy()[m], Con.TRIAL_ID: sim_id,
        CONDITION: condition, "chosen": chosen,
        Con.IS_CORRECT_COLUMN: (chosen == "A").astype(int),
        "decision_ms": rt, "confirm_ms": rt,
        **{c: dwell[:, i] for i, c in enumerate(DWELL_COLS)},
    })
    total = dwell.sum(axis=1)
    for i, gcol in enumerate(GAZE_COLS):
        trials[gcol] = np.where(total > 0, dwell[:, i] / np.where(total > 0, total, 1), np.nan)
    pos_of = {lab: np.argmax(sims["letters"] == lab, axis=1) for lab in range(4)}
    trials["chosen_position"] = np.where(
        decided, np.array(G.STATES[1:])[np.choose(np.maximum(out["choice"], 0), [pos_of[l] for l in range(4)])], None)
    trials["excluded"] = np.where(decided, "", "no decision within the simulated time")
    trials["cross_ms"] = out["cross_ms"].astype(float)

    if sims["visits"] is None:
        # The evidence-driven eyes: the simulation's own visits, already up to the press.
        offsets, vs, v0, v1 = out["visit_steps"]
        seq = np.repeat(np.arange(n), np.diff(offsets))
        code = np.where(vs == G.QUESTION, 4, sims["letters"][seq, np.maximum(vs - 1, 0)])
        start = v0.astype(float) * DT_MS * out["stretch"][seq]
        end = v1.astype(float) * DT_MS * out["stretch"][seq]
    else:
        # The visits up to the press. Where the eyes go to the chosen answer after deciding, they
        # are cut at the crossing; the visit then running, if on the chosen answer, carries on to
        # the press, and otherwise a visit to the chosen answer is added from the saccade's end.
        vis = sims["visits"]
        cross = out["cross_ms"].astype(float)
        confirm = out["confirm"] & decided
        cut = np.where(confirm, cross, rt)
        keep = vis["start"].to_numpy() < cut[vis["seq"].to_numpy()]
        v = vis[keep]
        seq = v["seq"].to_numpy()
        code = sims["code"][keep]
        start = v["start"].to_numpy(float)
        orig_end = v["end"].to_numpy(float)
        end = np.minimum(orig_end, cut[seq])
        ch = np.maximum(out["choice"], 0)
        last_row = pd.Series(np.arange(len(seq))).groupby(seq).last()
        to_chosen = np.flatnonzero(confirm)
        lr = last_row.reindex(to_chosen)
        has = lr.notna().to_numpy()
        r = lr.to_numpy()[has].astype(int)
        s_has = to_chosen[has]
        carry = (code[r] == ch[s_has]) & (orig_end[r] >= cross[s_has])
        end[r[carry]] = rt[s_has[carry]]
        add = np.concatenate([s_has[~carry], to_chosen[~has]])
        add = add[rt[add] > cross[add] + PD_GAP_MS]
        seq = np.concatenate([seq, add])
        code = np.concatenate([code, ch[add]])
        start = np.concatenate([start, cross[add] + PD_GAP_MS])
        end = np.concatenate([end, rt[add]])
    area = np.where(code == 4, Con.QUESTION_AREA, np.array([Con.ANSWER_PREFIX + l for l in LABELS])[np.minimum(code, 3)])
    rows = pd.DataFrame({
        Con.PARTICIPANT_ID: trials[Con.PARTICIPANT_ID].to_numpy()[seq], Con.TRIAL_ID: sim_id[seq], "area": area,
        "start": start, "end": end, "decision_ms": rt[seq], "confirm_ms": rt[seq], "before_decision": True,
        "_seq": seq,
    }).sort_values(["_seq", "start"], kind="stable").drop(columns="_seq").reset_index(drop=True)
    rows["duration"] = rows["end"] - rows["start"]
    first_last = rows[rows["area"] != Con.QUESTION_AREA].groupby(KEYS)["area"].agg(["first", "last"])
    trials = trials.merge(first_last.rename(columns={"first": "first_answer", "last": "last_answer"})
                          .apply(lambda s: s.str.removeprefix(Con.ANSWER_PREFIX)).reset_index(), on=KEYS, how="left")
    return {"trials": trials, "visits": rows}


def data_tables(trials: pd.DataFrame, visits: pd.DataFrame, layout: pd.DataFrame) -> Dict[str, pd.DataFrame]:
    """The real trials in the same forms as `sim_tables`, with dwell from visits and the place of
    the chosen answer."""
    tr = with_visit_dwell(usable(trials), visits)
    tr = tr.merge(layout.rename(columns={"label": "chosen", "position": "chosen_position"}), on=[*KEYS, "chosen"], how="left")
    return {"trials": tr, "visits": G.visit_rows(visits)}


# --- What is compared ---------------------------------------------------------------------------

def metrics(tabs: Dict[str, pd.DataFrame], conds) -> pd.DataFrame:
    """The numbers each fit is judged on, per group or regime (rows) -- the same for data and
    model."""
    tr = usable(tabs["trials"])
    vis = tabs["visits"]
    rows = []
    for cond in conds:
        d = tr[tr[CONDITION] == cond]
        g = d[GAZE_COLS].to_numpy()
        lab = d["chosen"].map({l: i for i, l in enumerate(LABELS)}).to_numpy()
        v = vis.merge(d[[*KEYS, "chosen", "decision_ms"]].rename(columns={"decision_ms": "T"}), on=KEYS)
        win = v.assign(a=np.maximum(v["start"], v["T"] - 500), b=np.minimum(v["end"], v["T"]))
        win = win[win["b"] > win["a"]]
        on = (win["b"] - win["a"]).groupby([win[k] for k in KEYS]).sum()
        on_chosen = (win["b"] - win["a"]).where(win["area"] == Con.ANSWER_PREFIX + win["chosen"], 0).groupby([win[k] for k in KEYS]).sum()
        n_answer_visits = int((v["area"] != Con.QUESTION_AREA).sum())
        wrong = d[d[Con.IS_CORRECT_COLUMN] == 0]["decision_ms"]
        # How much more often an answer is chosen per 10 points more of the looking than the
        # others' mean, within its kind (a least-squares slope with one level per kind A-D).
        long = answers_long(d)
        x = long["gaze_advantage"] - long.groupby("label")["gaze_advantage"].transform("mean")
        y = long["is_chosen"] - long.groupby("label")["is_chosen"].transform("mean")
        rows.append({
            CONDITION: cond, "n": len(d),
            "accuracy": d[Con.IS_CORRECT_COLUMN].mean(),
            "rt_median_correct_s": d.loc[d[Con.IS_CORRECT_COLUMN] == 1, "decision_ms"].median() / 1000,
            "rt_median_wrong_s": wrong.median() / 1000 if len(wrong) >= 20 else np.nan,
            "rt_q90_s": d["decision_ms"].quantile(0.9) / 1000,
            "p_chosen_last_looked": (d["chosen"] == d["last_answer"]).mean(),
            "p_chosen_most_looked": (np.nanargmax(np.nan_to_num(g, nan=-1), axis=1) == lab).mean(),
            "share_on_chosen_last_500ms": (on_chosen / on).mean(),
            "p_top_chosen": (d["chosen_position"] == "top").mean(),
            "answer_visits_per_trial": n_answer_visits / len(d),
            "gaze_slope_per_10_points": 0.1 * (x * y).sum() / (x * x).sum(),
        })
    return pd.DataFrame(rows)


def plot_eyes(visits: pd.DataFrame, trials: pd.DataFrame, habits: dict, *, layout: pd.DataFrame, dataset_key: str,
              seed: int = 0, save: Optional[bool] = None) -> pd.DataFrame:
    """The reading habit against the real eyes: where the eyes are in the first 8 s, by place,
    among the real trials not yet decided (solid) and in generated sequences (dashed), each with
    the text lengths of a real trial of its group or regime, drawn at random (`layout`)."""
    conds = CONDITION_ORDER[dataset_key]
    grid = np.arange(0, 8001, 100)
    rows = []
    fig, axes = plt.subplots(1, len(conds), figsize=(4.4 * len(conds), 3.8), sharey=True, squeeze=False)
    colours = {"question": "#dd8452", "top": "#4c72b0", "left": "#55a868", "right": "#c44e52", "bottom": "#8172b3"}
    for ax, cond in zip(axes[0], conds):
        real = visits.merge(trials.loc[trials[CONDITION] == cond, KEYS], on=KEYS)
        rng = np.random.default_rng(seed)
        words = G.place_words(trials[trials[CONDITION] == cond], layout)
        gen = G.generate(habits[cond], 4000, rng, words=words[rng.integers(0, len(words), 4000)])
        for source, v, ids, decided_at in [
            ("data", real, real.groupby(KEYS).ngroup(), real["decision_ms"]),
            ("habit", gen, gen["seq"], pd.Series(np.inf, index=gen.index)),
        ]:
            for t in grid:
                alive = decided_at > t
                at = v[alive & (v["start"] <= t) & (v["end"] > t)]
                n_alive = ids[alive].nunique()
                counts = at["state"].value_counts()
                for s, name in enumerate(G.STATES):
                    rows.append({CONDITION: cond, "source": source, "t": t, "place": name,
                                 "share": counts.get(s, 0) / max(n_alive, 1), "n_trials": n_alive})
        tab = pd.DataFrame([r for r in rows if r[CONDITION] == cond])
        for name in G.STATES:
            for source, ls in [("data", "-"), ("habit", "--")]:
                d = tab[(tab["place"] == name) & (tab["source"] == source)]
                ax.plot(d["t"] / 1000, d["share"], ls=ls, color=colours[name], lw=1.8,
                        label=name if source == "data" else None)
        ax.set_title(cond)
        ax.set_xlabel("time from the first fixation (s)")
    axes[0, 0].set_ylabel("share of trials looking there")
    axes[0, 0].legend(frameon=False, fontsize=8, title="solid: data, dashed: habit", title_fontsize=8)
    fig.suptitle(f"{dataset_key}: where the eyes are -- real readers against the value-blind habit")
    fig.tight_layout()
    tab = pd.DataFrame(rows)
    save_output(fig, analysis=ANALYSIS, plot="addm_eyes", tables={"timecourse": tab}, save=save, dataset=dataset_key)
    return tab


def plot_check(data: Dict[str, pd.DataFrame], model: Dict[str, pd.DataFrame], *, dataset_key: str, variant: str,
               trials: Optional[str] = None, save: Optional[bool] = None) -> Dict[str, pd.DataFrame]:
    """One fitted variation against the data, per group or regime (columns). Rows: decision-time
    quantiles; which letter is chosen; choice against gaze; the first and last answer looked at;
    the share of looking on the chosen answer before the press; visit lengths. `trials` names the
    trials shown where they are not all of the study's (`"validation"`), and is saved as a facet."""
    conds = CONDITION_ORDER[dataset_key]
    qs = [0.1, 0.3, 0.5, 0.7, 0.9]
    tabs = {}
    both = {"data": data, "model": model}
    fig, axes = plt.subplots(6, len(conds), figsize=(4.4 * len(conds), 22), squeeze=False)

    # 1. decision-time quantiles
    q = []
    for src, t in both.items():
        tr = usable(t["trials"])
        x = tr.groupby([CONDITION, Con.IS_CORRECT_COLUMN])["decision_ms"].quantile(qs).div(1000).rename("s").reset_index()
        q.append(x.rename(columns={"level_2": "quantile"}).assign(source=src))
    tabs["rt_quantiles"] = pd.concat(q, ignore_index=True)
    # 2. letters
    ch = []
    for src, t in both.items():
        tr = usable(t["trials"])
        ch.append(tr.groupby(CONDITION)["chosen"].value_counts(normalize=True).rename("share").reset_index().assign(source=src))
    tabs["chosen"] = pd.concat(ch, ignore_index=True)
    # 3. gaze bias
    gb = []
    for src, t in both.items():
        long = answers_long(t["trials"])
        gb += [gaze_bias_table(long[long[CONDITION] == c], 8).assign(**{CONDITION: c, "source": src}) for c in conds]
    tabs["gaze_bias"] = pd.concat(gb, ignore_index=True)
    # 4. first and last
    tabs["first_last"] = pd.concat([first_last_table(t["trials"], conds).assign(source=src) for src, t in both.items()],
                                   ignore_index=True)
    # 5. share of looking on the chosen answer, locked to the press
    offs = np.arange(-4000, 1, 50)
    tabs["cascade"] = pd.concat([
        cascade_table(gaze_timecourse(t["visits"], t["trials"], "decision", offs), [CONDITION, Con.IS_CORRECT_COLUMN])
        .query("role == 'chosen'").assign(source=src) for src, t in both.items()], ignore_index=True)
    # 6. visit lengths
    vd = []
    for src, t in both.items():
        v = answer_visits(t["visits"], t["trials"])
        multi = v.groupby(KEYS)["area"].transform("size") >= 2
        vd.append(_participant_mean(v[multi], [CONDITION, "position"], "duration").assign(source=src))
    tabs["visits"] = pd.concat(vd, ignore_index=True)

    styles = {"data": dict(ls="-", marker="o"), "model": dict(ls="--", marker="s")}
    for col, cond in enumerate(conds):
        ax = axes[0, col]
        r = tabs["rt_quantiles"][tabs["rt_quantiles"][CONDITION] == cond]
        for outcome, colour in [(1, "#4c72b0"), (0, "#c44e52")]:
            dd = r[(r[Con.IS_CORRECT_COLUMN] == outcome) & (r["source"] == "data")].set_index("quantile")["s"]
            mm = r[(r[Con.IS_CORRECT_COLUMN] == outcome) & (r["source"] == "model")].set_index("quantile")["s"]
            j = dd.index.intersection(mm.index)
            if len(j):
                ax.plot(dd[j], mm[j], marker="o", color=colour, label="correct" if outcome else "wrong")
        lim = [0, max(ax.get_xlim()[1], ax.get_ylim()[1])]
        ax.plot(lim, lim, color="k", lw=0.8, ls=":")
        ax.set_xlabel("data: decision-time quantile (s)")
        ax.set_ylabel("model (s)")
        ax.set_title(cond)
        ax.legend(frameon=False, fontsize=8)

        ax = axes[1, col]
        c = tabs["chosen"][tabs["chosen"][CONDITION] == cond]
        for k, src in enumerate(["data", "model"]):
            s = c[c["source"] == src].set_index("chosen")["share"].reindex(LABELS).fillna(0)
            ax.bar(np.arange(4) + (k - 0.5) * 0.38, s, 0.36, color=["#888888", "#c9c9c9"][k], label=src)
        ax.set_xticks(range(4), LABELS)
        ax.set_ylabel("share chosen")
        ax.legend(frameon=False, fontsize=8)

        ax = axes[2, col]
        gb = tabs["gaze_bias"][tabs["gaze_bias"][CONDITION] == cond]
        for lab in LABELS:
            dd = gb[(gb["label"] == lab) & (gb["source"] == "data")]
            mm = gb[(gb["label"] == lab) & (gb["source"] == "model")]
            ax.plot(dd["x"], dd["rate"], "o", color=LABEL_COLOURS[lab], ms=4)
            ax.plot(mm["x"], mm["rate"], "-", color=LABEL_COLOURS[lab], lw=1.5, label=f"answer {lab}")
        ax.set_xlabel("its share of answer looking minus the others' mean")
        ax.set_ylabel("P(chosen)  (dots: data, lines: model)")
        ax.legend(frameon=False, fontsize=7)

        ax = axes[3, col]
        fl = tabs["first_last"][tabs["first_last"][CONDITION] == cond]
        whats = ["chosen at all", "chosen | looked at first", "chosen | looked at last"]
        for k, what in enumerate(whats):
            for src in ["data", "model"]:
                s = fl[(fl["what"] == what) & (fl["source"] == src)].set_index("label")["mean"].reindex(LABELS)
                ax.plot(np.arange(4) + (k - 1) * 0.25, s, color=["#bbbbbb", "#8fb0d9", "#4c72b0"][k], lw=0,
                        ms=7 if src == "data" else 6, **{"marker": "o" if src == "data" else "x"},
                        label=f"{what} ({src})" if col == 0 else None)
        ax.set_xticks(range(4), LABELS)
        ax.set_ylabel("P(this answer chosen)")
        if col == 0:
            ax.legend(frameon=False, fontsize=6)

        ax = axes[4, col]
        cc = tabs["cascade"][tabs["cascade"][CONDITION] == cond]
        for outcome, colour in [(1, "#4c72b0"), (0, "#c44e52")]:
            for src in ["data", "model"]:
                d = cc[(cc[Con.IS_CORRECT_COLUMN] == outcome) & (cc["source"] == src)]
                ax.plot(d["t"] / 1000, d["mean"], ls=styles[src]["ls"], color=colour, lw=1.8,
                        label=f"{'correct' if outcome else 'wrong'} ({src})")
        ax.axhline(0.25, color="k", lw=0.8, ls=":")
        ax.set_xlabel("time from the press (s)")
        ax.set_ylabel("share of looking on the chosen answer")
        ax.legend(frameon=False, fontsize=7)

        ax = axes[5, col]
        vv = tabs["visits"][tabs["visits"][CONDITION] == cond]
        for src in ["data", "model"]:
            s = vv[vv["source"] == src].set_index("position")["mean"].reindex(["first", "middle", "last"])
            ax.plot(range(3), s, color="k", **styles[src], label=src)
        ax.set_xticks(range(3), ["first", "middle", "last"])
        ax.set_ylabel("answer visit length (ms)")
        ax.legend(frameon=False, fontsize=8)
    fig.suptitle(f"{dataset_key}: aDDM '{variant}' against the data" + (f", {trials} trials" if trials else ""), y=1.0)
    fig.tight_layout()
    save_output(fig, analysis=ANALYSIS, plot="addm_check", tables=tabs, save=save, dataset=dataset_key, variant=variant,
                **({"trials": trials} if trials else {}))
    return tabs


def plot_variants(summary: pd.DataFrame, fits: pd.DataFrame, *, dataset_key: str, save: Optional[bool] = None,
                  variant_set: Optional[str] = None) -> pd.DataFrame:
    """Every variation against the data on the numbers of `metrics` (rows), per group or regime
    (colours); the dotted lines are the data. The fitted parameters are saved beside it.
    `variant_set` labels a set of variations saved apart from the usual comparison, so that saving
    it does not replace that one."""
    conds = CONDITION_ORDER[dataset_key]
    names = ["accuracy", "rt_median_correct_s", "rt_median_wrong_s", "gaze_slope_per_10_points", "p_chosen_last_looked",
             "p_chosen_most_looked", "share_on_chosen_last_500ms", "p_top_chosen", "answer_visits_per_trial"]
    variants = [v for v in summary["variant"].unique() if v != "data"]
    fig, axes = plt.subplots(len(names), 1, figsize=(1.0 * len(variants) + 4, 2.3 * len(names)), squeeze=False)
    for ax, name in zip(axes[:, 0], names):
        for k, cond in enumerate(conds):
            s = summary[summary[CONDITION] == cond].set_index("variant")[name]
            x = np.arange(len(variants)) + (k - (len(conds) - 1) / 2) * 0.15
            ax.plot(x, s.reindex(variants), "o", color=CONDITION_COLOURS[cond], label=cond)
            if "data" in s.index and np.isfinite(s["data"]):
                ax.axhline(s["data"], color=CONDITION_COLOURS[cond], lw=1, ls=":")
        ax.set_ylabel(name, fontsize=8)
        ax.set_xticks(range(len(variants)), variants, fontsize=8, rotation=35, ha="right")
    axes[0, 0].legend(frameon=False, fontsize=8, ncol=len(conds))
    fig.suptitle(f"{dataset_key}: the variations (dots) against the data (dotted lines)")
    fig.tight_layout()
    save_output(fig, analysis=ANALYSIS, plot="addm_variants", tables={"summary": summary, "fits": fits}, save=save,
                dataset=dataset_key, **({"set": variant_set} if variant_set else {}))
    return summary


# --- Everything for one study ---------------------------------------------------------------------

def fit_per_person(spec: dict, group_fit: dict, data: Dict[str, pd.DataFrame], visits: pd.DataFrame,
                   layout: pd.DataFrame, habit: dict, *, n_reps: int, seed: int) -> pd.DataFrame:
    """`d` and `sigma` fitted to each person's own trials, all their groups or regimes at once
    (`data`, one table per group or regime), on choices and decision times, everything else held
    at `group_fit`. One row per person and group or regime they have trials in, each carrying the
    person's one `d` and `sigma`; `simulate_per_person` rebuilds their simulated trials.

    Each person is fitted on the deciles of their own decision times in each group or regime, so
    `loglik_own` (the person's total, repeated on each of their rows) sums log-likelihoods on
    different bins for different people. `loglik_choice_time` scores the person's trials of one
    group or regime on that group's or regime's deciles instead, as the study fits are scored, so
    the two can be compared."""
    person_spec = _person_spec(spec, group_fit)
    groups = {c: _target(data[c], "choice") for c in data}
    rows = []
    for pid, tp, sims in _person_sims(spec, data, visits, layout, habit, n_reps=n_reps, seed=seed):
        f = fit(person_spec, sims, tp)
        for c in tp:
            out = simulate(sims[c], f, person_spec)
            mine = {**groups[c], "cells": groups[c]["cells"][(data[c][Con.PARTICIPANT_ID] == pid).to_numpy()]}
            rows.append({Con.PARTICIPANT_ID: pid, CONDITION: c, "d": f["d"], "sigma": f["sigma"],
                         "loglik_own": sum(f["loglik_choice_time"].values()),
                         "loglik_choice_time": _loglik(mine, _sim_cells(out, mine, "choice")),
                         "n_trials": len(tp[c]), "nm_evals": f["nm_evals"]})
    return pd.DataFrame(rows)


def _person_spec(spec: dict, group_fit: dict) -> dict:
    return {**spec, "free": ["d", "sigma"], "objective": "choice", "fixed": {k: group_fit[k] for k in DEFAULTS}}


def _person_sims(spec: dict, data: Dict[str, pd.DataFrame], visits: pd.DataFrame, layout: pd.DataFrame, habit: dict,
                 *, n_reps: int, seed: int):
    """Each person's trials and simulated copies, as dicts by group or regime, in the order of
    their ids and seeded by it, so the fit and the rebuild of the same person simulate the same
    trials."""
    conds = list(data)
    pid = Con.PARTICIPANT_ID
    for k, person in enumerate(sorted(set().union(*(set(d[pid]) for d in data.values())))):
        tp = {c: data[c][data[c][pid] == person].reset_index(drop=True) for c in conds}
        tp = {c: t for c, t in tp.items() if len(t)}
        yield person, tp, {c: make_sims(tp[c], visits, layout, habit, n_reps=n_reps, gaze=spec["gaze"],
                                        cut_ms=spec["cut_ms"], values=spec["values"],
                                        seed=seed + 1_000 * k + 101 * conds.index(c)) for c in tp}


def simulate_per_person(spec: dict, group_fit: dict, people: pd.DataFrame, data: Dict[str, pd.DataFrame],
                        visits: pd.DataFrame, layout: pd.DataFrame, habit: dict, *, n_reps: int,
                        seed: int) -> Dict[str, pd.DataFrame]:
    """Every person's simulated trials at their fitted `d` and `sigma` (`people`, from
    `fit_per_person` with the same arguments): the simulations the fit scored, rebuilt."""
    person_spec = _person_spec(spec, group_fit)
    fitted = people.drop_duplicates(Con.PARTICIPANT_ID).set_index(Con.PARTICIPANT_ID)
    tables = []
    for pid, _, sims in _person_sims(spec, data, visits, layout, habit, n_reps=n_reps, seed=seed):
        p = {**person_spec["fixed"], "d": fitted.at[pid, "d"], "sigma": fitted.at[pid, "sigma"]}
        tables += [sim_tables(sims[c], simulate(sims[c], p, person_spec, visits=True), c) for c in sims]
    return {"trials": pd.concat([t["trials"] for t in tables], ignore_index=True),
            "visits": pd.concat([t["visits"] for t in tables], ignore_index=True)}


# --- Scoring on fresh draws -----------------------------------------------------------------------

def loglik_fresh(spec: dict, p: dict, trials: pd.DataFrame, data_c: pd.DataFrame, visits: pd.DataFrame,
                 layout: pd.DataFrame, habit: dict, *, n_reps: int, seed: int) -> float:
    """The choice-and-time log-likelihood of one group or regime (`data_c`) under parameters `p`,
    on new simulated copies of `trials` drawn with `seed`. Unlike the fit's own score, it is not
    flattered by parameters tuned to the random numbers it is scored on."""
    sims = make_sims(trials, visits, layout, habit, n_reps=n_reps, gaze=spec["gaze"], cut_ms=spec["cut_ms"],
                     values=spec["values"], seed=seed)
    t = _target(data_c, "choice")
    return _loglik(t, _sim_cells(simulate(sims, p, spec), t, "choice"))


def loglik_fresh_per_person(spec: dict, group_fit: dict, people: pd.DataFrame, data: Dict[str, pd.DataFrame],
                            visits: pd.DataFrame, layout: pd.DataFrame, habit: dict, *, n_reps: int,
                            seed: int) -> Dict[str, float]:
    """`loglik_fresh` for a per-person variation, per group or regime: each person's trials
    simulated anew at their own `d` and `sigma` (`people`, from `fit_per_person`), scored on the
    group's or regime's decision-time bins as `fit_per_person` scores them, and summed over
    people."""
    person_spec = _person_spec(spec, group_fit)
    fitted = people.drop_duplicates(Con.PARTICIPANT_ID).set_index(Con.PARTICIPANT_ID)
    groups = {c: _target(data[c], "choice") for c in data}
    total = {c: 0.0 for c in data}
    for pid, _, sims in _person_sims(spec, data, visits, layout, habit, n_reps=n_reps, seed=seed):
        p = {**person_spec["fixed"], "d": fitted.at[pid, "d"], "sigma": fitted.at[pid, "sigma"]}
        for c in sims:
            mine = {**groups[c], "cells": groups[c]["cells"][(data[c][Con.PARTICIPANT_ID] == pid).to_numpy()]}
            total[c] += _loglik(mine, _sim_cells(simulate(sims[c], p, person_spec), mine, "choice"))
    return total


def run_variants(fix: pd.DataFrame, trials: pd.DataFrame, layout: pd.DataFrame, dataset_key: str, *,
                 variants=RUN, n_reps: Optional[int] = None, n_reps_person: int = 30, seed: int = 0,
                 ease: Optional[pd.DataFrame] = None, rerun: bool = False, verbose: bool = True) -> dict:
    """Fit the variations `variants` to one study, score them on fresh draws (`loglik_fresh`),
    simulate them at their fit, and collect the comparison tables. By default only the best
    variation, the one it builds on and the one its search starts from (`RUN`), which take minutes;
    `list(VARIANTS)` for all of them, which takes hours. Returns the fits (one row per variation and group or regime, the
    study's shared parameters repeated on each), each variation's simulated tables, the data's
    tables, the reading habit (`habit`, and under `habits` the same habit for each group or regime,
    as `plot_eyes` takes it), and the per-person fits (`people`).

    Every fit covers all the study's groups or regimes at once (see the module docstring). Fits are
    read from the cache where the same inputs were fitted before; `rerun=True` fits everything
    again. A per-person variation needs the variation it builds on (`per_person` in `VARIANTS`)
    in the same run, before it, and so does a variation whose search starts from another
    (`start_from`).

    `ease` (the trial ids and `ease`, one row per trial) gives the questions' ease where it must
    not be `item_ease` over the trials given: when the fit sees only part of a study's trials
    (`held_out.py`)."""
    conds = CONDITION_ORDER[dataset_key]
    n_reps = n_reps or (2 if dataset_key == "l1" else 20)
    visits = G.load_visits(fix, trials, layout)
    tr = trial_items(usable(trials), dataset_key)
    if ease is None:
        tr = tr.assign(ease=item_ease(tr, dataset_key))
    else:
        tr = tr.merge(ease[[*KEYS, "ease"]], on=KEYS, how="left", validate="one_to_one")
        assert tr["ease"].notna().all(), f"{dataset_key}: a trial without its question's ease"
    per = {c: tr[tr[CONDITION] == c].reset_index(drop=True) for c in conds}
    assert sum(len(per[c]) for c in conds) == len(tr), f"{dataset_key}: a trial outside {conds}"
    vis_c = {c: visits.merge(per[c][KEYS], on=KEYS) for c in conds}
    habit = G.fit_habit(visits)
    data_c = {c: with_visit_dwell(per[c], vis_c[c]).reset_index(drop=True) for c in conds}
    data = data_tables(trials, visits, layout)

    # Everything a fit depends on, for its cache fingerprint.
    layout_digest = _table_digest(layout)
    data_digest = {c: _table_digest(data_c[c]) for c in conds}
    visit_digest = {c: _table_digest(vis_c[c]) for c in conds}

    def inputs(name, spec):
        return {"dataset": dataset_key, "variant": name, "spec": spec, "group": list(conds), "n_reps": n_reps,
                "seed": seed, "code": _CODE_DIGEST[spec["gaze"] == "active"], "layout": layout_digest,
                "data": data_digest, "visits": visit_digest,
                "guess": _table_digest(_guess_counts().reset_index()) if spec["values"] == "guess" else None}

    def cache_name(name):
        return f"{dataset_key}__{name}__{'+'.join(c.replace(' ', '-') for c in conds)}"

    def fresh_inputs(fit_inputs, fitted):
        # What a fit's scores on fresh draws depend on: the fit's own inputs, what it found, the
        # seeds and the scoring code.
        return {**fit_inputs, "fitted": fitted, "fresh_seeds": list(FRESH_SEEDS), "fresh_code": _FRESH_DIGEST}

    fits, sims_out, people = [], {}, []
    for name in variants:
        spec = spec_of(name)
        if spec["values"] == "fixed_order" and not any(c in KNOWS for c in conds):
            continue
        if spec["values"] == "low_none" and "no knowledge" not in conds:
            continue
        # The spacing of the ranks is fitted only where some of the values are ranked.
        spec = {**spec, "free": [k for k in spec["free"] if k not in R_KEYS or any(c in KNOWS for c in conds)]}
        if spec["per_person"]:
            base = [f for f in fits if f["variant"] == spec["per_person"]]
            if not base:
                raise ValueError(f"{name} builds on {spec['per_person']!r}: run that variation first, in the same call")
            group_fit = base[0]  # the study's shared parameters, on every row of that variation
            p_seed = seed + 10_000
            p_inputs = {**inputs(name, spec), "n_reps_person": n_reps_person,
                        "group_fit": {p: float(group_fit[p]) for p in ["d", "sigma", *DEFAULTS]}}
            rows = _cached(cache_name(name), p_inputs,
                           lambda: fit_per_person(spec, group_fit, data_c, visits, layout, habit,
                                                  n_reps=n_reps_person, seed=p_seed),
                           rerun=rerun, verbose=verbose)
            fresh = _cached(cache_name(name) + "__fresh",
                            fresh_inputs(p_inputs, _table_digest(rows[[Con.PARTICIPANT_ID, CONDITION, "d", "sigma"]])),
                            lambda: [loglik_fresh_per_person(spec, group_fit, rows, data_c, visits, layout, habit,
                                                             n_reps=n_reps_person, seed=p_seed + s)
                                     for s in FRESH_SEEDS],
                            rerun=rerun, verbose=verbose)
            sims_out[name] = simulate_per_person(spec, group_fit, rows, data_c, visits, layout, habit,
                                                 n_reps=n_reps_person, seed=p_seed)
            people.append(rows.assign(variant=name))
            n_people = rows[Con.PARTICIPANT_ID].nunique()
            for c in conds:
                r = rows[rows[CONDITION] == c]
                fc = [x[c] for x in fresh]
                fits.append({"variant": name, CONDITION: c, **{p: group_fit[p] for p in DEFAULTS},
                             "d": r["d"].median(), "sigma": r["sigma"].median(),
                             "loglik": r["loglik_choice_time"].sum(), "loglik_choice_time": r["loglik_choice_time"].sum(),
                             "loglik_fresh": np.mean(fc), "fresh_spread": np.ptp(fc),
                             "n_free": group_fit["n_free"] - 2 + 2 * n_people, "n_trials": len(data_c[c]),
                             "nm_evals": int(rows.drop_duplicates(Con.PARTICIPANT_ID)["nm_evals"].sum())})
            if verbose:
                one = rows.drop_duplicates(Con.PARTICIPANT_ID)
                print(f"  {name}: {n_people} people | median d {one['d'].median():.3g} "
                      f"(quartiles {one['d'].quantile(0.25):.3g}-{one['d'].quantile(0.75):.3g}), median sigma "
                      f"{one['sigma'].median():.3g} | choice-and-time loglik "
                      + ", ".join(f"{rows.loc[rows[CONDITION] == c, 'loglik_choice_time'].sum():.1f}" for c in conds)
                      + ", on fresh draws " + ", ".join(f"{np.mean([x[c] for x in fresh]):.1f}" for c in conds))
            continue
        h = valued_habit(tr, visits, layout, spec["values"]) if spec["gaze"] == "valued" else habit
        if spec["gaze"] == "valued" and verbose:
            print(f"  {name}: next-look weight by value (first pass | after) -- " + ", ".join(
                f"{lev:g}: {np.exp(h['log_weights'][0, i]):.2f} | {np.exp(h['log_weights'][1, i]):.2f}"
                for i, lev in enumerate(h["levels"])))
        sims = {c: make_sims(per[c], visits, layout, h, n_reps=n_reps, gaze=spec["gaze"], cut_ms=spec["cut_ms"],
                             values=spec["values"], seed=seed + 101 * k) for k, c in enumerate(conds)}
        starts = []
        if spec["start_from"]:
            earlier = [f for f in fits if f["variant"] == spec["start_from"]]
            if not earlier:
                raise ValueError(f"{name} starts from {spec['start_from']!r}: run that variation first, in the same call")
            starts = starts_of(spec, earlier[0])
        f_inputs = {**inputs(name, spec), "starts": starts}
        f = _cached(cache_name(name), f_inputs, lambda: fit(spec, sims, data_c, starts), rerun=rerun, verbose=verbose)
        fresh = _cached(cache_name(name) + "__fresh",
                        fresh_inputs(f_inputs, {k: float(f[k]) for k in ["d", "sigma", *DEFAULTS]}),
                        lambda: {c: [loglik_fresh(spec, f, per[c], data_c[c], visits, layout, h,
                                                  n_reps=n_reps, seed=seed + s + 101 * conds.index(c))
                                     for s in FRESH_SEEDS] for c in conds},
                        rerun=rerun, verbose=verbose)
        tables = []
        for c in conds:
            fits.append({"variant": name, CONDITION: c, **f, "loglik_choice_time": f["loglik_choice_time"][c],
                         "loglik_fresh": np.mean(fresh[c]), "fresh_spread": np.ptp(fresh[c]),
                         "n_trials": len(data_c[c])})
            out = simulate(sims[c], f, spec, visits=True)
            tables.append(sim_tables(sims[c], out, c))
        if verbose:
            print(f"  {name}: " + ", ".join(f"{k} {f[k]:.3g}" for k in [*spec["free"], "loglik"])
                  + " | choice-and-time loglik " + ", ".join(f"{v:.1f}" for v in f["loglik_choice_time"].values())
                  + ", on fresh draws " + ", ".join(f"{np.mean(fresh[c]):.1f}" for c in conds)
                  + f" | {f['nm_evals']} evaluations | the searches ended at {f['loglik_by_start']}")
        sims_out[name] = {"trials": pd.concat([t["trials"] for t in tables], ignore_index=True),
                          "visits": pd.concat([t["visits"] for t in tables], ignore_index=True)}
    fits = pd.DataFrame(fits)
    fits["aic_choice_time"] = -2 * fits["loglik_choice_time"] + 2 * fits["n_free"]
    fits["aic_fresh"] = -2 * fits["loglik_fresh"] + 2 * fits["n_free"]
    summary = pd.concat([metrics(data, conds).assign(variant="data")]
                        + [metrics(t, conds).assign(variant=name) for name, t in sims_out.items()], ignore_index=True)
    undecided = {name: (t["trials"]["excluded"] != "").mean() for name, t in sims_out.items()}
    summary["undecided"] = summary["variant"].map(undecided)
    people = pd.concat(people, ignore_index=True) if people else pd.DataFrame()
    return {"fits": fits, "sims": sims_out, "data": data, "habit": habit, "habits": {c: habit for c in conds},
            "visits": visits, "summary": summary, "people": people}


# The code's fingerprint, taken once as the module is imported, so that it describes the code this
# process runs. Taken later, after the file has been edited, it would describe the edited file
# instead: a notebook kernel still running the old code would then miss the saved fits, and could
# save its own as if the new code had made them.
_CODE_DIGEST = {active: _code_digest(active) for active in (False, True)}
# The scoring on fresh draws has a fingerprint of its own, so that changing it rescores the fits
# without refitting them.
_FRESH_DIGEST = hashlib.sha1("".join(inspect.getsource(f) for f in (loglik_fresh, loglik_fresh_per_person))
                             .encode()).hexdigest()[:16]
