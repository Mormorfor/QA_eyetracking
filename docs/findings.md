# Findings

> ## ⚠️ NOT VERIFIED BY DIANA
>
> **Diana has not checked anything in this file.** Do not quote, cite or build on any number
> here without first checking it against the saved table it points to.
>
> Rewritten by Claude on 18 Nov 2026 to replace the old findings ledger, which had grown hard
> to read. Sources: that ledger and its change log (now
> `archive/superseded-2026-11/findings-ledger.md`), the old `research-context.md`, and the
> slides from the 11 Nov 2026 lab meeting (`Knowledge traces in multiple-choice
> questions2.pptx`, kept outside the repo in `QA PROJECT\project presentation recording\`).
>
> The Study 2 section was rebuilt by Claude on 7 Dec 2026 from the code, the saved tables and
> notebook output only, not from slides.

One row per finding: what it says, the latest number known, and where that number comes from.
"Slides" means the 11 Nov 2026 deck. Where a number exists only in old notebook output, the row
says so.

---

## Study 1 — OneStop

360 native English readers (180 hunters, 180 gatherers), 19,436 trials. Base rate: 84.07%
correct.

### How people look at the answers

| # | Finding | Latest number | From |
|---|---|---|---|
| 1.1 | Most people start at the top answer and go round clockwise; the second most common route is counter-clockwise | first answer looked at is the top one on 90% of trials; then right 53%, bottom 68%, left 47% | slides 3–4; `reports/scan_strategies/` |
| 1.2 | The opening scan is person-specific: many participants use one scan on at least half their trials (a "dominant strategy") | all 60.3% (63.1% with scan completion); hunters 55.6% (59.4%); gatherers 65.0% (66.7%) | old ledger change log, 2026-10-15 |
| 1.3 | Every participant with a dominant strategy uses one of only four, clockwise and counter-clockwise on top | clockwise / counter-clockwise / Z / left-first Z: hunters 79 / 23 / 4 / 1, gatherers 92 / 20 / 5 / 3 | same |
| 1.4 | "Dominant" means most common, not only | hunters use 5–28 different opening scans each (median 12) | old `research-context.md` §3.1 |
| 1.5 | The last area looked at before confirming is the chosen answer, whichever answer that is | 68.6% of trials (13,331 / 19,436); 68–71% for each of A–D; about 2% end on the question | slide 6; `reports/last_visitation/` |
| 1.6 | The chosen answer gets the most attention: least skipped, longest dwell, most fixations | the chosen answer is the extreme one in 24 of 24 panels (6 measures × 4 choices). First-fixation duration no longer separates the answers once unread words are excluded (2026-09-23 fix) | slide 5; `reports/attention_allocation/` |
| 1.7 | Attention follows how the answers were written: A > B > C ≈ D (A and B come from the critical span, C from the distractor span, D from nowhere in the text) | chosen 84.07 / 8.97 / 4.85 / 2.11%; C and D do not differ in attention | `reports/attention_allocation/` |
| 1.8 | Pupil size at the first look does not separate the answers | **no longer holds on trials where A was chosen** (84% of trials). There, the pupil during the first fixation on A is smaller than during the first fixation on B, C or D, by 0.07–0.08 of the trial's SD (mean z 0.159 vs 0.230 / 0.232 / 0.239; Holm-adjusted p < 10⁻⁸ for each pair, and ≤ 0.0013 in hunters and in gatherers separately). B, C and D do not differ from each other (Holm p = 1.0). On trials where B, C or D was chosen, 1 pair of 18 differs (B vs D when B was chosen, Holm p = 0.027) | `reports/attention_allocation/tables/area_pairwise_sig__pairwise.csv`, `area_bars__summary.csv`; change log, 2026-12-07 and 2026-12-01 |

### What goes with right and wrong answers

| # | Finding | Latest number | From |
|---|---|---|---|
| 2.1 | Longer scans, back-and-forth between two answers, and more time all go with more errors | back-and-forth (XYX) present: 79.9% correct, absent: 85.6% (odds ratio 0.67) | old ledger change log, 2026-10-15; `reports/correctness_by_length/` |
| 2.2 | Time on the wrong answers goes with errors; time on the correct answer does not | accuracy falls from about .87 to .36 as time on the wrong answers grows, and stays at .81–.85 whatever the time on the correct one | old notebook output only (`presentation_prep.ipynb`); not in `src/` |
| 2.3 | The answer that got the longest gaze is usually the chosen one, but whether it was tells little about correctness | effects much smaller since ties stopped favouring answer A (2026-11-07 fix) | `reports/correctness_by_length/corr_by_matching/` |
| 2.4 | Paragraph reading predicts answer-screen looking: more time on the distractor span, more time on answer C | correlation about +0.10 to +0.11 (all, hunters, gatherers); critical span → answer A in hunters only | slide 10; `analyses/text_qa_relationship/` (saved tables may be stale) |

### The correctness model

Logistic regression, class-balanced, 12 features (10 attention + 2 last-look). Ten-fold
cross-validation; the numbers below are the hardest split, with participants and paragraphs
both unseen in training.

| # | Finding | Latest number | From |
|---|---|---|---|
| 3.1 | Correctness is predictable from gaze on the answer screen | balanced accuracy 0.838 | `reports/correctness_prediction/tables/logreg/`; change log, 2026-12-01 |
| 3.2 | Attention and last look each do about as well alone; response time alone is well below | attention only 0.790 · last look only 0.794 · time on correct vs wrong answers 0.747 · total answering time 0.630 | same |
| 3.3 | Every coefficient is significant with participant-clustered intervals, and none changed sign through the October fixes | 12 of 12; the pupil one only just since 2026-12-01 (interval ends at −0.010) | old ledger change log, 2026-09-27 and 2026-10-15; change log, 2026-12-01 |
| 3.4 | False negatives far outnumber false positives; a lucky guess looks like a non-knower | 7.0 to 1 in the strictest test regime (change log, 2026-12-01); 7.8 in the slides, made before the two changes of that date; draft2 says about 6× | slide 8; `reports/error_analysis/tables/logreg/` |

---

## Study 2 — KnowQA

18 participants, each over three sessions: 2,610 trials, 870 in each knowledge regime. Correct:
no knowledge 37.5%, partial 79.7%, full 96.8% (`data/datasets/knowqa/features/model_ready.csv`).
A small sample: read the numbers as descriptions, not as tests of a hypothesis. Unless a row
says otherwise, "the model" is the Study 1 model above (the 12 features of
`select_1_plus_last_confirm`), fitted on all of Study 1 and applied to Study 2 unchanged
(`knowledge_regimes/descriptives.py::fit_l1_model`).

**Every number rests on all 18 participants, except the aDDM fits (15).** The saved tables were
regenerated on 7 Dec 2026, and `answer_hidden`'s again on 8 Dec. Rows marked "notebook only" come from the output of
`src/analyses/correctness_prediction/knowledge_regimes/overview.ipynb`, which runs with saving
off, so they are saved nowhere else. A few tables in the same folders were not regenerated,
because no runner writes them, and still rest on 13 participants: in `knowledge_detection`,
`knowledge_vs_none__*` (an earlier setting).

Where things are: `knowledge_regimes/` is `src/analyses/correctness_prediction/knowledge_regimes/`.
`answer_hidden/` is `src/analyses/correctness_prediction/answer_hidden/`, and its tables are in
`reports/correctness_prediction/answer_hidden/tables/`. An exploration's code is in
`src/explorations/<name>/` and its tables in `reports/explorations/<name>/tables/`. A p of 0.0005 is the smallest that 2,000 resamples can
give, so it is written p ≤ 0.0005.

### What the Study 1 model reads

| # | Finding | Latest number | From |
|---|---|---|---|
| 4.1 | The model orders the regimes as hoped | mean predicted P(correct): no knowledge 0.36, partial 0.59, full 0.72 | `knowledge_regimes/descriptives.py::probability_by_regime`, notebook only; it follows from the means in 4.2 |
| 4.2 | …but people's accuracy differs between the regimes just as much, so any correctness predictor would give this ordering. Within each regime the model scores right answers far above wrong ones | accuracy 37.5 / 79.7 / 96.8%. Mean P on right vs wrong answers: no knowledge 0.63 vs 0.20, partial 0.68 vs 0.23, full 0.74 vs 0.20 | `regime_probability/run.py`; `regime_probability/tables/logreg/prob_on_correct_by_regime__means.csv` |
| 4.3 | Under no knowledge it tells lucky guesses from wrong guesses, and the person's own confidence rating does not, so the model reads the choice, not knowledge | AUC 0.856 [0.813, 0.900] (326 right guesses, 544 wrong). Confidence rating 0.510. With the model's probability cut into five bins like the rating (0.848), model minus confidence +0.34 [0.29, 0.39], p ≤ 0.0005 | `answer_hidden/showcase.py`; `answer_hidden/tables/logreg/showcase/showcase_discrimination__discrimination.csv`, `showcase_vs_confidence__auc.csv`. The difference: `answer_hidden/discrimination.py::confidence_comparison`, which runs the paper's `descriptives.py::discrimination_bootstrap`; `answer_hidden/tables/logreg/confidence_comparison__bins-5__tests.csv`, model `select_1_plus_last_confirm` |
| 4.4 | On right answers, a lucky guess looks like a right answer given with partial knowledge, but not like one given with full knowledge | mean P on right answers: no knowledge 0.629, partial 0.676, full 0.742. Partial − none +0.047 (p = 0.12; 11 of 18 people higher); full − none +0.113 (p ≤ 0.0005; 14 of 18); full − partial +0.066 (p ≤ 0.0005; 14 of 18) | `regime_probability/run.py`; `regime_probability/tables/logreg/prob_on_correct_by_regime__tests.csv` |
| 4.5 | Balanced accuracy by regime | 0.771 / 0.791 / 0.867; all regimes together 0.806. Only 28 wrong answers under full knowledge, so that value rests on very few trials | `comparison.py::run_model_comparison` (through `descriptives.py::prediction_metrics_by_regime`); `reports/correctness_prediction/tables/logreg/model_comparison__dataset-knowqa__scores.csv` |
| 4.6 | The model's probability barely follows confidence when guessing | correlation with the confidence rating: no knowledge r = 0.07 (Spearman p = 0.050; 0.038 with correctness held fixed); partial 0.40, full 0.22, all 0.46. Under no knowledge, confidence does not follow correctness either (r = 0.02, p = 0.62) | `knowledge_regimes/confidence_correlation.py::correlations_by_run`, `partial_correlations_by_run`; notebook only |

### With the answer key hidden from the model

The model is refitted on Study 1 with the answers named without the key: by position on
screen, by whether the participant selected them, or summarised over all four
(`answer_hidden/table.py::hide_answers`). The answer-hidden set taken forward is
`answer_hidden/deliberation.py::chosen_cols`: 12 features on back-and-forth, visits and time.
On Study 1, every score here is from the validation half of each fold's held-out trials
(`answer_hidden/run.py::EVAL_SPLIT`).

| # | Finding | Latest number | From |
|---|---|---|---|
| 5.1 | Without the answer key, the model is near chance under no knowledge and does better with knowledge | balanced accuracy, the paper's model named the three ways: no knowledge 0.537–0.546, partial 0.651–0.656, full 0.722–0.735. The answer-hidden set taken forward: 0.547 / 0.658 / 0.729 | `answer_hidden/run.py`; `answer_hidden/tables/logreg/model_comparison__dataset-knowqa__scores.csv`; `model_comparison__dataset-knowqa__models_shown-deliberation__scores.csv`, model `back_and_forth+visits+time` |
| 5.2 | The answer-hidden set does about as well as what can be measured without an eye tracker (answering time, time per word, selection presses, time from selection to confirming). The one difference is a small AUC gain under partial knowledge. The set includes time features, so this compares gaze plus time with time | partial knowledge: AUC +0.022 (p = 0.035); balanced accuracy 0.658 vs 0.650, +0.007 [−0.013, 0.030], p = 0.51. Study 1, participants and paragraphs both new: balanced accuracy, the set minus the no-tracker features, +0.008 (p = 0.45), on the ten folds' predictions together. In the comparison, which averages the ten folds, time per word alone scores 0.630 and the set 0.645 | `answer_hidden/tracker.py`; `answer_hidden/tables/logreg/tracker_added_value__differences.csv`, `deliberation_search__search-tracker__scores.csv` |
| 5.3 | On wrong answers, the correct answer still gets more of the gaze than the other wrong answers passed over, except under no knowledge | share of dwell time, correct minus the other wrong answers: Study 1 +1.9 points [1.4, 2.4] (3,097 wrong trials, p ≤ 0.0005); partial +3.6 [1.5, 5.8] (177, p ≤ 0.0005); full +4.3 [0.0, 7.4] (28, p = 0.049); no knowledge +0.1 (544, p = 0.87) | `answer_hidden/wrong_trials.py`; `answer_hidden/tables/wrong_trials_correct_vs_passed_over__differences.csv` |

### Predicting the knowledge regime directly

Study 2 only. Each participant is predicted by a model trained on the others, and the AUC is
taken within each person and averaged.

| # | Finding | Latest number | From |
|---|---|---|---|
| 6.1 | Full knowledge vs none: response time plus correctness is enough; gaze adds nothing | 0.946 [0.935, 0.956]; adding every gaze feature −0.004 [−0.014, 0.006], p = 0.50 | `knowledge_detection/run.py`; `knowledge_detection/tables/logreg/full_vs_none__scores.csv`, `__pairs.csv` |
| 6.2 | Right answers only, known vs lucky guess: response time does as well as all the gaze features | response time 0.905. All features 0.891, or 0.911 when trained on right answers only and centred per person: +0.005 over time with the same changes, p = 0.62. The paper's 12 features 0.848, or 0.882 with both changes (+0.034, p ≤ 0.0005). The right answers under full and no knowledge: 842 known, 326 guesses. Two of the paper's 12 features use the answer key, and one counts selection presses | `knowledge_detection/guesses.py`; `full_vs_none_guesses__scores.csv`, `__pairs.csv` |
| 6.3 | Partial knowledge vs none: gaze without the answer key beats response time. Full knowledge vs none: it does not | partial vs none 0.756 vs 0.704, +0.052 [0.031, 0.075], p ≤ 0.0005. Full vs none +0.009, p = 0.25 | `knowledge_detection/answer_free.py`; `answer_free_gaze__scores.csv`, `__pairs.csv` |

### Where the guess lands

In `position_bias`, p-values come from 10,000 random re-placements of the answers.

| # | Finding | Latest number | From |
|---|---|---|---|
| 7.1 | Guessers pick the top answer, where the scan starts | 30.6% of 870 no-knowledge choices (p = 0.0004); 15 of 18 people above one in four | `position_bias/choice.py`; `choices__dataset-knowqa__choice_tests.csv`, `guesses__dataset-knowqa__choice_by_participant.csv` |
| 7.2 | With any knowledge, the top answer gets no extra choices | partial 23.8% (p = 0.43); full 21.8%, slightly below one in four (p = 0.036); Study 1 hunters 25.1%, gatherers 25.6% | same tests; `choices__dataset-*__choice_tests.csv` |
| 7.3 | Gaze favours the top answer in every condition; choices only when guessing | among the answers not chosen, the top one's share of the answer gaze minus the others': no knowledge +7.1 points, partial +7.6, full +10.6; Study 1 hunters +8.1, gatherers +6.9. Gaze is counted up to the final selection press | `choice.py::top_summary`; `overview__overview.csv` (written only when both studies are run) |
| 7.4 | Guessers prefer longer answers. In Study 1, readers prefer shorter ones; under partial knowledge the estimate points the same way but is not clear | odds of being chosen per doubling of length, with the answer's kind and position held fixed: no knowledge 1.32 [1.19, 1.50] (p ≤ 0.0005); partial 0.86 [0.67, 1.08] (p = 0.19); Study 1 0.90 [0.86, 0.94] (p = 0.001). Full knowledge not modelled | `choice.py::choice_models`, model `length`; `models__dataset-*__models.csv` |
| 7.5 | Fast choices favour the top answer even in Study 1, so splitting by speed cannot show that the top pull weakens with time | top answer's share of choices in each person's fastest / middle / slowest third: Study 1 30.5 / 20.2 / 25.3% (χ² = 181, p < 10⁻³⁹); Study 2 no knowledge 34.1 / 29.7 / 27.7% (p = 0.25), partial 26.5 / 17.8 / 26.8% (p = 0.015) | `position_bias/scan.py::speed_table`; `side_findings__dataset-*__speed.csv`, `__speed_tests.csv` |

### The answer screen as a decision

The project now treats the answer screen as a value-based decision (`research-context.md`). The
code is in `src/explorations/drift_diffusion/`.

| # | Finding | Latest number | From |
|---|---|---|---|
| 8.1 | Gaze cascade: in the last seconds before the final selection press, gaze settles on the answer about to be chosen, right or wrong | share of gaze on the chosen answer, four seconds before → at the press, right / wrong answers: Study 1 22.5 / 25.4% → 66.2 / 72.2%; Study 2 22.8 / 25.0% → 68.7 / 69.1%. At the press by regime: no knowledge 69.0 / 67.7%, partial 68.4 / 74.0%, full 68.3 / 60.6% (22 wrong trials) | `signatures.py::cascade_table`; `drift_diffusion/tables/gaze_cascade__dataset-*__decision.csv`, `gaze_cascade_by_condition__dataset-knowqa__chosen.csv` |

#### Attentional drift-diffusion model (aDDM)

> ## ⚠️ VERY EARLY. NOT VERIFIED. NOT A RESULT.
>
> These are the first attempts at fitting the model. They have known problems (listed under the
> table) that may make the comparisons reflect how the model was set up rather than how people
> decide. Nothing here has been checked by Diana, tested on held-out data, or rerun on all 18
> Study 2 participants. **Do not quote, present or build on any of it.**

**What it is.** `addm.py` simulates a reader choosing among the four answers while its eyes
move: the attentional drift-diffusion model of Krajbich & Rangel (2011), extended from two
options to four. It keeps a running total for each answer. Every 10 ms, the answer being looked
at gains evidence in proportion to its value and the others 0.3 times as much, plus noise. An
answer is chosen once its total leads the best other by a fixed margin. The simulated eyes
follow a reading habit learned from the real visits, by place on screen (`gaze_process.py`).

The answer values are assumed, not measured. In Study 1 and under partial knowledge the chosen
answer is worth 4 and the others 3, 2, 1; under no knowledge all four are equal; under full
knowledge the correct answer is worth 4 and the others 1. 31 variations change the values, the
eyes, the stopping rule, or fit speed and noise per person (`VARIANTS`). Each Study 1 group and
each Study 2 regime is fitted on its own, with people pooled unless the variation fits per
person. A fit is scored by how likely the real choices and decision times are under the
simulated ones (AIC: lower is better).

**What it was run on.** Fitted on 21 Nov 2026. Study 1: 19,411 trials (25 left out: 24 with no
selection press, 1 with no answer looked at). Study 2: 15 participants, 2,175 trials.

**Where.** Only in the output of `addm.ipynb` and in the fit cache
`reports/_cache/drift_diffusion/addm/`. Nothing went through `save_output`, so there is no aDDM
table or figure under `reports/explorations/drift_diffusion/`.

| # | What it shows | Number | From |
|---|---|---|---|
| 8.2 | The best-scoring variation is `combined_active_per_person`: guessed values under no knowledge, an answer must be read before it can win, a delay between deciding and pressing, faster decisions on easier questions, fitted gaps between the answer values, a boost while an answer is looked at, eyes drawn to the answer in the lead, and speed and noise per person | best of 26 for both Study 1 groups (76 and 53 ahead of the next; the variations that replay the real eyes left out); best of 29 under no knowledge (10 ahead, inside the noise of about 20); 2nd under partial knowledge (24 behind) and 3rd under full (125 behind) | `addm.ipynb` cell 13 |
| 8.3 | Making the looked-at answer gain more evidence does not improve the fit to choices and decision times | AIC with no gaze effect against the main model's 0.3: hunters 55,031 vs 57,131, gatherers 57,869 vs 59,731, partial knowledge 4,358 vs 4,420, no knowledge 5,372 vs 5,378. Full knowledge the other way: 3,694 vs 3,638 | `addm.ipynb` cell 5 (variations `theta_1` and `main`; AIC from the fresh-draw log-likelihoods printed there) |
| 8.4 | The best variation gets accuracy about right, but decides too slowly and looks too much | Study 1 hunters, model vs real: accuracy 0.845 vs 0.869; 90th percentile of decision time 10.1 vs 9.2 s; answer visits per trial 6.4 vs 5.2. Too slow with too many visits in every Study 2 regime as well (no knowledge: 9.3 vs 7.4 visits). Under no knowledge accuracy is too low: 0.285 vs 0.379 | `addm.ipynb` cell 13 |
| 8.5 | The fitted values leave the three lower-ranked answers almost worthless | in the best variation, the answers ranked 2–4 are worth 0.07–0.08 (hunters), 0.37–0.45 (gatherers) and 0.45–0.53 (partial knowledge), against 4 for the top one | `addm.ipynb` cell 13 |

**Known problems**, from `drift_diffusion/issues.md`, checked against the code and the notebook:

- **The values come from the choice.** In Study 1 and under partial knowledge, the answer the
  participant chose is given the highest value (`addm.py::value_parts`), so the model is partly
  told the answer. Its accuracy and its fit to which answer was chosen are not evidence that it
  explains the choice.
- **The score uses choices and decision times only**, even for the variations also fitted on
  gaze. It compares each real trial with the group's simulated trials pooled together, not with
  simulations of that trial.
- **The score is noisy.** Two fresh sets of simulations differ by up to 142 for one fit on
  Study 1. On Study 2, the notebook puts the noise at about 20.
- **No held-out test.** `cv.py` cross-validates by person, but it has run once, in a reduced
  form (Study 2, three variations, fewer simulations), and only the fold fits were cached. No
  held-out score exists.
- **Each fit is one search from one starting point**, with no restarts. Whether the gaps between
  the answer values can be estimated at all is unchecked; they jump between near-identical
  variations.
- **The notebook's text is behind its output.** The text before cell 13 says the best variation
  ties with `combined_per_person` under partial knowledge; the output ranks it second there, 24
  behind `pace_trial_per_person`.
- Two numbers in `issues.md` (the model chooses what the person chose on 94–96% of trials; a
  correlation of −0.99 over 84 fits) appear in no saved output and could not be checked.

**Not summarised here:** the EZ-diffusion and GLAM fits in the same folder (rerun on 7 Dec on
all 18 Study 2 participants, and not checked), and guessability (`explorations/guessability/`: how often each question
is guessed right without the text, and the no-knowledge model with the most guessable questions
left out).

---

## Not carried over

The old ledger's provenance markers, the numbers from before the September–October fixes, the
list of hazards and the notebook-only machinery are in
`archive/superseded-2026-11/findings-ledger.md`. Its open questions are in
`todo-low-priority.md`.

## Change log

Every change that moves a result goes here (`conventions.md`, "Correctness beats number
stability"). Entries from 2026-09-06 to 2026-11-07 are in the old ledger's change log.

| Date | Change | Affected | Old → New | Conclusion? |
|---|---|---|---|---|
| 2026-12-08 | **The full feature list includes the press count and the answering time per word** (Diana). `get_full_feature_cols` (`modeling/feature_sets.py`) left out `ANSWER_PRESS_NUMBER`, one of the headline model's ten features, and `total_answering_RT_normalized`, so "all features" did not contain the paper's models. Both are now in it. The list is what a model gets when no feature list is passed; every saved paper result passes its own list. `knowledge_detection` already added both, and now keeps its columns in the same order as before, so its results are unchanged. Rerun: every `answer_hidden` `main` | `answer_hidden`'s `all_features` model and its three answer-hidden versions, in the 22 of its 79 tables that show them. Every other model's rows are byte-identical | `all_features` 174 → 176 features. Study 1 balanced accuracy, averaged over the three tests: 0.865 → 0.866; the answer-hidden versions 0.643 / 0.647 / 0.644 → 0.643 / 0.647 / 0.643 (position / selected / spread), each within 0.003 on every test. Study 2, all trials: 0.854 → 0.852, the answer-hidden versions within 0.003; within one regime they move by up to 0.019 (full knowledge, by position: 0.722 → 0.740) | **none.** The answer-hidden versions of the full list still score below the chosen set (0.649) on Study 1 |
| 2026-12-08 | **`answer_hidden` is now an analysis** (Diana). Moved from `src/explorations/answer_hidden/` to `src/analyses/correctness_prediction/answer_hidden/`, its outputs from `reports/explorations/answer_hidden/` to `reports/correctness_prediction/answer_hidden/`. Every cross-validated result's saved inputs now also hold fingerprints of the fold files and of the trial ids (`run.study1_split`), so every one was computed again. `discrimination.py` has a `main`, which saves the test against the confidence rating for the first time; `showcase.py` also saves its mean P and ROC curve points. Comments, docstrings and the notebook's text corrected throughout; no computation changed. Rerun: every module's `main` | every table and figure of `answer_hidden`, now in the new folder. `knowledge_detection/overview.ipynb` reads them from there | All 74 tables saved before are byte-identical in the new folder, except `showcase_vs_confidence__auc.csv`, which gains an `n_correct` column. The figures are the same set. Not carried over: `deliberation_search__scores.csv` and `deliberation_search.png`, saved on 13 participants by no current code. New: `confidence_comparison__bins-5__tests.csv`, `confidence_comparison__bins-raw__tests.csv`, `showcase/showcase_histograms__means.csv`, `showcase/showcase_vs_confidence__curves.csv`. 4.3's model minus confidence, +0.34 [0.29, 0.39], is now in a saved table, unchanged | **none.** No number changed |
| 2026-12-08 | **`answer_hidden` scores Study 1 on the validation half only** (Diana). Its saved results pooled the validation and test halves of each fold's held-out trials, and did not record which half they scored, so a saved result could be read back after the default half changed. `run.EVAL_SPLIT = "val"` is now passed to every cross-validation in the exploration and is part of every saved result's inputs (`cache.py`). `run.py`, `deliberation.py`, `tracker.py`, `showcase.py`; the notebook's text. Rerun: `run`, the discrimination and confidence tables of its notebook, `deliberation`, `matching`, `tracker`, `showcase`. `wrong_trials` and the coefficients do not cross-validate and are unchanged | every Study 1 table under `reports/explorations/answer_hidden/tables/logreg/`. Study 2 tables are identical. The same rerun regenerated `discrimination__dataset-*` and `confidence_roc__*`, last saved on 13 participants and an older fold labelling, and saved `extended_selection`'s tables for the first time | Study 1 trials scored: both new 3,888 → 1,944; new paragraph and new participant 33,040 → 15,548 each. Balanced accuracy moves by at most 0.005 in the comparison (headline model, both new, 0.8380 → 0.8376) and by at most 0.008 in the searches. 5.2, Study 1 both new: the chosen set minus the no-tracker features +0.006 (p 0.54) → +0.008 (p 0.45); time per word alone 0.630 and the set 0.645, both unchanged. Tracker test, Study 1 new paragraph: gaze without time added to the no-tracker features, balanced accuracy +0.006 (p 0.096) → +0.009 (p 0.013), AUC p 0.049 → 0.017; the no-tracker features added to gaze, balanced accuracy +0.006 (p 0.097) → +0.008 (p 0.045). Groups search, best set on Study 1's average: base+choice+time → back_and_forth+visits+choice+time, both 0.649, with the top six within 0.001 | **value only.** No finding changes. The chosen set is still the best in the tracker search on Study 1, and within 0.001 of the best in the groups search. Two of the 42 tracker tests, both on Study 1 new paragraphs, now fall below 0.05 on balanced accuracy; with 42 tests, one or two are expected by chance |
| 2026-12-07 | **Study 2 rerun on all 18 participants** (Diana). Every Study 2 runner rerun on the finished data (2,610 trials), with no code change: `scripts/run_analysis.py --name correctness_prediction`; `regime_probability.run`; `answer_hidden` `run`, `showcase`, `tracker`, `wrong_trials`, `deliberation`, `matching`; `layout_features.run`; `knowledge_detection` `run`, `guesses`, `answer_free`; `position_bias.run`; a copy of `guessability/no_knowledge.ipynb` executed outside the repo (the notebook file itself untouched); and the drift-diffusion runner's figures, EZ and GLAM fits, without the aDDM. Both `answer_hidden.csv` tables rebuilt. Against copies of the previous tables: the Study 1 tables of `correctness_prediction`, `position_bias`, the drift-diffusion figures and EZ, and `layout_features`' fold differences are byte-identical. `answer_hidden`'s Study 1 tables move too, because they were last saved on 6–7 Nov, before the 2026-12-01 fold and pupil changes and the first-encounter change above: Study 1 "both new" trials 7,776 → 3,888, answer-hidden versions' balanced accuracy down by up to 0.020 there and by at most 0.007 averaged over the three tests, the paper's models within 0.005. GLAM's Study 1 fit table also changes (it predated later changes to `glam.py`) | the Study 2 section of this file, and the tables under `reports/correctness_prediction/tables/logreg/` (Study 2 only) and `reports/explorations/{regime_probability, answer_hidden, layout_features, knowledge_detection, position_bias, guessability, drift_diffusion}/`. Not regenerated, because no runner writes them: `answer_hidden`'s `confidence_roc__*`, `discrimination__dataset-*`, `deliberation_search__scores.csv`; `knowledge_detection`'s `knowledge_vs_none__*`; the aDDM fits | 13 participants (15 for 4.5 and the layout rows) → 18. 4.4 partial − none +0.017 (p 0.67) → +0.047 (p 0.12). 4.5 0.763 / 0.767 / 0.865 → 0.771 / 0.791 / 0.867. 5.1 answer-hidden set 0.550 / 0.655 / 0.722 → 0.547 / 0.658 / 0.729. 5.2 partial: balanced accuracy +0.022 (p 0.044) → +0.007 (p 0.51); AUC +0.021 (p 0.13) → +0.022 (p 0.035). 5.3 full knowledge +3.7 (p 0.057, 16 wrong trials) → +4.3 (p 0.049, 28). 6.1 0.947 → 0.946; gaze added −0.009 → −0.004. 6.2 response time 0.896 → 0.905; all features with both changes minus time −0.020 (p 0.30) → +0.005 (p 0.62); the paper's 12 with both changes 0.876 → 0.882. 6.3 +0.064 (p 0.029) → +0.052 (p ≤ 0.0005). 7.1 31.7% → 30.6%, 12 of 13 → 15 of 18 people. 7.2 full knowledge 21.7% (p 0.06) → 21.8% (p 0.036). 7.3 partial +6.4 → +7.6, full +9.4 → +10.6. 7.4 no knowledge 1.30 → 1.32; partial 0.78 (p 0.034) → 0.86 [0.67, 1.08] (p 0.19). 7.5 Study 2 no knowledge p 0.10 → 0.25; partial p 0.083 → 0.015. 7.6 signs added to the paper's model, no knowledge +0.005 (p 0.043) → +0.005 (p 0.004). 8.1 Study 2 at the press 71.2 / 71.8% → 68.7 / 69.1% | **Three conclusions changed.** **5.2:** under partial knowledge the answer-hidden set no longer beats the no-eye-tracker features on balanced accuracy; it now does on AUC, by a similar small amount, so the gain is small and depends on the measure. **6.2:** response time no longer does best on right answers; all the gaze features, trained on right answers and centred per person, now tie with it. **7.4:** under partial knowledge the preference for shorter answers is no longer clear (p 0.19); it still holds in Study 1. Smaller: under full knowledge the top answer is now chosen slightly less than one time in four (p 0.036), which does not change 7.2's point; 5.3's full-knowledge difference now just passes 0.05; 6.3 is stronger. The rest: value only |
| 2026-12-07 | **The Study 2 section of this file rebuilt from the code** (Diana). Every row now names the code and the saved table or notebook it comes from, and how many participants it rests on; nothing is taken from the 11 Nov slides. The aDDM fits are summarised for the first time, marked as unverified. No code and no saved output changed | this file only | Data: 13 participants, 1,885 trials → 18, 2,610 where a number on all 18 exists (the `knowledge_regimes` notebook); most saved tables still rest on 13 or 15. On all 18: mean P 0.37 / 0.58 / 0.73 → 0.36 / 0.59 / 0.72; no-knowledge AUC 0.87 → 0.856 (wrong guesses 393 → 544); balanced accuracy 0.78 / 0.77 / 0.86 → 0.771 / 0.791 / 0.867 (wrong answers under full knowledge 16 → 28); model probability against confidence under no knowledge r 0.08, p 0.18 → 0.07, p 0.050. Rows corrected against their own tables: 5.2 compared the answer-hidden set with time alone (0.61), but the test is against everything measurable without an eye tracker (0.633), and it holds on balanced accuracy only (AUC p = 0.13); 7.4 said people with knowledge have no length preference, but they choose shorter answers (partial 0.78, Study 1 0.90); 5.1's ranges were in no saved table and are replaced by the saved values. New rows from saved tables: 4.4, 7.6, 7.7. The gaze cascade moved to 8.1, with Study 2's own numbers | **4.6 (was 4.5): weaker than stated.** Under no knowledge the model's probability now follows confidence at p = 0.050 (0.038 with correctness held fixed), not p = 0.18, though the correlation stays small (0.07). **5.2 and 7.4: corrected readings** of saved tables (see Old → New). The rest: value only |
| 2026-12-07 | **The last answer looked at places fixations by the nearest-word rule** (Diana). `last_answer_area_visited_lbl` / `_loc` took the answer word whose last fixation started latest, from the word table, which counts only fixations inside a word's box. They are now the last answer in the trial's fixation sequence (`fix_by_label` / `fix_by_loc`), so a fixation next to the words counts for the nearest word, as everywhere else in the pipeline. A trial with no fixation on any answer is left empty, and the build prints how many, instead of getting an answer picked arbitrarily. `features/last_visited.py`; `ingest/registry.py` (the entry now runs after the fixation sequences); `explorations/answer_location/answer_loc_data.py` now prints how many trials it leaves out for a missing last location. The three tables of all four datasets rebuilt (Study 1: the first step only). Against copies of the previous tables: only these two columns change, in the trial tables, where they also move position; the word tables, area tables, side files and `model_ready` tables are byte-identical | nothing reported: the column is in no model table, analysis or saved figure. It is read by `explorations/answer_location/` (parked, does not run) and appears in a saved output of `notebooks/presentations/presentation_prep.ipynb`. Not regenerated | Study 1: changed on 2,871 of 19,436 trials (hunters 1,361, gatherers 1,510). Of the 28 trials with no answer word fixated, which got an arbitrary answer, 19 now have one by the nearest-word rule and 9 are empty. Study 2: changed on 298 of 2,610; the one trial with no answer word fixated now has one; 0 empty. Pilots: `second_test` 40 of 340 changed, 4 empty; `testrun_qa` 2 of 36. In almost every changed trial the deciding fixation is the trial's last, landing just off an answer's words (Study 1 median 1.8 from the nearest word, in the tracker's distance units). Last answer looked at = chosen answer: Study 1 69.20% → 70.01%, Study 2 63.83% → 64.41% | **value only.** No reported result uses the column |
| 2026-12-07 | **First-encounter pupil is the pupil of the area's first fixation** (Diana). `first_encounter_avg_pupil_size` and its z-score took the area's first word *by position* among the words looked at, averaged over all fixations on that word. They now take the first fixation in the area *in time*, with fixations placed on the nearest word (the scan-sequence rule). On the answer screen a single opening look at the question is skipped, as in the scan sequences. Both screens, all four datasets. `features/area_metrics.py::first_encounter_pupil_size`, `features/sequences.py::place_in_time_order`, `features/pupil.py`, `ingest/build.py`. All four datasets rebuilt. Against copies of the previous tables: only the first-encounter columns change (2 in each area table, 10 in each `model_ready` table, 3 in `paragraph_spans.csv`); the word tables, trial tables and pupil baselines are identical | the first-encounter pupil panels and mixed models of `attention_allocation`; the first-encounter matching figures of `correctness_by_length`; anything built on `GENERAL_FEATURES` / `ALL_FEATURES` (feature search, `run_full_features_correctness_bundle` with no feature list). The saved feature sets in `configs/feature_sets/` do not use it, so no paper model changes. Regenerated with `scripts/run_analysis.py`: `attention_allocation`, `correctness_by_length`. Not regenerated: the notebooks, the explorations (`answer_hidden`'s preference matching uses this measure), `answer_hidden.csv` on both studies | Study 1 answer areas with a value: A 19,183 → 19,379, B 18,652 → 18,930, C 18,607 → 18,915, D 18,650 → 18,966 (the gain is fixations placed by the nearest-word rule); question 13,621 → 5,343 (the opening look is skipped, and most trials have no later one). Mean z: A 0.116 → 0.164, B 0.122 → 0.220, C 0.126 → 0.229, D 0.143 → 0.236, question 0.030 → −0.268. Correlation between old and new: A 0.47, B 0.72, C 0.74, D 0.76; paragraph spans critical 0.77, distractor 0.82, outside 0.90. Study 2 answer areas: correlation 0.57–0.77, mean z up by 0.07–0.10. Mixed models, first-encounter pupil: pairs significant after Holm 12 → 11 of 72 (8 gained, 9 lost); the other nine measures identical. Matching figures, first-encounter pupil: accuracies move by at most 0.007 | **Conclusion changed for finding 1.8.** On trials where A was chosen, the first look at A now has a smaller pupil than the first look at each other answer (all participants, Holm p < 10⁻⁸ for each; hunters and gatherers separately, Holm p ≤ 0.0013). Before, only A vs D differed (Holm p = 0.022). The pairs that differed on trials where C or D was chosen no longer do. The matching figures: value only. The same rerun refreshed `correctness_by_length`'s scan-length and back-and-forth tables, which had been saved on 20 and 26 Sep 2026, before changes logged since. Their counts move (back-and-forth present 5,469 → 5,315 trials, odds ratio 0.70 → 0.67), but every comparison keeps its direction and its significance at 0.05, and the new numbers are the ones finding 2.1 already quotes. The rerun also saved settings that had never been saved (XYXY pattern, thresholds 6 and 7, two continuous settings) |
| 2026-12-01 | **Pupil size is z-scored within its trial** (Diana). The baseline (average and SD) is the trial's own fixations on that screen, instead of all of the person's fixations on that screen: on both screens, in all four datasets. KnowQA's choice of one baseline per person or per session is removed. A trial with fewer than two pupil readings has no SD, so its pupil z-scores are left empty (Diana's ruling), and the build prints how many: on the answer screen 7 of 19,436 trials in Study 1, 0 of 2,175 in Study 2, 4 of 340 in the `second_test` pilot (trials with no fixation at all); on the paragraph screen 0. `features/pupil.py`, its callers, `ingest/knowqa.py`. All four datasets rebuilt. Against copies of the previous tables: the same trials, and in Study 1 and Study 2 only the 40 pupil z columns change (12 in `paragraph_spans.csv`). Scored after the fold change below, so this entry isolates the pupil change | every result built on a pupil z-score: the four `select_*` models (the headline among them) on both studies, the pupil panels and mixed models of `attention_allocation`, the paragraph pupil features. Models without pupil features score exactly as before. Regenerated with `scripts/run_analysis.py`: `correctness_prediction` and `error_analysis` (saved under `tables/logreg/` and `figures/logreg/`; the saved tables match the in-memory scores exactly), and `attention_allocation`. Not regenerated: the analyses run from their notebooks (the coefficient and mixed-model figures, `person_variance`, `knowledge_regimes`), the explorations, and `l1_onestop/features/answer_hidden.csv` | Headline pupil feature `mean_max_fix_pupil_size_z__correct`, Study 1: mean 0.176 → 0.265, SD 0.847 → 0.729, correlation between old and new 0.65. Empty cells: headline model 253, unchanged; pupil z columns 8,461 → 8,467 over the five areas, 10,021 → 10,028 over all ten. Study 1, pooled val + test, balanced accuracy, headline model: `both` 0.8364 → **0.8380**, `new_item` 0.8275 → 0.8266, `new_subject` 0.8293 → 0.8273, average 0.8311 → 0.8306. `select_1` (attention only): `both` 0.7983 → 0.7900, average 0.7925 → 0.7890. The headline model's pupil coefficient (fitted on all of Study 1, per SD): −0.182 → **−0.066**, clustered Wald interval [−0.239, −0.126] → [−0.121, −0.011], clustered bootstrap (5,000) [−0.239, −0.127] → [−0.122, −0.010]; all 12 coefficients still significant by both. Error analysis, test "both new": FN / FP 306 / 46 = 6.65 → 309 / 44 = 7.02; errors balance at p 0.444 → 0.449. Study 2, headline model: no knowledge 0.7691 → 0.7626, partial 0.7555 → 0.7668, full 0.8660 → 0.8653, all 0.7983 → 0.7994; `select_1` full knowledge 0.8339 → 0.8084 | **value only, but two orderings flip by small margins.** On Study 1, attention alone now scores slightly below last look alone, on `both` (0.790 vs 0.794) and on average (0.789 vs 0.790); finding 3.2 already calls them about equal. On Study 2, the headline model now scores partial knowledge above no knowledge (0.767 vs 0.763), the other way round from before. The pupil coefficient keeps its sign but shrinks to about a third. **Conclusion changed for finding 1.8:** in `attention_allocation`'s mixed models, on trials where A was chosen (all participants), pupil size at the first look now separates answer A from answer D (uncorrected p 0.342 → 0.004, Holm 1.000 → 0.022); the other five pairs still do not. Over all four pupil measures, 10 answer pairs became significant and 11 stopped being so (pairs marked significant 91 → 90 of 288). The same rerun also refreshed `num_label_visits`, whose saved tables predated an earlier change to that measure (1 pair gained, 1 lost) |
| 2026-12-01 | **The crossing pairs go back to their original labels** (Diana). A validation participant reading a test paragraph is test "new item" again, and a test participant reading a validation paragraph is test "new participant", instead of test "both new". Reason: results on validation can inform choices made while building the model, so a validation participant or paragraph is not new by the time of the test. This is the rule of the lab's fold code and of `HuntersFolds` / `GatherersFolds`, and undoes the old ledger's 2026-10-16 entry. `src/vendor/cv_folds/create_merge_folds_csv.ipynb`, cells 14–17: the regime table, and a new check that each participant and paragraph is labelled new exactly when it was not seen before its half (the old files fail it in every fold: 18 participants, 26–40 paragraphs). `HuntersRefolded` and `GatherersRefolded` rebuilt from those cells: per group, exactly 1,944 trials move (156–240 per fold), nothing else changes, and `HuntersRefolded` is now byte-identical to `HuntersFolds` | every cross-validated Study 1 result, through the `test_*` regimes of all three novelties. Training sets and the `val_*` regimes are unchanged. Old and new computed in memory with the same code (`run_model_comparison`, `run_crossval_predictions`); `reports/correctness_prediction/` and `reports/error_analysis/` were regenerated after the pupil change below, so they hold both changes; the explorations that cross-validate Study 1 (`answer_hidden`) are not regenerated | Pooled val + test, 10 folds, balanced accuracy. Trials scored: `both` 7,776 → 3,888 (test half 5,832 → 1,944); `new_item` and `new_subject` 31,096 → 33,040 each. Headline model (`select_1_plus_last_confirm`): `both` 0.8351 → **0.8364**, `new_item` 0.8273 → 0.8275, `new_subject` 0.8288 → 0.8293, average 0.8304 → 0.8311. `both`, other models: `select_1` 0.7946 → 0.7983, `last_confirm_compact` 0.7906 → 0.7943, `correct_mean_wrong_RT` 0.7565 → 0.7474, `total_answering_RT_normalized` 0.6454 → 0.6297. Error analysis, test "both new" regime: FN / FP 973 / 124 = 7.85 → **306 / 46 = 6.65**; errors balance at p 0.479 → 0.444. Test `new_item` 7.62 → 7.66, test `new_subject` 7.52 → 7.68 | **value only.** The models keep their order, and the two `both` scores the 2026-10-16 entry reports return exactly to their values before it. The FN / FP imbalance in the strictest regime shrinks but stays large, and now rests on a third as many trials |
