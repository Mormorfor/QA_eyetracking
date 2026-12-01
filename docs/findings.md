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
| 1.8 | Pupil size at the first look does not separate the answers | **no longer holds for A vs D** since pupil is z-scored within its trial: on trials where A was chosen, A and D differ (Holm-adjusted p = 0.022); the other five pairs do not (Holm p ≥ 0.10). Before that change, all pairs p ≥ 0.14 | `reports/attention_allocation/tables/area_pairwise_sig__pairwise.csv`; change log, 2026-12-01 |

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

13 participants, 1,885 trials (625 no knowledge, 620 partial, 640 full) in the 11 Nov slides.
Small sample: descriptive, not inferential. Unless a row says otherwise, the model is the Study
1 model above, trained on Study 1 and applied unchanged.

### What the Study 1 model reads

| # | Finding | Latest number | From |
|---|---|---|---|
| 4.1 | The model orders the regimes as hoped | mean predicted P(correct): no knowledge 0.37, partial 0.58, full 0.73 | slide 13; `analyses/correctness_prediction/knowledge_regimes/` |
| 4.2 | …but accuracy differs between regimes just as much, so any correctness predictor would give this ordering | correct: 37% / 80% / 97.5% | slide 14 |
| 4.3 | Under no knowledge it tells lucky guesses from wrong guesses, so it reads the choice, not knowledge | AUC 0.87; mean P 0.65 for 232 right guesses vs 0.20 for 393 wrong ones | slides 15–16; `explorations/regime_probability/` |
| 4.4 | Balanced accuracy by regime | 0.78 / 0.77 / 0.86. Only 16 wrong trials under full knowledge, so comparing regimes this way was questioned at the meeting | slide 20 |
| 4.5 | The model's probability does not track confidence under no knowledge | r = 0.08 (p = 0.18); partial 0.36, full 0.18, all 0.43 | old ledger change log, 2026-10-16, on the data at that time |
| 4.6 | Gaze cascade: in the last second before the press, gaze settles on the answer about to be chosen, right or wrong | Study 1: from about 22–25% four seconds before to 66% (chose right) and 72% (chose wrong) at the press | slide 18; `explorations/drift_diffusion/` |

### With the answer key hidden from the model

| # | Finding | Latest number | From |
|---|---|---|---|
| 5.1 | Without knowing which answer is correct, the model is near chance under no knowledge and improves with knowledge | balanced accuracy 0.54–0.56 / 0.64–0.66 / 0.67–0.73 (three answer-hidden versions) | slide 22; `explorations/answer_hidden/` |
| 5.2 | Answer-hidden gaze does about as well as response time alone; the one exception is partial knowledge | Study 1: 0.65 vs 0.65; partial knowledge: gaze 0.66 vs time 0.61 (p < 0.05) | slide 24; same |
| 5.3 | On wrong answers, the correct answer still gets more looking than the other wrong answers passed over, except under no knowledge | partial +4.0 points (p < 0.001), Study 1 +1.9 (p < 0.001), full +3.7 (p = 0.06, 16 errors), no knowledge −0.1 (p = 0.78) | slide 32; `answer_hidden/wrong_trials.py` |

### Predicting the knowledge regime directly

Within-person AUC, leave one participant out.

| # | Finding | Latest number | From |
|---|---|---|---|
| 6.1 | Full knowledge vs none: response time plus correctness is enough; gaze adds nothing | 0.95; adding all gaze features −0.01 (n.s.) | slide 26; `explorations/knowledge_detection/` |
| 6.2 | Right answers only, known vs lucky guess: time does best | time 0.90; the 12 gaze features 0.83 (0.88 if trained on right answers and centred per person) | slides 28–30; same |
| 6.3 | Partial knowledge vs none: answer-hidden gaze beats time | 0.76 vs 0.69 (p < 0.05) | slide 31; `knowledge_detection/answer_free.py` |

### Where the guess lands

| # | Finding | Latest number | From |
|---|---|---|---|
| 7.1 | Guessers pick the top answer, where the scan starts | 32% of 625 guesses (p ≤ 0.0001); 12 of 13 people above one in four | slide 35; `explorations/position_bias/` |
| 7.2 | With any knowledge, the top answer gets no extra choices | partial 23%, full 22%, Study 1 25–26% | slide 37 |
| 7.3 | Gaze favours the top answer in every condition; choices only when guessing | the unchosen top answer gets 6–9 points more gaze everywhere | slide 38 |
| 7.4 | Guessers prefer longer answers; readers do not | odds of being chosen per doubling of length: no knowledge 1.30, partial 0.78, Study 1 0.90 | slide 39 |
| 7.5 | Correction: fast choices favour the top even in Study 1, so splitting by speed cannot show that time weakens the top pull. The remark at the meeting that the bias shrinks with time does not hold | — | slide 39 |

**Not summarised here:** guessability (per-item guess rates from Prolific and the pilot, and
the no-knowledge model with the most guessable questions removed), in
`explorations/guessability/`; and the drift-diffusion fits (EZ-diffusion, GLAM), started in
`explorations/drift_diffusion/`.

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
| 2026-12-01 | **Pupil size is z-scored within its trial** (Diana). The baseline (average and SD) is the trial's own fixations on that screen, instead of all of the person's fixations on that screen: on both screens, in all four datasets. KnowQA's choice of one baseline per person or per session is removed. A trial with fewer than two pupil readings has no SD, so its pupil z-scores are left empty (Diana's ruling), and the build prints how many: on the answer screen 7 of 19,436 trials in Study 1, 0 of 2,175 in Study 2, 4 of 340 in the `second_test` pilot (trials with no fixation at all); on the paragraph screen 0. `features/pupil.py`, its callers, `ingest/knowqa.py`. All four datasets rebuilt. Against copies of the previous tables: the same trials, and in Study 1 and Study 2 only the 40 pupil z columns change (12 in `paragraph_spans.csv`). Scored after the fold change below, so this entry isolates the pupil change | every result built on a pupil z-score: the four `select_*` models (the headline among them) on both studies, the pupil panels and mixed models of `attention_allocation`, the paragraph pupil features. Models without pupil features score exactly as before. Regenerated with `scripts/run_analysis.py`: `correctness_prediction` and `error_analysis` (saved under `tables/logreg/` and `figures/logreg/`; the saved tables match the in-memory scores exactly), and `attention_allocation`. Not regenerated: the analyses run from their notebooks (the coefficient and mixed-model figures, `person_variance`, `knowledge_regimes`), the explorations, and `l1_onestop/features/answer_hidden.csv` | Headline pupil feature `mean_max_fix_pupil_size_z__correct`, Study 1: mean 0.176 → 0.265, SD 0.847 → 0.729, correlation between old and new 0.65. Empty cells: headline model 253, unchanged; pupil z columns 8,461 → 8,467 over the five areas, 10,021 → 10,028 over all ten. Study 1, pooled val + test, balanced accuracy, headline model: `both` 0.8364 → **0.8380**, `new_item` 0.8275 → 0.8266, `new_subject` 0.8293 → 0.8273, average 0.8311 → 0.8306. `select_1` (attention only): `both` 0.7983 → 0.7900, average 0.7925 → 0.7890. The headline model's pupil coefficient (fitted on all of Study 1, per SD): −0.182 → **−0.066**, clustered Wald interval [−0.239, −0.126] → [−0.121, −0.011], clustered bootstrap (5,000) [−0.239, −0.127] → [−0.122, −0.010]; all 12 coefficients still significant by both. Error analysis, test "both new": FN / FP 306 / 46 = 6.65 → 309 / 44 = 7.02; errors balance at p 0.444 → 0.449. Study 2, headline model: no knowledge 0.7691 → 0.7626, partial 0.7555 → 0.7668, full 0.8660 → 0.8653, all 0.7983 → 0.7994; `select_1` full knowledge 0.8339 → 0.8084 | **value only, but two orderings flip by small margins.** On Study 1, attention alone now scores slightly below last look alone, on `both` (0.790 vs 0.794) and on average (0.789 vs 0.790); finding 3.2 already calls them about equal. On Study 2, the headline model now scores partial knowledge above no knowledge (0.767 vs 0.763), the other way round from before. The pupil coefficient keeps its sign but shrinks to about a third. **Conclusion changed for finding 1.8:** in `attention_allocation`'s mixed models, on trials where A was chosen (all participants), pupil size at the first look now separates answer A from answer D (uncorrected p 0.342 → 0.004, Holm 1.000 → 0.022); the other five pairs still do not. Over all four pupil measures, 10 answer pairs became significant and 11 stopped being so (pairs marked significant 91 → 90 of 288). The same rerun also refreshed `num_label_visits`, whose saved tables predated an earlier change to that measure (1 pair gained, 1 lost) |
| 2026-12-01 | **The crossing pairs go back to their original labels** (Diana). A validation participant reading a test paragraph is test "new item" again, and a test participant reading a validation paragraph is test "new participant", instead of test "both new". Reason: results on validation can inform choices made while building the model, so a validation participant or paragraph is not new by the time of the test. This is the rule of the lab's fold code and of `HuntersFolds` / `GatherersFolds`, and undoes the old ledger's 2026-10-16 entry. `src/vendor/cv_folds/create_merge_folds_csv.ipynb`, cells 14–17: the regime table, and a new check that each participant and paragraph is labelled new exactly when it was not seen before its half (the old files fail it in every fold: 18 participants, 26–40 paragraphs). `HuntersRefolded` and `GatherersRefolded` rebuilt from those cells: per group, exactly 1,944 trials move (156–240 per fold), nothing else changes, and `HuntersRefolded` is now byte-identical to `HuntersFolds` | every cross-validated Study 1 result, through the `test_*` regimes of all three novelties. Training sets and the `val_*` regimes are unchanged. Old and new computed in memory with the same code (`run_model_comparison`, `run_crossval_predictions`); `reports/correctness_prediction/` and `reports/error_analysis/` were regenerated after the pupil change below, so they hold both changes; the explorations that cross-validate Study 1 (`answer_hidden`) are not regenerated | Pooled val + test, 10 folds, balanced accuracy. Trials scored: `both` 7,776 → 3,888 (test half 5,832 → 1,944); `new_item` and `new_subject` 31,096 → 33,040 each. Headline model (`select_1_plus_last_confirm`): `both` 0.8351 → **0.8364**, `new_item` 0.8273 → 0.8275, `new_subject` 0.8288 → 0.8293, average 0.8304 → 0.8311. `both`, other models: `select_1` 0.7946 → 0.7983, `last_confirm_compact` 0.7906 → 0.7943, `correct_mean_wrong_RT` 0.7565 → 0.7474, `total_answering_RT_normalized` 0.6454 → 0.6297. Error analysis, test "both new" regime: FN / FP 973 / 124 = 7.85 → **306 / 46 = 6.65**; errors balance at p 0.479 → 0.444. Test `new_item` 7.62 → 7.66, test `new_subject` 7.52 → 7.68 | **value only.** The models keep their order, and the two `both` scores the 2026-10-16 entry reports return exactly to their values before it. The FN / FP imbalance in the strictest regime shrinks but stays large, and now rests on a third as many trials |
