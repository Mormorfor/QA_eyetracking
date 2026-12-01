# Pitfalls

The things that will trip you up in this codebase. Each one is a fact about how the
code works and what goes wrong if you forget it.

---

## 1. Three different "one row per" live in this project

| Grain | One row per | Files |
|---|---|---|
| **interest area** | one word, in one area, in one trial, for one participant | `interim/interest_areas.csv` |
| **area** | one of the five screen areas, in one trial | `interim/areas_answers.csv` |
| **trial** | one participant × trial | `interim/trials.csv`, `features/model_ready.csv` |

A trial has 30–60 words on screen, so an interest-area frame holds about **39 rows per
trial**. Trial-level values get copied onto every one of those rows.

This is the single easiest way to get a wrong number here. The value in the column looks
right; the count is 39× too big. A test that should see 19,436 trials sees 760,628 rows and
reports a p-value of zero.

**So: any statistical test about a trial must run on a trial-level frame.** If you only have
the interest-area frame, collapse it first with
`groupby([TRIAL_INDEX, participant_id]).first()`.

The three correctness Fisher tests take the trial frame directly and refuse to run on
anything with a duplicated `(participant_id, TRIAL_INDEX)`.

---

## 2. A per-word average mixes two different things

For a word nobody looked at, the tracker writes:

| Column | Value | Why |
|---|---|---|
| `IA_DWELL_TIME` | `0` | dwell is the sum of fixation durations, and there were none |
| `IA_FIXATION_COUNT` | `0` | same |
| `IA_FIRST_FIXATION_DURATION` | `"."` | a fixation of length zero does not exist, so there is nothing to write |
| pupil size | `"."` | only measured during a fixation |

All four say the same thing: no fixation landed here. They just spell it differently.

Now average over every word in an area. If you include the unread words as zeros, you get

```
per-word mean = (how hard the read words were read) × (what fraction got read)
```

The second half is just `skip_rate` again. So the metric carries the coverage signal twice —
once on its own and once inside every other metric.

Whether that matters depends on how much the first half actually varies. Divide each metric
by the fraction of words that were read, and you recover the per-read-word value:

| Metric | Answers A → D | Spread | What that means |
|---|---|---|---|
| first fixation duration | 192.2 · 184.8 · 181.9 · 181.2 ms | **6%** | almost nothing beyond coverage — averaged with unread words as 0, it would be `skip_rate` wearing a hat |
| dwell time | 381.2 · 323.3 · 296.5 · 284.7 ms | **34%** | real signal on top of coverage |
| fixation count | 1.911 · 1.693 · 1.581 · 1.536 | **24%** | real signal on top of coverage |

A word inside the chosen answer genuinely gets more time and more fixations *when it is
read*. First fixation duration does not. Averaged with unread words as 0, its differences
between answers would be entirely about how often the words got read. That is why it leaves
unread words out (next table), and why, measured that way, it barely separates the answers.

### Which metrics include unread words, and which don't

| | Convention | Why |
|---|---|---|
| dwell time, fixation count | **include** them as 0 | these measure *how much attention the area got*, and zero is a real amount of attention |
| first fixation duration, pupil size | **exclude** them | these are properties *of a fixation*, and there wasn't one |

**This asymmetry is on purpose. Do not "fix" it.** Four metrics sitting next to each other in
`AREA_METRIC_COLUMNS_MODELING` handle missing words two different ways, and it looks like an
oversight. It isn't.

The practical consequence: dwell time and fixation count measure attention per *available*
word, not per word read. Their coefficients mix coverage and intensity, and that is what the
paper should say they measure.

### A zero reading time is not ambiguous

All five areas exist on every trial — the question and four answers are always on screen, and
every paragraph has all three spans. So a `0` in the RT, TFD or TimeSinceOffset family means
one thing only: **nobody looked at that area.** Those families contain no NaN at all, only
zeros. That zero is real data and needs no special handling.

### Where missing values do need care

Pupil size and first fixation duration follow the exclude convention, so they are the two
families that carry genuine NaN — one cell for every area a participant never fixated. The
z-scored pupil has a few more: a trial with only one pupil reading has no SD, so its one fixated
area has no z-score either (7 trials on L1, `data-pipeline.md` §8).

On L1:

| | First fixation duration | Pupil size, z-scored |
|---|---|---|
| the five area columns | **8,461** — question 5,810 · A 253 · B 784 · C 829 · D 785 | **8,467** — question 5,815 · D 786, the rest the same |
| all ten columns (areas plus the five contrasts) | **10,021** | **10,028** |

The contrasts inherit NaN unevenly, which matters if you quote either number. `__wrong_mean`
is NaN only when all three wrong answers have no value (first fixation duration 158 trials,
pupil 159). `__contrast`, `__distance_furthest` and `__distance_closest` are NaN when *either*
side is (383 trials).

**The model fills every NaN with `0`.** For a z-scored pupil that asserts "this area had
exactly this trial's average pupil size" for an area they never looked at — a specific
claim, and a false one. The fill is a deliberate choice, and `conventions.md` has the
reasoning; what matters here is that you know those cells are assumptions, not measurements.

In the headline model it is **253 cells, 1.3% of trials**, all in
`mean_max_fix_pupil_size_z__correct`. The other nine features have none.

For first fixation duration the fill does something more specific, covered next.

### When first fixation duration is just skip rate, and when it isn't

| Where | Unread words and areas | Skip rate in disguise? |
|---|---|---|
| the per-area value, `mean_first_fixation_duration`, on all four datasets | unread words left out; an area with no word read is NaN, never 0 | **No.** On L1's answers its correlation with `skip_rate` is −0.02 to +0.03 |
| `attention_allocation` (bar plots, heatmaps, mixed models) and preference matching | NaN areas left out | **No.** Each answer's `n` counts only the trials where it was read, so `n` differs between answers |
| the model | NaN filled with `0` | **Yes, in the filled cells.** Real values average 185 ms on L1 (SD 56), so a filled 0 on one answer (`__answer_X`, `__correct`, `__wrong_mean`) sits 3.3 SD below the mean and in effect says "this answer was never looked at", which is `skip_rate` = 1. On a difference (`__contrast`, `__distance_*`) a filled 0 says "no difference" instead |

No saved feature set in `configs/feature_sets/` uses first fixation duration, so the last row
matters for feature search and the explorations, not for the paper's models.

The question area is the one place the value tracks skipping on its own: −0.26 on L1, −0.43 on
KnowQA. Unread words are already left out there too, so this is a real relationship in the data,
not one built in by the averaging.

---

## 3. A person's opening-scan features depend on which of their trials you use

Some features describe a person, not a single trial. These are the opening-scan features:
`dominance_score_*`, `breaks_pattern_*`, `strategy_distance_*` and `breaks_x_dominance_*`. A
person's opening scan on a trial is the first four places they look on the answer screen, in
order (§4). Each feature comes in two versions: `_with_q` counts looks at the question, `_no_q`
leaves them out.

The features are built in two steps:

1. Find each person's usual scan: the opening scan they use most often.
2. Compare every trial with it. `dominance_score` is the share of the person's trials that use
   their usual scan. `breaks_pattern` is 1 when a trial does not use it. `strategy_distance`
   says how different the trial's scan is from it.

Step 1 uses only the trials you give the function. Give it a different set of trials and the
same person can get a different usual scan, and so different values in all of these features.
Nothing warns you when this happens.

### Choosing which trials are used

`build_trial_level_pattern_features` in `features/strategies.py` has two optional arguments for
this. `features/build.py` passes them on as `pattern_scope_df` and `pattern_scope_by`.

**`scope_df` is a DataFrame of trials** The usual scan is found from
these trials.

- Leave it out, and the usual scan is found from `df`: the same trials you are building
  features for.
- Pass a DataFrame, and the usual scan is found from it instead. It can contain trials that
  are not in `df`. For example, `df` holds one person's 48 no-knowledge trials and `scope_df`
  holds all 145 of their trials. You get features for the 48 trials, and the usual scan they
  are compared with comes from all 145.


**`scope_by` is a list of column names.** It splits each person's trials by those columns and
finds one usual scan for each part. With `scope_by=["regime"]`, each Study 2 participant gets
one usual scan per knowledge regime. Leave it out, and each person gets one usual scan from all
their trials.

### Check how many trials a score came from

Every row has `n_strategy_trials_with_q` and `n_strategy_trials_no_q`: the number of trials the
usual scan was found from. A score of 0.5 looks the same whether it came from 145 trials or
from 48; only this count tells them apart. On KnowQA, about 145 means all of a person's
trials, and about 48 means one knowledge regime.

### Study 1 and Study 2 differ here

**Study 1 (L1):** each person is in one group only, hunters or gatherers. Keeping one group
removes whole people. Everyone left still has all their trials, so their usual scan does not
change.

**Study 2 (KnowQA):** each person did all three knowledge regimes, over several sessions.
Keeping one regime keeps the person but only about a third of their trials, so their usual scan
can change. On KnowQA, finding the usual scan per regime instead of from all trials changes
`breaks_pattern_no_q` on 52 of 300 no-knowledge trials.

So do not assume Study 2 behaves like Study 1 here.

Sessions also split a KnowQA person's trials. The usual scan uses all of a person's sessions
together unless you ask otherwise: pass `scope_by=["session_id"]` for one per session. The
pupil features are not affected, because each pupil size is measured against its own trial
(`features/pupil.py`).

### When this matters

**Cross-validation.** The ready-made model table (`load_model_ready()`) finds each person's
usual scan from all their trials, including the ones set aside for testing. When training and
test trials are both cut from this table, the training rows carry information from the test
trials.

- This can only happen in the `new_item` test set, where the same people are in training and
  test. In `new_subject` and `both`, the test people are not in training.
- What reaches the training rows is eye data from the test trials (which scan the person
  used), never whether they answered correctly.
- The saved feature sets in `configs/feature_sets/` do not use these features.
  `GENERAL_FEATURES` and `ALL_FEATURES` do, and so does `run_full_features_correctness_bundle`
  (`analyses/correctness_prediction/run.py`) when it is not given a feature list, because it
  then uses every feature.
- Only `analyses/correctness_prediction/comparison.py` refuses to run a model with these
  features. `modeling/crossval.py` and `run.py` do not check: they run, and say nothing.
- To cross-validate a model that uses them, call `modeling/crossval.py` with
  `rebuild_features=True`. It rebuilds the features separately for the training trials and
  for each test set, each from its own trials only. The test sets are new participants, new
  paragraphs, or both; the code calls them `regime`, which has nothing to do with Study 2's
  knowledge regimes. Each test set has to use its own trials, because a new participant has no
  training trials to find a usual scan from. This works for Study 1 only.

**The pupil features do not have this problem.** Each pupil size is z-scored against the
average and SD of its own trial's fixations on that screen (`features/pupil.py`), so no other
trial goes into it, held out or not.

**Study 2's test of the L1 model uses all of a person's trials, on purpose.**
`knowledge_regimes/comparison_runs.py` finds each person's usual scan from all their KnowQA
trials, and only then splits the trials by regime. That way the features mean the same as when
the L1 model learned them: something about the person, not about one regime. A usual scan per
regime answers a different question, whether a person's scan changes with what they know, and
the two can differ a lot. Computed per regime, participant 4000's `dominance_score_no_q` is
0.224 under full knowledge and 0.630 under partial knowledge.

**Any filter that keeps a person but removes some of their trials**, for example keeping only
correct trials. If you build the features after filtering, the usual scan comes from the
remaining trials only. If you want it to describe the whole person, pass the unfiltered trials
as `scope_df`.

---

## 4. "Starting strategy" comes in two flavours

The concept is one thing: take the collapsed sequence of screen locations, drop the question,
keep the first four, repeats included. Four visits are enough for a full circuit of the four
answer positions if the person makes one, but a position can come up twice.

What varies is whether short scans get repaired. If someone's opening pass only reached two
positions, **prefix completion** fills the rest in from the most common way that prefix gets
completed by everyone else.

| Variant | Used by |
|---|---|
| **with** completion | the paper's descriptive prevalence figures |
| **without** completion | the per-trial model features |

The two differ by about 2 percentage points and flip which strategy is "dominant" for about
1.1% of participants. So when you read a prevalence number, know which one produced it.

The completion map is learned **once over the whole dataset**, so repairing a short scan does
not depend on which group the person happens to be in. One map per dataset, never pooled
across datasets — pooling L1 with KnowQA would make Study 1's numbers depend on Study 2 data.

**"Dominant" means most common, not consistent.** The test is that a person's single most
frequent opening scan covers at least half their trials. Hunters use between 6 and 28
distinct opening sequences each, so someone at exactly 50% still produced a dozen others.

Everything lives in `features/strategies.py`: `build_starting_strategies` for the per-trial
value, `dominant_strategy_by_participant` for the modal pick, `has_dominant_strategy` for the
threshold, `build_prefix_completion_map` and `add_completed_strategy_column` for the repair.
The plotting code only plots.

---

## 5. KnowQA's trial id is a string, and it has no paragraph screen

For L1, `TRIAL_INDEX` is an integer counter. For KnowQA it is a composite string like
`b2l01t005` — batch, list, trial — because one person sits for several sessions, so a plain
counter no longer identifies a trial. `glossary.md` has the full reasoning.

Most of the pipeline does not care about the type. Where it has to — joining a fixation report
to a word table — the ids are read as text and `fixations.match_key_types` then gives them the
word table's types: an integer `TRIAL_INDEX` for L1, text for KnowQA. A value that cannot be
converted stops the run; nothing is dropped to make the join work.

**KnowQA has no paragraph data at all.** Only the answer screen was exported. Paragraph
features are built by `features/paragraph/spans.py`, which KnowQA simply does not run;
`has_paragraph` is `False` on its dataset record. If you ask the KnowQA pipeline for paragraph
features it refuses and says why.

Related: anything reading a feature table pins `participant_id` to text, because KnowQA's ids
are all digits and would otherwise be read as integers, breaking every join.

---

## 6. Never name a folder after a standard-library module

`src/statistics/` shadowed Python's own `statistics` module. The symptom was 21 unrelated
modules failing to import because seaborn's `from statistics import NormalDist` found ours
instead.

The statistics helpers are now in `src/lib/stats/`, and the import path carries only the repo
root — everything is reached as `src.…`. **Putting `src/` back on the path re-arms this**, whether through
`.env`, a notebook cell, a `conftest.py`, or a `sys.path.insert`. The failure surfaces inside
a third-party library, nowhere near the cause.

Every directory and module name under `src/` has been checked against the standard library
and against every installed package. There are no other collisions. Worth re-running that
check whenever a new top-level folder appears.

---

## 7. A Windows console cannot print half of what this project prints

Windows consoles default to cp1252. The project prints `✓`, `…`, `≤`, `≥`, `→`, `★`, `β`, `±`
and more — 23 lines across 12 modules. A full rebuild once ran to completion, wrote every
output file, and then died on its final `print("✓ Done.")` with a `UnicodeEncodeError`.
Nothing was lost; nothing said so either.

`src/__init__.py` sets stdout and stderr to UTF-8 with `errors="replace"`. That touches the
console only — pandas writes files with its own encoding and is unaffected.

**Do not delete that block.** It looks like clutter and it is the only thing between a reader
on Windows and a crash on their first run. Stripping the characters instead would be a data
change: `≤ 4` is a category label that reaches saved tables and figure legends, so renaming
it would quietly invalidate comparisons against anything saved earlier.

---

## 8. The vendored EyeBench code is meant to be swapped out whole

`src/vendor/eyebench/utils - paragraph feature extraction.py` came from the lab's
EyeBench/OneStop project and is kept exactly as received. Two consequences:

- Its filename has spaces and a dash, so it cannot be imported by name. It is loaded by path,
  after its `configs/` folder is registered under the name it expects.
- It carries **one** local edit: an f-string reflowed onto a single line, because multi-line
  f-string expressions need Python 3.12 and this project runs 3.11. Drop in a fresh upstream
  copy without re-applying that and it will not parse.

Do not patch it incrementally — the whole point is that a newer copy can replace it.

---

## 9. Writing figures can also write into the paper, and that switch is off

Everything under `reports/` is written by one function, `lib/plotting/output.py::save_output`.
Given `to_paper=True` it also mirrors into the Overleaf repo, laid out identically:

```
reports/<analysis>/{figures,tables}/...
papers/correctness_prediction/reports/<analysis>/{figures,tables}/...
```

Same path, different root — so "which local file is this?" is answered by swapping the prefix.

**The mirror is currently off.** `PAPER_MIRROR_ENABLED` is `False`, `to_paper` defaults to
`False`, and asking for `to_paper=True` while the flag is off **raises** rather than quietly
doing nothing — a caller that thinks it published to the paper and didn't is the failure that
guards against. Turning it back on is one constant.

Nothing in this repo ever moves or deletes anything under `papers/`. That repo is Diana's and
Overleaf syncs it.

---

## 10. A figure cannot be saved without its numbers

`save_output` requires a `tables=` argument. A figure that genuinely has no numbers behind it
— an illustration, a scanpath example — passes `tables={}`, which you can grep for. "This has
no numbers" is a stated choice, never an accident.

Outputs live at `reports/<analysis>/figures/` and `reports/<analysis>/tables/`, so a figure
with no `tables/` sibling is visible in the same folder rather than requiring you to compare
two parallel trees.

This exists because results used to survive only inside PNG files. Nine of fifteen topics had
no numbers saved anywhere, and a sync failure left 329 image files at zero bytes with nothing
to regenerate them from. If you ever need something from that old tree, it is in git history
rather than on disk — and anything you recover from it predates the current data, so it tells
you what a number used to be, never what it is.
