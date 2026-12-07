# Conventions — how to work in this project

Diana's standing preferences. Project-independent and durable: this file is where a new
preference goes, so `CLAUDE.md` doesn't have to change.

**Add to this file freely.** It is meant to grow.

---

## Scientific integrity of the code

**These are the most important rules in this file.** They follow from the framing in
`CLAUDE.md`: this is scientific code, so clarity, traceability and fidelity to the data
outrank robustness and convenience, and failing loudly is preferable to quietly altering the
analysis.

### Never silently discard data

Do not filter out observations, rows, trials, subjects, values, or files merely because they
are inconvenient, malformed, unexpected, or cause downstream errors. **Any exclusion must be
scientifically motivated, explicit in the code, and visible to the user.** If something is
preventing the code from working at all, it needs to be thoroughly discussed — not routed
around.

### Never silently replace problematic values

Do not automatically replace `NaN`, `Inf`, missing values, failed calculations, empty groups,
or invalid inputs with `0`, means, defaults, clipped values, or other substitutes unless that
behaviour is explicitly part of the analytical specification. **Every such case needs to be
examined and decided on by Diana.**

### Do not change the estimand to avoid edge cases

If a metric cannot be computed under its stated definition for some observations, **preserve
that fact.** Do not subtly redefine the metric, the denominator, the population, the
aggregation, or the inclusion criterion simply to obtain a numerical result.

### Prefer errors and warnings over hidden corrections

If an assumption is violated, raise an informative error or produce a clearly visible warning.
**A crash with a useful explanation is preferable to code that completes successfully while
producing scientifically different results.**

### Make assumptions explicit

Important assumptions about data structure, valid ranges, missingness, exclusions, grouping,
denominators, units, and statistical definitions should appear directly in the code or the
documentation, rather than being inferred implicitly.

### Do not introduce defensive behaviour without justification

Production-style safeguards — automatic fallback values, exception swallowing, permissive
parsing, clipping, coercion, skipping failed cases — **may be scientifically harmful.**
Introduce them only when their intended scientific meaning is clear.

> **How this sits with "don't dummy-proof" below:** they are the same principle, not opposites.
> Skip the validation that only guards against a caller mistake — wrong type, missing file,
> bad argument — because that failure is loud and immediate anyway. Write the check whenever
> the alternative is a *plausible-looking wrong number*. Defensive code that keeps a run alive
> is the thing to avoid; a check that stops a run and says why is the thing to add.

Bringing the codebase in line with these principles was a large part of the restructure,
finished 2026-10-07. The fixes are T3 in `docs/archive/restructure/todo.md`.

### Try things out on validation data, never on test data

When we try something out (a new feature, a model variation, a different setting, a new
exclusion), score it on validation data only. For the stored folds that is the `val` half:
`eval_split="val"` in `modeling/crossval.py`, `test_split="val"` in `modeling/folds.py`.
**Test scores are looked at only when Diana asks for them, in so many words, for that
particular thing.**

Why: nothing here is tuned by a search, but every choice made after seeing a score is fitted
a little to the data behind that score. Choices made on test scores make the test score better
than it would be on new data, and nothing in the number shows it.

- Run, print and save validation scores only. Do not also run the test half "to have it", and
  do not show test numbers beside validation numbers.
- If an analysis has no validation data (it scores every held-out trial, or it scores a model
  on Study 2), say so before running it and ask what to score it on. Do not run it on the test
  data to see.
- If it is unclear which data counts as test in an analysis, ask.

### Register of accepted deviations

Deviations from the rules above that have been **examined, decided on, and kept**. The point
of the register is that they stay decisions rather than becoming discoveries: anything here
was argued for, is visible in the code, and can be revisited on the stated trigger. Nothing
gets added without Diana's ruling.

> **1. The model imputes missing pupil and first-fixation-duration features with `0`.**
> Decided 2026-09-05 (**T3.14** in `docs/archive/restructure/todo.md`), implemented 2026-09-23.
>
> *The deviation:* this is "never silently replace a problematic value". A z-scored pupil of
> `0` asserts *this area had exactly this trial's mean dilation*, and a first-fixation
> duration of `0` asserts a fixation of length zero. Neither is a measurement; both are
> assumptions about areas the participant never looked at. Since real durations sit far above
> 0, a filled duration on one answer also acts as a "never looked at" flag, that is, as skip
> rate (`pitfalls.md` §2).
>
> *The fill is deliberately blanket.* **Every** NaN in the feature matrix becomes `0`, not
> only those two families — Diana, 2026-09-23, amending T3.14's original point 2. One rule
> over the whole matrix is the simplest thing to state in Methods and to reason about, and it
> is the method this project has always used. **Simplicity of the data prep is the reason;
> it is a choice, not an oversight.**
>
> *Why it is acceptable:* the operative word in the rule is **silently**. The fill is
> counted (`imputed_cell_counts`, `imputed_counts_`) and kept identifiable after the fact
> (`imputed_mask_`), so a genuine `0` can always be told from a filled one. `pupil_size` and
> `first_fixation_duration` are named in `EXCLUDE_CONVENTION_MARKERS` not to gate the fill but
> to separate the missingness we can *explain* — an area nobody fixated, or a trial with too
> few pupil readings for an SD — from any we cannot;
> a NaN outside them still gets `0`, but **warns** on the way so an upstream problem is not
> absorbed invisibly. An imputation that is written down and counted is a stated modelling
> choice; the same one unrecorded is the violation.
>
> *Scale, for Methods:* on L1, 253 cells = 0.130% of the headline feature matrix, all in
> `mean_max_fix_pupil_size_z__correct`.
>
> *Revisit when:* a question-area feature enters the model (that area is unfixated on ~30% of
> trials, so the fill would become a result about itself), or a reviewer challenges it — the
> duration case is the weak one, since a zero-length fixation does not exist. Fallback options
> are tabulated in T3.14 of `docs/archive/restructure/todo.md`.

---

## Code style

### Don't dummy-proof

This code has one user and one machine. It does **not** need defensive input validation,
type-checking of arguments, guards against wrong file formats, or "helpful" error handling
for situations that won't arise. Assume the caller passed the right thing.

Write the assertion **only** where a silent wrong answer is the alternative — a join whose
coverage must be total, a frame whose grain must be trial-level. Those are worth catching
because the failure mode is a plausible-looking number, not a crash. Everything else should
just crash, loudly, close to the mistake.

```python
# Not wanted
def load(path):
    if not isinstance(path, (str, Path)):
        raise TypeError(f"path must be str or Path, got {type(path)}")
    if not os.path.exists(path):
        raise FileNotFoundError(f"No such file: {path}. Did you mean...")
    ...

# Wanted
def load(path):
    return pd.read_csv(path)

# Also wanted — the failure here would be silent and wrong
merged = left.merge(right, on=KEY, how="inner")
assert len(merged) == len(left), f"join dropped {len(left) - len(merged)} rows"
```

### Don't add abstraction that wasn't asked for

No wrapper classes, no config systems, no plugin registries, no "for future extensibility".
If something is used once, write it once. The existing `FUNCTION_REGISTRY` in
`data_csv_generation.py` is enough machinery for this project.

### Prefer editing over rewriting

Change the lines that need changing. Do not reformat surrounding code, rename things in
passing, or restructure a function while fixing a bug in it — it makes the diff unreviewable
and hides the actual change.

### Comments explain *why*

The existing codebase is unusually well commented and the comments are genuinely
load-bearing — `constants.py` and `data_paths.py` explain the reasoning behind schema
decisions, and `know_qa_dataprep.py` documents why it diverges from the L1 path. Match that
standard. Don't add comments that restate the code.

---

## How to write: plain, short, no jargon

This applies to everything Claude writes: code comments, docstrings, notebook text, the docs,
and replies in chat. In Diana's words: "I want clear, simple language explanations for what
the function / document does and why. I want minimal jargon, it should be very clear but also
not too long."

- **Plain words, short sentences.** Say what the thing does and why. Someone new to the
  project should follow it on the first read.
- **As little jargon as possible.** Use a technical term only when there is no plain one, and
  say what it means the first time. Naming a column or an argument is fine, but say what it
  holds and what kind of thing it is: a DataFrame, a list of column names, a yes/no flag.
- **No figures of speech or stock phrases.** Say the thing directly. Never write "where it
  bites", "load-bearing", "wearing a hat", "in disguise", or anything like them.
- **No history**, except in the history documents (the change log in `docs/findings.md`, the
  todo files, `docs/archive/`). No todo numbers (T3.14), no dates, no "used to be" or "was
  changed to", no "decided on", no references to decision notes. Describe what is true now.
- **Short.** Say each thing once. Leave out what the reader does not need.

---

## Working with Diana

### She writes the paper; Claude does the code

Anything under `papers/` is hers. Claude can read it to know what the code must support, and
never writes there.

### Ask rather than invent

When intent is unclear — what a name should be, whether an analysis is still wanted, which
of two definitions is canonical — ask. Do not pick a plausible answer and proceed as though
it were established. Guesses that look like facts are worse than an open question.

### Don't log speculative improvements

The todo list is work that is going to happen, not a catalogue of everything that could be
done. If you notice an optional improvement — a feature that might carry more signal, a
refactor that isn't needed, an analysis worth trying — **say it in conversation and let Diana
decide**. Only write it into the todo if she says yes.

An unfiltered todo list is worse than a short one: it buries the items that matter and makes
the whole file feel optional.

### Say when something is unverified

Distinguish "I ran this and it does X" from "I read the code and believe it does X". The
second is a hypothesis. Mark it as one: ✅ for run and confirmed, ⚠️ for read from the code only.

### Propose before multi-file changes

Tool-level permission prompts cover whether a single edit happens; they don't cover whether
a ten-file refactor was the right shape. For anything spanning several files, or anything
that changes a number that appears in the paper, show the plan first.

### Correctness beats number stability — but log what moves

At this stage Diana would rather the numbers be right than unchanged. Don't hesitate to make
a correctness fix, rerun the analysis, and regenerate figures because a published value would
shift. Preserving a number for its own sake is not a goal.

What *is* required is a record. For every change that alters results, note it in the change
log at the end of `docs/findings.md`: what changed, old → new, why, and — most importantly —
**whether a conclusion changed or only a value**. A conclusion change is not a problem, but it
must be understood at the time rather than rediscovered months later when the paper is being
defended.

---

## Saving figures and numbers — one path, and the numbers are not optional

Established 2026-09-20 (T1.3 in `docs/archive/restructure/todo.md`). **Everything written under `reports/` goes through
`lib/plotting/output.py::save_output`, and nothing else writes there.** A new plotting function
that calls `fig.savefig` directly is a bug, not a shortcut.

```python
save_output(
    fig,
    analysis="correctness_by_length",   # validated against plot_output.ANALYSES
    plot="correctness_by_seq_len_threshold",
    tables={"summary": summary_df, "fisher": test_res},
    save=save, to_paper=None,
    group=h_or_g, threshold=4,             # facets -> the filename tags
)
```

Four rules follow, and the first is the one that matters:

1. **`tables=` is required.** A figure whose numbers are not saved is the failure mode that
   made `docs/findings.md` necessary. A figure that genuinely has no numbers behind it — an
   illustration, a scanpath example — passes `tables={}`, which is greppable: "this has no
   numbers" is a stated choice, never an omission. Do not reach for `tables={}` to get past a
   call site where you have not worked out what the numbers are.
2. **Describe the plot; do not build a path.** `analysis` + `plot` + facets determine the
   directory and the filename. Hand-written paths are what produced four separator conventions
   and two spellings of `all_participants` in the old tree.
3. **`save` is a parameter, everywhere**, defaulting to whatever `set_output_defaults` says.
   Printing a summary is not saving it; `print_summaries` controls the console only.
4. **Adding an analysis means adding a key to `plot_output.ANALYSES`,** not inventing a folder
   at the call site. The registry is validated so a typo fails loudly instead of hiding a
   figure in a new top-level directory.
5. **Shortening a name means adding a row to `plot_output.ABBREVIATIONS`,** not passing a short
   string at the call site. Same reason as the registry: a concept shortened in two places gets
   two spellings, and the two sets of figures stop being comparable. The table is applied to
   every path component (facet values, plot names, table names, `subdir`), facet *keys* are
   deliberately left alone because they are what makes a name readable, and `manifest.json`
   keeps the full unabbreviated facets so the index stays queryable on real column names.

   This exists because the names had grown to within **one character** of Windows' 260-char path
   limit, which meant the repo only checked out from a root of ≤ 60 characters — a release
   blocker, since a public reader clones wherever they like. Now ≤ 101. Added 2026-09-27;
   the measurements and the alternatives considered are in
   `docs/archive/restructure/restructure-map.md` §9.

### A sweep writes one table, not one table per figure

Added 2026-09-27. A *sweep* is a runner that loops over a facet grid — `attention_allocation`
is three plot families over group × metric × selected × questions, 480 figures. Saving each
figure's numbers beside it produced **600 CSVs averaging 506 bytes**, each a 4×4 matrix. That
meets the letter of "persist the numbers" and misses the point: you cannot group, filter or
plot across 600 files without writing a globbing script first.

```python
with collect_tables("attention_allocation", plots=["area_bars"]):
    ...                      # the runner's existing loop, unchanged
# -> reports/attention_allocation/tables/area_bars__summary.csv, facets as columns
```

- **Figures are untouched** — still one file each. Only the tables pool.
- **The per-figure call still passes its real `tables=`.** Nothing declares itself numberless;
  only the destination changes, so rule 1 above is intact.
- **The pooled table keeps the full, unabbreviated facet values** (`area_dwell_proportion`, not
  `dwell_prop`), so it is queryable on the project's real column names.
- Calling a plot function *outside* a collector still writes its own table, which is right —
  a single figure asked for on its own should carry its numbers next to it.

This is what makes rebuilding the results ledger from saved CSVs realistic (old T4.0): a groupby over
one long table, rather than a glob over several hundred.

### Every model's outputs go in that model's folder

Added 2026-11-06 (Diana's ruling), when the mixed model joined the logistic regression. Anything
saved from a model's predictions goes under a folder named after the model, first thing below
`figures/` or `tables/`:

```
reports/correctness_prediction/figures/logreg/both/...        the logistic regression
reports/correctness_prediction/figures/glmm/both/...          the mixed model, fixed effects only
reports/correctness_prediction/figures/glmm_known/both/...    the mixed model, known intercepts
reports/error_analysis/figures/logreg/...
reports/correctness_prediction/knowledge_regimes/figures/glmm/...
```

- **The caller does not choose the folder; the predictions do.** Every model class has a
  `family`; whatever makes predictions writes it into its tables as `model_family`
  (cross-validation, the model comparison, `attach_predictions`, the error analysis), and the
  plot functions read it back through `modeling/provenance.py::model_folder`. A table with no
  `model_family` stops the save instead of being filed under a guess.
- **Two models never share a file**, even when given the same name, and the two scoring rules
  of the mixed model count as two models, since they give different predictions.
- **Figures of the data alone stay at the top** (accuracy, pace or confidence by regime). A
  figure that can show either (Study 2's sessions, profiles) goes in the model's folder only
  when predictions are in it.
- Old files saved before this rule sit at the old paths until removed; nothing moves them.

Overleaf mirroring is a single switch (`to_paper`, gated by `PAPER_MIRROR_ENABLED`) and is
currently **off** — see `pitfalls.md` §9.

---

## Release standards

The repo will be **public, alongside the paper**. That means:

- **It must run from scratch** on a clean machine, with instructions.
- It must **not** be defensively engineered — see above. Running from scratch and being
  idiot-proof are different goals; only the first one matters here.
- Entry points, build order, and the `L1` = native-speaker naming need documenting, because
  a reader will otherwise misread them.

## Keep, don't delete

Abandoned analyses stay in the repo as **future directions**, organized and labelled rather
than removed. `answer_loc/`, `clusters/`, the older `stats/mixed_*.py` strands and the
Julia/R model backends are all in this category. If something genuinely has to go, it goes to
`archive/` (or `docs/archive/` for documents) and gets a line in `docs/archive/README.md`
saying why.

---

## Notes to future Claude

- `docs/findings.md` lists the results, their latest numbers and where they are saved — **not
  verified by Diana**. Read it before recomputing anything. The older, fuller ledger, including
  numbers that exist only in notebook output or saved PNGs, is
  `docs/archive/superseded-2026-11/findings-ledger.md`.
- `docs/pitfalls.md` is the list of things that have actually gone wrong here. Read it before
  touching feature generation or statistics.
