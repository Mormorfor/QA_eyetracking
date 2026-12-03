# QA\_eyetracking\_workspace

Research code for two eye-tracking studies on multiple-choice reading comprehension,
being prepared for publication and for public release alongside the paper.

**Where it stands (Nov 2026):** the project set out to predict whether a participant will
select the *correct* answer from their eye movements over the answer options, and to read the
model's probability as their confidence. Study 2 did not support that reading: the model reads
the choice being made rather than knowledge. The project is now exploring the answer screen as a
value-based decision (gaze cascade, gaze-weighted diffusion models). See
`docs/research-context.md`.

The paper is Diana's to write. Claude's job is the code.
**The live paper outline is the latest draft in
`papers/correctness_prediction/Nature Comunications/`.** Older drafts in that folder and in
its parent (`abstract.tex`, `paper.tex`) are retired ACM-era material. The draft's framing
predates Study 2's results and is expected to change.

***

## This is scientific code, not production code

**Scientific standards take priority over production-engineering standards.** Clarity,
traceability, and fidelity to the data and the methodology matter more than robustness,
convenience, or graceful failure.

**The code is allowed to fail loudly** when assumptions are violated or unexpected cases
occur. It is **not** acceptable for it to silently alter the analysis in order to keep
running.

A crash with a useful explanation is a good outcome. A run that completes while quietly
producing scientifically different results is not. The concrete rules that follow from this
are in `docs/conventions.md` under **Scientific integrity of the code** — read them before
writing or changing any analysis code.

***

## Hard rules

1. **No git operations.** No commits, no branches, no staging. Describe changes; Diana commits.
2. **No direct edits under** **`papers/`.** It is an Overleaf-synced repo with its own `.git`.
   The automatic figure mirroring done by `lib/plotting/output.py::save_output(to_paper=True)`
   is an established mechanism and stays. It is currently **switched off**
   (`PAPER_MIRROR_ENABLED = False`) -- see `pitfalls.md` section 9.
3. **Never hand-edit data files** in `data/` or `data_raw/`. Writing outputs through code
   we've agreed on is fine; opening a CSV and changing values is not.
4. **Discuss before moving any data file.** Moving them is allowed; doing it without
   agreeing the how and why first is not.

## Environment

* Conda env `QA_eyetracking_env`, **Python 3.11**
  (`C:/Users/deeth/miniconda3/envs/QA_eyetracking_env`)

* **Run from the repo root.** All paths resolve through `PROJECT_ROOT` in
  `src/config/datasets.py`.
  Any `"../reports/..."` path literals that survive predate this convention (T5.3 in
  `docs/todo-low-priority.md`).

## Read these

@docs/conventions.md
@docs/pitfalls.md

`conventions.md` is how Diana wants Claude to work. `pitfalls.md` is what will bite you in
this specific codebase. Both are loaded with this file.

## All the documentation

**In `docs/`** — `docs/README.md` is its index:

| File | Contents |
| --- | --- |
| `docs/conventions.md` | how Diana wants Claude to work. Loaded above |
| `docs/pitfalls.md` | what will bite you in this codebase. Loaded above |
| `docs/README.md` | index of `docs/`, and what changed when it was restructured on 18 Nov 2026 |
| `docs/research-context.md` | the science: both studies, what Study 2 showed, and the directions now being explored. Rewritten 18 Nov 2026, **not yet reviewed by Diana** |
| `docs/findings.md` | ⚠️ **UNVERIFIED** — the results, their latest numbers and where they are saved. **Not checked by Diana; do not quote from it.** Its change log is where every change that moves a result is recorded |
| `docs/glossary.md` | columns, grains, areas, metrics, contrasts, CV regimes, and (§14) the decision-making terms |
| `docs/data-pipeline.md` | four datasets, four stages, build order |
| `docs/code-walkthrough.md` | a guided route through `src/` |
| `docs/todo-low-priority.md` | items left open from the cleanup, one line each. Low priority: a new main todo is to come |
| `docs/archive/` | not maintained: the restructure record, the old todo lists, the decision notes, and the old versions of rewritten docs. **T-numbers** in code comments (T3.21, T5.5 …) refer to `docs/archive/restructure/todo.md` |

**Next to the code:**

| Where | What |
| --- | --- |
| `src/analyses/<analysis>/overview.ipynb` | a walkthrough of each analysis; all eight analysis folders have one |
| `src/explorations/<folder>/__init__.py` | what each exploration is and what state it is in. Most also have an `overview.ipynb` |
| `configs/README.md` | the feature-set files behind the paper's models: hand-written inputs, not results |
| `notebooks/experiment/README.md`, `notebooks/presentations/README.md` | what those notebooks are |
| `src/vendor/cv_folds/README.md`, `src/vendor/julia_integration/README.md` | the vendored code |

## Layout

The layout below is settled. How and why it got this shape: the restructure, finished
2026-10-07, recorded in `docs/archive/restructure/restructure-map.md`. There is no root
`README.md` yet (T5.5 in `docs/todo-low-priority.md`).

```
src/
  config/       vocabulary and locations — column names, the dataset registry, output roots
  lib/          generic: stats, plotting, the single save path. Imports nothing above itself
  ingest/       raw vendor reports -> tidy interest-area tables
  features/     interest-area tables -> trial-level features
  modeling/     cross-validation, metrics, model wrappers, coefficient inference
  analyses/     paper code. One folder per question: compute · stats · plots
  explorations/ kept and organised, explicitly NOT backing the paper
  experiment/   how the Study 2 materials and design were generated
  vendor/       third-party code, kept as received — replace wholesale, do not patch
scripts/        build_dataset.py · build_pilot.py · run_analysis.py · make_paper_figures.py
notebooks/      experiment/ · presentations/ (each has a README)
configs/        feature_sets/ — the hand-written feature lists behind the paper's models
data_raw/       raw data: eye-tracker reports (OneStop's are links to data held outside the
                repo) and the Prolific guesses (guess.tsv)
data/           datasets/{l1_onestop,knowqa,pilots/*}/{interim,features}/ · cv_folds/ · stimuli/
reports/        <analysis>/{figures,tables}/ — mirrors analyses/; explorations/ · _cache/
docs/           the documentation; docs/README.md indexes it
papers/         Overleaf-synced; read-only from here
archive/        superseded work, kept deliberately
```

**Two rules the layout exists to enforce:**

1. **Imports only point downwards** — `lib` → `config` → `ingest` → `features` → `modeling` →
   `analyses`. Nothing imports `analyses`, and `lib` imports nothing from the project.

   **Five standing exceptions, all deliberate and all load-bearing:**

   - **`ingest/` may import `features/`.** This is not drift — it is how the pipeline is built.
     `ingest/build.py` is the composition root and `ingest/registry.py` is the recipe, and
     between them they have to name the row-level builders beside them *and* the group features
     from `features/`. Moving the registry into `features/` would invert the import rather than
     remove it (`registry.py`'s docstring makes the same argument). **The narrower rule is the
     one that actually holds, and it is the one to check:** only the three *orchestration*
     modules reach down — `build.py`, `registry.py`, `knowqa.py` — while the five primitives
     (`readers`, `geometry`, `clicks`, `base_features`, `__init__`) do not, and **no `features/`
     module imports `ingest/` at all.** Verified 2026-10-13.
   - **`explorations/` imports `analyses/correctness_prediction/run.py`** — one parked module
     (`feature_search/column_options.py`) wants its *run* half and gets the *plot* half with it. Noted where it lives; the fix is to
     split run from plot, which is a signature change on the paper's main run path and so was
     flagged rather than done.
   - **`explorations/answer_hidden/` imports `analyses/correctness_prediction/`** — the model
     comparison, the Study 2 helpers (loading, prediction, the discrimination test against
     the confidence rating) and the paper's figure functions.
     It scores the paper's models with
     the correct answer hidden from them, so it must score them exactly as the paper does; a
     copy could drift. Agreed with Diana 2026-11-06. The paper's plot functions are called
     with `save=False` and the figures saved under `explorations/answer_hidden`, so nothing
     lands in the paper's report folders.
   - **`explorations/guessability/no_knowledge.py` imports
     `analyses/correctness_prediction/knowledge_regimes/descriptives.py`** — the Study 2
     loading, the L1 model fit and its predictions, the metrics and the figure functions. It
     scores that model on the no-knowledge trials without the most guessable questions, so the
     model and predictions must be the Study 2 analysis's own; a copy could drift. Agreed with
     Diana 2026-11-16. Same arrangement as `answer_hidden`: the figure functions are called with
     `save=False` and the figures saved under `explorations/guessability`.
   - **`explorations/layout_features/` imports `analyses/correctness_prediction/`** — the model
     comparison (through `answer_hidden`) and the Study 2 helpers (loading, fitting the L1 model,
     its predictions). It adds answer position and length to the paper's models, so they must be
     scored exactly as the paper scores its own. Agreed with Diana 2026-12-02. It calls none of
     the paper's figure functions; its figures are its own, saved under
     `explorations/layout_features`.
2. **`analyses/` is paper code, `explorations/` is not**, and the path says which.

**Entry points.** `python scripts/run_analysis.py --list` says what can be run without Jupyter.
Everything under `reports/` is written by one function, `lib/plotting/output.py::save_output`,
whose `tables=` argument is required — a figure cannot be saved without its numbers.
