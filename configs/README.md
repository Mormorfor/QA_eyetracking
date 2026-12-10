# `configs/` — inputs you edit, not outputs the code produced

Hand-maintained configuration. **Nothing here is a result.** If a file in this folder changed,
it is because someone decided something — not because an analysis ran.

| | |
|---|---|
| `configs/` *(here)* | **data you edit.** JSON and similar. Read by the code, not written by the paper's code |
| `src/config/` | **Python that holds the project's vocabulary** — column names, dataset locations, output roots |
| `reports/` | **everything the code produced.** Regenerable by re-running an analysis |

> ⚠️ `configs/` and `src/config/` are one letter apart. They are different things and neither
> is importable as the other — but do not create `src/configs/`: the vendored EyeBench loader
> registers that exact name in `sys.modules` (`src/vendor/eyebench/paragraph_trial_features.py`,
> `_alias_config_package`), so a real package there would collide with it.

---

## `feature_sets/`

One JSON per named set of model features: `{"identifier": ..., "columns": [...]}`.

**These six are the paper's model comparison** — one row each in the comparison figure:

| file | features | what it is |
|---|---|---|
| `extended_selection.json` | 14 | the flagship: `select_1_plus_last_confirm`, plus whether the correct answer sat at the top (`at_top__correct`) and its length next to the other answers: its word count minus the mean of the four (`n_words_rel__correct`). Both describe the screen, not the gaze (`features/layout.py`) |
| `select_1_plus_last_confirm.json` | 12 | attention + last fixation |
| `last_confirm_compact.json` | 2 | last fixation only |
| `select_1.json` | 10 | the hand-picked attention set |
| `correct_mean_wrong_RT.json` | 2 | reading-time baseline |
| `total_answering_RT.json` | 1 | single-RT baseline. Note the **identifier inside says `total_answering_RT_normalized`** — the identifier is authoritative, not the filename |

They are **hand-specified**, not the output of a search. `select_1` is the same ten columns as
`SELECT_1_COLS` in `src/modeling/feature_sets.py`; the JSON exists so code can load a set by
name. `modeling/feature_sets.py::load_feature_sets` reads them all.
`analyses/correctness_prediction/comparison.py` scores them side by side
(`python scripts/run_analysis.py --name correctness_prediction`); its `PAPER_MODELS` names
these six, so a set saved here later does not join the paper's comparison by itself. All 41 column
names across the six files (17 different columns) exist in `features/model_ready.csv`.
`analyses/correctness_prediction/overview.ipynb` compares every file here.

### `feature_sets/answer_hidden/`

The same models with nothing that says which answer is correct, for
`analyses/correctness_prediction/answer_hidden/`. Their columns are in
`features/answer_hidden.csv` (`features/answer_hidden.py`), not in `model_ready.csv`. Each
file is a set under one of three namings of the answers: by screen position (`_position`),
against the chosen answer (`_selected`), or as the largest, average and smallest value over the
four (`_spread`).

| file | what it is |
|---|---|
| `select_1_*.json`, `select_1_plus_last_confirm_*.json`, `extended_selection_*.json` | the paper's three models, each feature replaced by its version under that naming |
| `deliberation_*.json` | the answer-hidden set taken forward: back-and-forth, visits and time (`deliberation.py::CHOSEN_GROUPS`) |

`load_feature_sets` reads only the top folder, so these never join the paper's comparison.
`answer_hidden/table.py` reads them and says how each paper column becomes its versions.

`src/explorations/feature_search/column_options.py` can also *write* here: it produces
machine-searched sets (`pruned`, `aic`, …) for the parked feature-search work. Those are
exploration output and do not belong in the paper's comparison.

> **One thing to know before regenerating the comparison figure.**
> `collect_and_plot_correctness_runs` does not take a list of runs — it **scans a directory**
> and plots whatever it finds. So a machine-searched set saved into the same results folder
> would join the figure silently. Check what is there before producing the final version.
