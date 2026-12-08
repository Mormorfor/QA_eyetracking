# Docs archive

**Not maintained.** Kept so nothing is lost. Nothing here describes the project as it is now;
for that, start at `docs/README.md`.

| Folder | What is in it | Why it is here |
|---|---|---|
| `restructure/` | `restructure-map.md` (the plan of record, agreed 2026-09-05, finished 2026-10-07), `done_before_restructure.md`, `todo_after_restructure.md`, `todo.md` (the cleanup's working list, T1–T6), `todo-quick.md` (its one-line index), `decisions/` (the stage C–F proposals, the feature-grain proposal, and the note agreeing the restructure) | The restructure is finished. What the todo lists left open is summarised in `docs/todo-low-priority.md` |
| `superseded-2026-11/` | `findings-ledger.md` (the old `findings.md`: provenance notes, numbers from before the September–October fixes, and the change log from 2026-09-06 to 2026-11-07), `research-context.md` (the 2026-11-05 version, framed around predicting correctness as a proxy for confidence; its §§1–4 reviewed by Diana) | Replaced on 18 Nov 2026 by shorter rewrites. Kept for detail and for side-by-side checking |
| `retired-2026-12/` | `code-walkthrough.md` (a guided route through `src/`) | No longer needed. Nothing replaces it |

`move-old-docs.ps1` is the script that moved the `restructure/` files here on 18 Nov 2026.

## Old paths still cited in the code

Some docstrings and comments in `src/` still point at the old locations, for example
`docs/decisions/2026-10-06-stage-d-proposal.md` from `config/screens.py`. To list them, from
the repo root:

```
git grep -nE "docs/(todo|decisions|restructure-map|done_before|todo_after|todo-quick)"
```

They are on `docs/todo-low-priority.md` to be updated.

## Register

Per `conventions.md` ("Keep, don't delete"), anything moved into an archive gets a line here
saying why.

| Date | What | Why |
|---|---|---|
| 2026-11-18 | the files in `restructure/` and `superseded-2026-11/` | the restructure is finished, and the project's direction changed after Study 2 |
| 2026-12-07 | `retired-2026-12/code-walkthrough.md` | no longer needed |
| 2026-12-08 | `archive/feature_sets/select_2.json`, `select_2_plus_last_confirm.json` (from `configs/feature_sets/`, at the repo root's `archive/`) | dropped from the model comparisons; `select_2` is `select_1` with `skip_rate__correct` swapped for `RT_normalized_contrast`, and the other adds the two last-look features. Moved back, they join every comparison that reads all of `configs/feature_sets/` |
| 2026-12-08 | `archive/explorations/layout_features/` (from `src/explorations/`, at the repo root's `archive/`) | what it found became the flagship model, `extended_selection`, which the paper's comparison scores. It no longer runs: its imports name `src.explorations.layout_features`, and its key is gone from `ANALYSES` in `lib/plotting/output.py` |
