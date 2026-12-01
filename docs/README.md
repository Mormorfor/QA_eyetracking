# Docs

What each file is for, and how far to trust it. Start with `research-context.md`.

| File | What it is | Status |
|---|---|---|
| `research-context.md` | the science: both studies, what Study 2 showed, the directions now being explored | rewritten 18 Nov 2026, **not reviewed** |
| `findings.md` | the results, their latest numbers and where they come from; change log at the end | rewritten 18 Nov 2026, **not verified by Diana** |
| `glossary.md` | what the project's words, columns and terms mean | §12 note and new §14 added 18 Nov 2026, **not reviewed** |
| `todo-low-priority.md` | items left open from the cleanup, one line each | new 18 Nov 2026. A new main todo will come first |
| `conventions.md` | how Diana wants Claude to work | pointers updated 18 Nov 2026; no rule changed |
| `pitfalls.md` | what will bite you in this codebase | unchanged |
| `data-pipeline.md` | the four datasets and how they are built | unchanged |
| `code-walkthrough.md` | a guided route through `src/` | unchanged |
| `archive/` | the restructure record, the old todo lists, the decision notes, old versions of the rewritten files | not maintained; see `archive/README.md` |

**T-numbers** (T3.21, T5.5 …) in code comments and older docs refer to items in
`archive/restructure/todo.md`.

---

## What changed on 18 Nov 2026

Done by Claude at Diana's request; every rewritten file still needs her review.

- **Archived** into `archive/restructure/`: `restructure-map.md`, `done_before_restructure.md`,
  `todo_after_restructure.md`, `todo.md`, `todo-quick.md`, and `decisions/` (six notes).
  Moved unchanged by `archive/move-old-docs.ps1`.
- **Rewritten**, with the old version kept in `archive/superseded-2026-11/`: `findings.md`
  (old one kept as `findings-ledger.md`) and `research-context.md`.
- **New:** this file, `todo-low-priority.md`, `archive/README.md`.
- **Edited in place:** `CLAUDE.md` (project summary; the full list of documentation, in and
  outside `docs/`; the layout tree; where `PROJECT_ROOT` lives; one stale section number), `conventions.md` (pointers to moved files, one stale section number, a missing
  `docs/status.md` replaced by `archive/README.md`), `glossary.md` (§12 note, both FN/FP ratios,
  new §14).
- **Unchanged:** `pitfalls.md`, `data-pipeline.md`, `code-walkthrough.md`.
