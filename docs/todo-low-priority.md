# Low-priority todo

Open items left over from the 2026-09 → 2026-11 cleanup. **Low priority:** a new, larger todo
for the project's new direction will be written separately and comes first.

Each line keeps its old id; the detail behind it is in `archive/restructure/todo.md` (or
`todo_after_restructure.md` where noted). Statuses are as the old lists recorded them (last
updated 2026-11-05) and were **not re-checked against the code**. Items marked *check* may
already be done.

Written by Claude, 18 Nov 2026. Not reviewed by Diana.

## Release and running from scratch

- [ ] **T5.5** Write the root `README.md`: what the project is, how to run it, `L1` = native
      speakers, the build order. There is none (checked 18 Nov 2026).
- [ ] **T5.7** Instructions for placing your own OneStop download, and one clear error when it
      is missing. *Decided, not written.*
- [ ] **T5.6** Document and enforce the build order (paragraph features before the model
      table). *Check: `scripts/build_dataset.py` may already cover it.*
- [ ] **T5.9** Two EyeBench entry points write the same cache with different feature
      definitions, and the cache can't say which one made it.
- [ ] **T5.8** Keep both pilots runnable; decide whether anything still reads
      `paragraph_RT_run_based.csv`. (`all_participants_with_practice.csv` stays: decided.)
- [ ] **`pyproject.toml`**: deferred by your decision (2026-10-06). The repo runs through
      `PYTHONPATH` until then. *(todo_after_restructure §1)*
- [ ] **T5.3** Any `"../reports/..."` path literals that survive. *Check: `src/viz/`, where
      most of them were, no longer exists.*
- [ ] Code comments that cite moved docs (`docs/todo.md`, `docs/decisions/…`,
      `docs/restructure-map.md`) should point to `docs/archive/restructure/`. The command that
      finds them is in `archive/README.md`. *New, 18 Nov 2026.*

## Checks and possible bugs

- [x] **T3.19** Cross-check `last_answer_area_visited_lbl` against its two click-based
      siblings. Suspected bug; the column is not in the headline model. *Done 7 Dec 2026: it
      skipped fixations next to the words; now read from the fixation sequence. Change log at
      the end of `docs/findings.md`.*
- [ ] **T1.6** Two implementations of the opening-scan strategy. *Check: the restructure map
      (§6.2) records this as done 2026-09-20/25, but `todo.md` was never updated.*
- [ ] **T4.1** The text–answer analysis (`analyses/text_qa_relationship/`) can save its
      tables, but nothing runs it with saving on, so `reports/text_qa_relationship/` may be
      stale. *Check.*
- [ ] **T3.24** Declare each feature function's preconditions on the registry. *Check: the
      feature-grain proposal's `needs` field may cover it.*
- [ ] **T2.2, T2.6** Two parked explorations don't import: `answer_location`, and
      `text_answer_effects` (pymer4 renamed `Lmer` to `lmer`). Fix only if picked up again.

## Statistics

- [ ] **T3.22** Trials are nested in participants (ICC 0.041) and items (ICC 0.126), so
      count-based p-values are too small. Precision, not direction.
- [ ] **T3.23** *(yours)* Read up on clustered confidence intervals.

## Outputs and repo

- [ ] **T4.0 / T4.2** Rebuild the results ledger from the saved tables, and re-run the
      figures, as part of your manual check. The 18 Nov `findings.md` is a stopgap, not this.
- [ ] **T4.3** *(yours)* `reports/` is tracked in git; `.git` is about 1.6 GB, with a 63 MB
      pickle in its history. Matters only at release.
- [ ] **T4.4** Clutter: old JSONs, an orphan zip, 2.5 GB of superseded CSVs in `archive/`.

## Parked design questions

- [ ] Should `Screen` carry the two sequence properties (stage D §3.9)? Your ruling: decide
      when reading `features/sequences.py` and `features/paragraph/spans.py`.
      *(todo_after_restructure §2)*
- [ ] A participant-level table, one row per participant, for the dominant strategy and
      per-person results. Deferred until the three-grain feature split has
      settled. *(todo_after_restructure §2)*

## Noted, not work

- Three fallbacks if path length becomes a problem again (restructure map §9).
- The three-panel proportion figure names its panels `all_participants+hunters+gatherers`
  (all participants *is* hunters plus gatherers). A one-line rename if wanted.
- Upstream text defect behind T3.18, in the presentation software: 12 of 978 stimulus rows,
  so about 1.2% of Study 2 trials carry it.
- `presentation_prep.ipynb`, `collect_triples`: the comment says correct trials, the code takes
  incorrect ones. Read the filter if anything is ever lifted from it.

## Open questions carried over from the old docs

- Draft2 says 80% look last at the answer they choose; 68.6% of trials measured. Which?
- Is the correct-vs-distractor reading-time asymmetry going in the paper?
- Test the dominant-eye × opening-scan association, or leave it out?
- The longest back-and-forth runs (length 12) were answered correctly. Does that weaken
  "back-and-forth predicts error"?
- Zero-fixation trials (`strange_trials.csv`): keep them in the model table or not?

## Your own reminders

- [ ] Check final fixation on incoming feedback ratio. *(added 2026-09-16)*
