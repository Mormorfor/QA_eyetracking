# aDDM pretend reader: issues and possible improvements

- [ ] **Add floor/ceiling benchmarks** — Make goodness-of-fit scores more interpretable, beyond relative AIC comparisons.
- [ ] **Cross-validate!** — Evaluate on held-out human trials or participants, not just fresh simulation seeds.
- [ ] **Avoid choice leakage** — Don't assign the highest value to the answer the participant actually chose; find a way to estimate values independently of their decision. Where the values are ranked (Study 1, partial knowledge), the current model chooses what the person chose on 94–96% of trials, and the fitted r₂ (0.02–0.13) leaves the other three answers nearly worthless, so the which-answer plot matches by construction.
- [ ] **Reevaluate model comparisons** — Check whether the better models genuinely explain behaviour or simply benefit from being given the participant's choice. Across all variants, how far the simulated letter shares are off follows how often the model copies the choice (correlation −0.99 over 84 fits); the variants that fit r₂–r₄ copy it most (`spacing` 99%, `main` with 4-3-2-1 values 78%).
- [ ] **Separate different measures of fit** — Evaluate choice prediction, reaction times and gaze behaviour independently, rather than relying only on a combined score.
- [ ] **Include gaze in model comparison** — Currently AIC evaluates only choice and reaction time, even when gaze is part of the fitting objective.
- [ ] **Add quantitative goodness-of-fit measures** — Rather than relying solely on visual inspection, measure how well the model reproduces key behavioral distributions.
- [ ] **Investigate parameter identifiability** — Especially r₂–r₄: are these parameters meaningfully estimated, or can very different values produce almost identical predictions?
- [ ] **Investigate known systematic misfits** — The model produces excessively long reaction-time tails and too many looks per trial. Why?
- [ ] **Check stability of fitting** — Repeat optimization with different initial values and random seeds; increase simulation counts if estimates remain noisy.
- [ ] **Reconsider pooled vs. individual fits** — Check whether the evaluation and complexity penalties allow fair comparisons, and whether pooling hides meaningful individual differences.
- [ ] **Revisit the AIC comparison** — Check whether AIC is appropriate for the simulation-based likelihood and whether observed differences are larger than simulation noise.
- [ ] **Score each trial against its own simulations** — The score compares each real trial with the group's simulated trials pooled together, so a model that ignored each trial's own values, question ease and word counts but matched the overall distribution would score just as well. Per-trial values are the end goal, so this matters most.
- [ ] **Per-person estimates stuck at the starting grid** — About 1 person in 20, for each parameter, ends exactly at a starting point of the coarse grid. Their speed and noise are not real estimates; check before showing per-person spreads.
- [ ] **Values slide does not match the fit** — The deck draws the other answers as 3, 2, 1, but the fitted values are about 4 against 0.1–0.5, with the other three nearly equal.
