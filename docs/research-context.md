# Research context

> **Rewritten by Claude on 18 Nov 2026, after the 11 Nov lab meeting. Not reviewed by Diana.**
> The previous version, written against draft2 and with its §§1–4 reviewed by Diana, is in
> `archive/superseded-2026-11/research-context.md`. Its study descriptions are still accurate
> and much more detailed than this file; its framing of the project is out of date.

---

## 1. Where the project stands

The project set out to predict, from eye movements over the answer options of a
multiple-choice question, whether the reader will choose the correct answer, and to read the
model's probability as their confidence, or as whether they know the answer.

- **Study 1 showed the prediction works:** balanced accuracy about 0.83 on readers and
  paragraphs the model has not seen.
- **Study 2 was built to test the knowledge reading, and did not support it.** With no
  knowledge, the model still tells lucky guesses from wrong guesses: it reads the choice being
  made, not what the reader knows. **We cannot conclude that the model captures knowledge.**
- **The project is now exploring the answer screen as a decision**, using research on
  value-based choice (the gaze cascade, gaze-weighted drift-diffusion models), and asking where
  knowledge enters that decision. §4 lists the directions; none is settled.

The numbers behind each point are in `findings.md`, which is also unverified.

---

## 2. The two studies

### Study 1 — OneStop

- **Data:** the L1 (native English) part of the OneStop eye-movement corpus. 360 participants,
  10 articles, 54 paragraphs, one multiple-choice question after each paragraph. 19,436 trials.
  `l1` in the code means *native speakers*, not *study 1*.
- **Screens:** question preview (half the participants only) → paragraph → question → question
  with four answers. The project analyses the last screen.
- **Groups:** **hunters** saw the question before the paragraph, **gatherers** after it. 180
  each; nobody is in both.
- **Answers:** each question has one correct answer and three distractors, written from the
  text: **A** correct (from the critical span), **B** a misreading of the critical span, **C**
  from the distractor span, **D** not in the text. In the code A is always the correct one;
  screen positions are randomised.
- **Responses:** a gamepad whose D-pad matches the answer layout: select, then confirm.
- **Model:** logistic regression, class-balanced, 12 features (10 attention features chosen by
  hand + 2 last-look features). Cross-validation crosses new participants with new paragraphs.

### Study 2 — KnowQA

- **Design:** OneStop's paragraphs and questions, with question preview replaced by three
  **knowledge regimes**, a third of each participant's trials each:
  - **no knowledge:** question and answers only, so a right answer is a guess;
  - **partial knowledge:** the paragraph first, as in Study 1;
  - **full knowledge:** the correct answer's content, reworded, before the answer screen.
- A 1–5 **confidence** rating after every trial.
- Every participant meets all three regimes; 54 counterbalanced lists (`src/experiment/`).
- **Status:** collection complete. 18 participants, each in three sessions (one per batch of
  texts): 2,610 trials, 145 per person.
  Participants have mixed language backgrounds, so the two studies are not matched on that.

---

## 3. What Study 2 showed

The turning point, in order. All of it is unverified.

1. The Study 1 model, applied unchanged, ranks the regimes as hoped: no knowledge lowest, full
   highest. But accuracy differs between the regimes just as much, so any model that predicts
   correctness would rank them the same way.
2. Under no knowledge, where nobody knew anything, it still separates lucky guesses from wrong
   guesses, as well as it separates right from wrong answers after reading the paragraph. It
   reads the choice.
3. The **gaze cascade** explains why: in the last second before the answer, gaze settles on
   the answer about to be chosen, whether it is right or wrong. The model's features pick that
   up.
4. With the answer key hidden from the model, little is left, and response time alone does
   about as well. The one exception: telling partial knowledge from none, where gaze beats
   time.
5. Guessers pick the top answer, where the reading of the answers starts. With any knowledge,
   that pull disappears.

**Still argued about in the lab (11 Nov):** whether the regime itself defines the knowledge
state, so that the model's errors on lucky guesses are just noise; and whether response time
is a knowledge signal in its own right rather than a rival to gaze.

---

## 4. Directions now being explored

Draft. These are the threads in play, not decisions; a new todo will set the order.

- **Answering as a value-based choice.** Treat the four answers as options, each with a value:
  how plausible it seems to the reader. Knowledge would show up as a higher value for the
  correct answer.
- **Gaze-weighted accumulator models.** Fit drift-diffusion models that use the eyes (aDDM,
  GLAM) to the answer screen, and see whether knowledge shows in their parameters. Started in
  `src/explorations/drift_diffusion/`: gaze signatures, EZ-diffusion, GLAM.
- **Estimating each answer's value from gaze, time and choice**, by inverting such a model, and
  checking whether the correct answer's value follows the knowledge regime.
- **A benchmark**, suggested at the lab meeting: the gaze logistic regression against
  choice-prediction models on the same split (logit, a DDM with response time, aDDM/GLAM).
  Ori Plonsky (Technion), who works on predicting choice, was suggested as someone to talk to.
- **Cleaning the no-knowledge regime** with per-item guessability: Prolific guessing data, and
  OneStop's no-passage condition. Started in `src/explorations/guessability/`.
- **Timing:** does knowledge show in the first seconds of looking, before the choice?

---

## 5. Where the code is

| What | Where (under `src/`) |
|---|---|
| Study 1 analyses (the paper's code) | `analyses/`: `scan_strategies`, `last_visitation`, `attention_allocation`, `correctness_by_length`, `correctness_prediction`, `error_analysis`, `text_qa_relationship` |
| Study 2, the paper's path | `analyses/correctness_prediction/knowledge_regimes/`; with the answer key hidden from the model, `analyses/correctness_prediction/answer_hidden/` |
| Study 2 and the new direction | `explorations/`: `regime_probability`, `knowledge_detection`, `position_bias`, `guessability`, `drift_diffusion`, `selected_gaze_gap_urgolites_2018` |
| Study 2 materials and design | `experiment/`, and `notebooks/experiment/` |
| Data preparation | `ingest/`, `features/` (see `data-pipeline.md`) |

Each `explorations/` folder's `__init__.py` says what it does and what state it is in.

---

## 6. The paper

The latest draft is in `papers/correctness_prediction/Nature Comunications/`. Its framing,
correctness as a stand-in for confidence, predates Study 2's results and will change. Claude
reads `papers/` but never writes there. The old version of this file maps draft2's sections to
the code (§6 there).

---

## 7. Key references for the new direction

- Shimojo et al. 2003, *Nature Neuroscience*: the gaze cascade.
- Krajbich, Armel & Rangel 2010; Krajbich & Rangel 2011: the attentional drift-diffusion model
  (aDDM), for two and three options.
- Thomas et al. 2019, *Nature Human Behaviour*: GLAM, the gaze-weighted linear accumulator.
- Zylberberg, Krajbich & Shadlen 2026: whether the last look comes before or after the choice.
- Russek, Callaway & Griffiths 2024, *Cognitive Science*: inferring option values from
  fixations by inverting a cognitive model.
- Konovalov & Krajbich 2019, *Judgment and Decision Making*: response times reveal strength of
  preference.
- Sepulveda et al. 2020: attention boosts goal-relevant evidence, not value as such, which
  supports reading "value" as "evidence of being correct" here.

Notes on these, and more, are in the claude.ai project *QA_eyetracking_workspace* (not in this
repo) and in Zotero (collection "Inferring option values from gaze & RT").
