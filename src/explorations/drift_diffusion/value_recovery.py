"""Reading the answers' values off a trial by inverting the pretend reader, as Russek, Callaway &
Griffiths (2024) inverted their model of fixations in choice.

**The idea.** The aDDM (`addm.py`) turns four answer values into a whole trial: where the eyes
go, which answer is chosen, and when. There is no formula for going back, from a trial to the
values behind it. So we simulate many trials from values drawn at random, and train a model to
predict each answer's value from what its simulated trial looks like. Given a real trial, the
model then says which values the pretend reader would most likely have had, to behave as the
person did.

**The simulated trials** (`simulate_examples`). An aDDM variation at its fit to the study, by
default the best (`addm.BEST`): the parameters everyone shares, and each person's own speed `d`
and noise `sigma`.
Each simulated trial copies the setting of one of that person's real trials -- which letter sat
where, how many words each text has, how easy the question is -- and is given four values drawn
independently and uniformly from 0 to `V_MAX`. Nothing about the values comes from the person's
choice. Simulated trials with no decision by `gaze_process.MAX_MS` are left out and counted: every
real trial has one.

**What the model sees** (`features`), computed by one function for simulated and real trials,
from the visits up to the press. For each answer: where it sat and how many words it has; how long
and how often it was looked at, and its share of the looking at answers; the length of its first
look and when that look began; how long it was looked at in the last `LAST_MS` before the press;
the order in which it was first looked at; whether it was the first or the last answer looked at;
and whether it was chosen. For the trial: the decision time, the looking at the question, the
question's words and ease, and the person's `d` and `sigma`. There is one row per answer: its own
numbers, then the other three answers' numbers, the most looked at first, then the trial's. So
the model treats the four letters alike, and the target is that one answer's value.

**The model** (`train`): gradient-boosted trees, scikit-learn's `HistGradientBoostingRegressor`,
fitted by squared error. Its prediction is therefore the average value among simulated trials that
look like the one given, the values being drawn uniformly: with little to go on it predicts near
the middle of the range, `V_MAX / 2`. `score` measures it on simulated trials it was not trained
on, beside models that see less (`SUBSETS`): the choice alone, and the choice with the decision
time and the person's and question's settings.

**Which trials.** `run` fits, simulates and reads the values off all of a study's trials.
`recover` takes the trials to simulate and the trials to read apart, so that the values can be read
off trials the fit never saw (`held_out.py`).

**What it rests on.** The aDDM was fitted under assumed values (`addm.py`): in Study 1 and under
partial knowledge the chosen answer was given the highest value, so the shared parameters and each
person's `d` and `sigma` were fitted with the choice handed in. The values read off here are the
values that model would need; how much they mean depends on how well it describes people.
"""

from __future__ import annotations

from typing import Dict, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import HistGradientBoostingRegressor

from src.config import columns as Con
from src.explorations.drift_diffusion import addm as A
from src.explorations.drift_diffusion import gaze_process as G
from src.explorations.drift_diffusion.data import (
    CONDITION, CONDITION_ORDER, KEYS, LABELS, load_fixations, load_layout, load_trials, usable,
)
from src.explorations.drift_diffusion.signatures import ANALYSIS, CONDITION_COLOURS
from src.lib.plotting.output import save_output

V_MAX = 5.0       # the values are drawn uniformly from 0 to this; the fits' values run from about 0 to 4
LAST_MS = 1000    # "the last second" before the press
PID = Con.PARTICIPANT_ID

# The numbers per answer and per trial, in the order `features` writes them.
ANSWER_NAMES = ["at_top", "at_left", "at_right", "at_bottom", "log_words", "dwell_s", "dwell_share", "n_visits",
                "first_look_s", "first_look_at", "seen", "order_seen", "last_second_s", "first_looked",
                "last_looked", "chosen"]
TRIAL_NAMES = ["rt_s", "log_rt", "question_dwell_s", "question_visits", "answer_visits", "log_question_words",
               "log_ease", "log_d", "log_sigma"]
COLUMNS = ([f"own_{n}" for n in ANSWER_NAMES] + [f"other{k}_{n}" for k in (1, 2, 3) for n in ANSWER_NAMES]
           + TRIAL_NAMES)
# The models that see less, by the columns they see.
SUBSETS = {
    "choice": ["own_chosen"],
    "choice and time": ["own_chosen", "rt_s", "log_rt", "log_question_words", "log_ease", "log_d", "log_sigma",
                        "own_log_words"],
    "everything": COLUMNS,
}


def simulate_examples(trials: pd.DataFrame, people: pd.DataFrame, fit: dict, habit: dict, visits: pd.DataFrame,
                      layout: pd.DataFrame, *, n_reps: int, seed: int, variant: str = A.BEST[0]) -> dict:
    """`n_reps` simulated trials for every trial of `trials` (one study's usable trials, with their
    question ease in `ease`, as `addm.run_variants` builds them), each with four values drawn
    uniformly from 0 to `V_MAX`, at the study's fit `fit` of `variant` and the person's own
    `d` and `sigma` (`people`, from `addm.fit_per_person`). Returns the decided ones as `features`
    takes them, with their values (`values`, n x 4, A-D) and their person, and the number left out
    with no decision (`undecided`)."""
    spec = A.spec_of(variant)
    assert spec["gaze"] == "active", "the evidence-driven eyes write their visits down as they go"
    fitted = people.drop_duplicates(PID).set_index(PID)
    rng = np.random.default_rng(seed)
    parts, undecided = [], 0
    for k, (pid, tp) in enumerate(trials.groupby(PID, sort=True)):
        tp = tp.reset_index(drop=True)
        sims = A.make_sims(tp, visits, layout, habit, n_reps=n_reps, gaze="active", cut_ms=0.0,
                           values=spec["values"], seed=seed + k)
        n = len(sims["seeds"])
        # The values, drawn here and handed to the simulator as they are: no rank, no guesses.
        values = rng.uniform(0.0, V_MAX, (n, 4))
        sims["rank"], sims["base"] = np.full((n, 4), -1), values
        p = {**{q: fit[q] for q in A.DEFAULTS}, "d": fitted.at[pid, "d"], "sigma": fitted.at[pid, "sigma"]}
        out = A.simulate(sims, p, spec, visits=True)
        offsets, vs, v0, v1 = out["visit_steps"]
        decided = out["choice"] >= 0
        undecided += int((~decided).sum())
        vt = np.repeat(np.arange(n), np.diff(offsets))
        keep_v = decided[vt]
        new_index = np.cumsum(decided) - 1
        words = np.tile(G.place_words(tp, layout), (n_reps, 1))
        parts.append(dict(
            vt=new_index[vt[keep_v]], place=vs[keep_v],
            start=(v0[keep_v] * A.DT_MS * out["stretch"][vt[keep_v]]).astype(float),
            end=(v1[keep_v] * A.DT_MS * out["stretch"][vt[keep_v]]).astype(float),
            letters=sims["letters"][decided], words=words[decided], choice=out["choice"][decided],
            rt_ms=out["rt_ms"][decided].astype(float), ease=_ease_used(sims["ease"], sims["text"], spec)[decided],
            d=np.full(decided.sum(), p["d"]), sigma=np.full(decided.sum(), p["sigma"]),
            values=values[decided], person=np.full(decided.sum(), pid, dtype=object),
        ))
    shift = np.cumsum([0] + [len(x["rt_ms"]) for x in parts[:-1]])
    ex = {key: np.concatenate([x[key] + s if key == "vt" else x[key] for x, s in zip(parts, shift)])
          for key in parts[0]}
    ex["undecided"] = undecided
    return ex


def _ease_used(ease: np.ndarray, text: np.ndarray, spec: dict) -> np.ndarray:
    """The question ease the model uses: where the variation leaves the ease out without the text
    (`difficulty="text"` in `addm.py`), the average, 1, on the trials read without it."""
    return np.where(text, ease, 1.0) if spec["difficulty"] == "text" else ease


def real_trials(trials: pd.DataFrame, visits: pd.DataFrame, layout: pd.DataFrame, people: pd.DataFrame, *,
                variant: str = A.BEST[0]) -> dict:
    """The real trials (`trials`, as `simulate_examples` takes them) in the form `features` takes:
    their visits up to the press (`visits`, from `gaze_process.load_visits`), the letters and words
    at each place, the choice, the decision time, the ease as `variant` uses it, and the person's
    fitted `d` and `sigma`."""
    tr = trials.reset_index(drop=True)
    v = visits.merge(tr[KEYS].assign(_i=np.arange(len(tr))), on=KEYS)
    assert v["_i"].nunique() == len(tr), "a trial without visits"
    v = v.sort_values(["_i", "start"], kind="stable")
    fitted = people.drop_duplicates(PID).set_index(PID)
    return dict(
        vt=v["_i"].to_numpy(), place=v["state"].to_numpy(), start=v["start"].to_numpy(float),
        end=v["end"].to_numpy(float), letters=G.letter_of_place(tr, layout), words=G.place_words(tr, layout),
        choice=tr["chosen"].map({l: i for i, l in enumerate(LABELS)}).to_numpy(),
        rt_ms=tr["decision_ms"].to_numpy(float),
        ease=_ease_used(tr["ease"].to_numpy(float), (tr[CONDITION] != "no knowledge").to_numpy(), A.spec_of(variant)),
        d=fitted.loc[tr[PID], "d"].to_numpy(float), sigma=fitted.loc[tr[PID], "sigma"].to_numpy(float),
    )


def features(ex: dict) -> np.ndarray:
    """The numbers the model sees (see the module docstring), one row per trial and answer
    (trial-major: trial 0's A, B, C, D, then trial 1's ...), columns `COLUMNS`. `ex` holds the
    visits (`vt` the trial, `place` 0 for the question and 1-4 for top, left, right, bottom,
    `start` and `end` in ms from the first fixation, sorted by trial and start), and per trial the
    letter at each place (`letters`), the words at the question and each place (`words`), the
    chosen letter (`choice`, 0-3), the decision time (`rt_ms`), the question's ease, and `d` and
    `sigma`."""
    vt, place, start, end = ex["vt"], ex["place"], ex["start"], ex["end"]
    rt, letters = ex["rt_ms"], ex["letters"]
    n = len(rt)
    rows = np.arange(n)
    ans = place > 0
    lv = np.where(ans, letters[vt, np.maximum(place - 1, 0)], -1)
    dur = end - start

    def per_letter(x):
        out = np.zeros((n, 4))
        np.add.at(out, (vt[ans], lv[ans]), x[ans])
        return out

    dwell = per_letter(dur)
    count = per_letter(np.ones_like(dur))
    last = per_letter(np.clip(np.minimum(end, rt[vt]) - np.maximum(start, rt[vt] - LAST_MS), 0, None))
    seen = count > 0
    # Each answer's first look: the first of its visits, the visits being in time order.
    a_vt, a_lv, a_start, a_dur = vt[ans], lv[ans], start[ans], dur[ans]
    key, first = np.unique(a_vt * 4 + a_lv, return_index=True)
    first_at = np.full(n * 4, np.inf)
    first_dur = np.zeros(n * 4)
    first_at[key], first_dur[key] = a_start[first], a_dur[first]
    first_at, first_dur = first_at.reshape(n, 4), first_dur.reshape(n, 4)
    order = np.where(seen, np.argsort(np.argsort(first_at, axis=1, kind="stable"), axis=1), 4)
    first_answer, last_answer = np.full(n, -1), np.full(n, -1)
    t, i = np.unique(a_vt, return_index=True)
    first_answer[t] = a_lv[i]
    t, i = np.unique(a_vt[::-1], return_index=True)
    last_answer[t] = a_lv[::-1][i]
    place_of = np.empty((n, 4), int)
    place_of[rows[:, None], letters] = np.arange(4)[None, :]
    words = np.take_along_axis(ex["words"][:, 1:], place_of, axis=1)
    total = dwell.sum(axis=1, keepdims=True)
    assert (total > 0).all(), "a trial with no looking at the answers"
    letter = np.arange(4)[None, :]
    per = np.stack([
        *(place_of == p for p in range(4)), np.log(words), dwell / 1000, dwell / total, count, first_dur / 1000,
        np.where(seen, first_at, rt[:, None]) / rt[:, None], seen, order, last / 1000,
        first_answer[:, None] == letter, last_answer[:, None] == letter, ex["choice"][:, None] == letter,
    ], axis=2).astype(float)  # n x 4 x len(ANSWER_NAMES)
    q = ~ans
    trial = np.column_stack([
        rt / 1000, np.log(rt), np.bincount(vt[q], dur[q], minlength=n) / 1000, np.bincount(vt[q], minlength=n),
        np.bincount(vt[ans], minlength=n), np.log(ex["words"][:, 0]), np.log(ex["ease"]), np.log(ex["d"]),
        np.log(ex["sigma"]),
    ])
    out = []
    for j in range(4):
        others = np.array([l for l in range(4) if l != j])
        # The other three, the most looked at first (ties in letter order).
        o = others[np.argsort(-dwell[:, others], axis=1, kind="stable")]
        out.append(np.column_stack([per[:, j], *(per[rows, o[:, k]] for k in range(3)), trial]))
    x = np.stack(out, axis=1).reshape(n * 4, -1)
    assert x.shape[1] == len(COLUMNS) and np.isfinite(x).all(), "a feature that is not a finite number"
    return x


def train(x: np.ndarray, y: np.ndarray, columns, *, seed: int = 0) -> HistGradientBoostingRegressor:
    """The model, on the columns `columns` of `x` (one row per trial and answer, `features`),
    predicting each answer's value `y`. A fixed number of rounds, so no part of the training data
    is held back."""
    idx = [COLUMNS.index(c) for c in columns]
    model = HistGradientBoostingRegressor(max_iter=400, learning_rate=0.1, max_leaf_nodes=63, min_samples_leaf=50,
                                          early_stopping=False, random_state=seed)
    return model.fit(x[:, idx], y)


def predict(model: HistGradientBoostingRegressor, x: np.ndarray, columns) -> np.ndarray:
    """The four predicted values of every trial (n x 4, A-D)."""
    return model.predict(x[:, [COLUMNS.index(c) for c in columns]]).reshape(-1, 4)


def score(pred: np.ndarray, values: np.ndarray) -> Dict[str, float]:
    """How well predicted values (n x 4) match the true ones: the share of the values' variance
    explained, overall and once each trial's mean is taken away (how the four answers compare);
    and how often the answer predicted best is the best one."""
    r2 = 1 - ((pred - values) ** 2).sum() / ((values - values.mean()) ** 2).sum()
    rel_p, rel_v = pred - pred.mean(axis=1, keepdims=True), values - values.mean(axis=1, keepdims=True)
    r2_rel = 1 - ((rel_p - rel_v) ** 2).sum() / (rel_v ** 2).sum()
    return {"r2": r2, "r2_within_trial": r2_rel, "best_found": (pred.argmax(axis=1) == values.argmax(axis=1)).mean()}


# --- The real trials --------------------------------------------------------------------------------

def answer_table(trials: pd.DataFrame, pred: np.ndarray, x: np.ndarray) -> pd.DataFrame:
    """One row per real trial and answer (`trials` in the order `real_trials` took them, `x` their
    `features`, `pred` their predicted values): the ids, the group or regime, the question, the
    letter, whether it was chosen, whether the trial was answered right, the predicted value and
    the answer's share of the looking at answers."""
    t = trials.reset_index(drop=True)
    rep = lambda col: np.repeat(t[col].to_numpy(), 4)
    out = pd.DataFrame({k: rep(k) for k in [*KEYS, CONDITION, "item"]})
    out["label"] = np.tile(LABELS, len(t))
    out["chosen"] = x[:, COLUMNS.index("own_chosen")] == 1
    out["right_trial"] = rep("chosen") == "A"
    out["value"] = pred.ravel()
    out["dwell_share"] = x[:, COLUMNS.index("own_dwell_share")]
    return out


def _across_people(per_person: pd.DataFrame, by, cols) -> pd.DataFrame:
    """The mean over people of each column `cols` of `per_person` (one row per person and `by`),
    with its 95% interval, a one-sample t-test against 0, and the number of people above 0."""
    rows = []
    for key, g in per_person.groupby(by, sort=False):
        for c in cols:
            v = g[c].dropna().to_numpy()
            t = stats.ttest_1samp(v, 0.0) if len(v) > 1 else None
            half = stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else np.nan
            rows.append({**dict(zip(by, key if isinstance(key, tuple) else (key,))), "measure": c,
                         "mean": v.mean(), "ci_low": v.mean() - half, "ci_high": v.mean() + half,
                         "p": t.pvalue if t else np.nan, "n_people": len(v), "n_above_0": int((v > 0).sum())})
    return pd.DataFrame(rows)


def unchosen_contrasts(ans: pd.DataFrame) -> Dict[str, pd.DataFrame]:
    """Comparisons among the answers not chosen, which the choice itself does not settle, in the
    predicted value and, beside it, in the share of looking:

    * `B_vs_CD`: on trials answered right, B against the mean of C and D (the letters are built to
      run A > B > C > D in plausibility; `docs/glossary.md`);
    * `C_vs_D`: on trials answered right, C against D;
    * `A_vs_other_wrong`: on trials answered wrong, the right answer A against the mean of the two
      wrong answers not chosen.

    Each is worked out per trial, averaged per person and group or regime (`per_person`), then over
    people (`summary`)."""
    un = ans[~ans["chosen"]]
    idx = [*KEYS, CONDITION]
    per_trial = []
    for measure in ["value", "dwell_share"]:
        right = un[un["right_trial"]].pivot_table(index=idx, columns="label", values=measure)
        per_trial.append(pd.DataFrame({"B_vs_CD": right["B"] - right[["C", "D"]].mean(axis=1),
                                       "C_vs_D": right["C"] - right["D"]}).add_suffix(f"__{measure}"))
        wrong = un[~un["right_trial"]]
        a = wrong[wrong["label"] == "A"].set_index(idx)[measure]
        others = wrong[wrong["label"] != "A"].groupby(idx)[measure].mean()
        per_trial.append((a - others).rename(f"A_vs_other_wrong__{measure}").to_frame())
    per_trial = pd.concat(per_trial, axis=1).reset_index()
    cols = [c for c in per_trial.columns if "__" in c]
    per_person = per_trial.groupby([Con.PARTICIPANT_ID, CONDITION], sort=False)[cols].mean().reset_index()
    n_trials = per_trial[cols].notna().groupby(per_trial[CONDITION]).sum()
    summary = _across_people(per_person, [CONDITION], cols)
    summary["n_trials"] = [n_trials.at[c, m] for c, m in zip(summary[CONDITION], summary["measure"])]
    return {"per_person": per_person, "summary": summary}


def guess_agreement(ans: pd.DataFrame) -> Dict[str, pd.DataFrame]:
    """Study 2: do the answers' predicted values follow how often people without the text guess
    them? The guess share of each answer is `(n + 1) / (N + 4)` over the Prolific guesses at its
    question (`addm.guess_values` / 10). Among the three answers not chosen on each trial, each
    measure's difference from that trial's mean is correlated with the guess share's, per person
    and regime, for the predicted value and for the share of looking; then averaged over people."""
    # `ans` as `answer_table` builds it: each trial's A, B, C, D in turn.
    assert (ans["label"].to_numpy() == np.tile(LABELS, len(ans) // 4)).all(), "answers out of order"
    ans = ans.assign(guess_share=(A.guess_values(ans["item"].iloc[::4]) / 10).ravel())
    un = ans[~ans["chosen"]].copy()
    for c in ["value", "dwell_share", "guess_share"]:
        un[c] = un[c] - un.groupby(KEYS)[c].transform("mean")
    rows = []
    for (pid, cond), g in un.groupby([Con.PARTICIPANT_ID, CONDITION], sort=False):
        rows.append({Con.PARTICIPANT_ID: pid, CONDITION: cond,
                     "r_value": np.corrcoef(g["value"], g["guess_share"])[0, 1],
                     "r_dwell_share": np.corrcoef(g["dwell_share"], g["guess_share"])[0, 1]})
    per_person = pd.DataFrame(rows)
    return {"per_person": per_person,
            "summary": _across_people(per_person, [CONDITION], ["r_value", "r_dwell_share"])}


def by_letter(ans: pd.DataFrame) -> pd.DataFrame:
    """The mean predicted value of each letter, per group or regime and for trials answered right
    and wrong: averaged per person first, then over people, with a 95% interval."""
    per_person = (ans.groupby([CONDITION, "right_trial", "label", Con.PARTICIPANT_ID], sort=False)["value"].mean()
                  .reset_index())
    out = per_person.groupby([CONDITION, "right_trial", "label"], sort=False)["value"].agg(["mean", "std", "size"])
    out["ci_half"] = stats.t.ppf(0.975, out["size"] - 1) * out["std"] / np.sqrt(out["size"])
    n_trials = ans.groupby([CONDITION, "right_trial", "label"], sort=False).size()
    return out.rename(columns={"size": "n_people"}).assign(n_trials=n_trials).reset_index()


def spread(ans: pd.DataFrame) -> pd.DataFrame:
    """How far apart each trial's four predicted values lie, per group or regime and for trials
    answered right and wrong: the chosen answer's value minus the mean of the other three
    (`chosen_minus_others`), the highest minus the lowest of the other three (`others_range`), and
    the standard deviation of all four (`sd_of_four`). Worked out per trial, averaged per person,
    then over people, with a 95% interval."""
    idx = [*KEYS, CONDITION, "right_trial"]
    others = ans[~ans["chosen"]].groupby(idx, sort=False)["value"]
    per_trial = pd.DataFrame({
        "chosen_minus_others": ans[ans["chosen"]].set_index(idx)["value"] - others.mean(),
        "others_range": others.max() - others.min(),
        "sd_of_four": ans.groupby(idx, sort=False)["value"].std(ddof=0),
    }).reset_index()
    cols = ["chosen_minus_others", "others_range", "sd_of_four"]
    per_person = per_trial.groupby([CONDITION, "right_trial", Con.PARTICIPANT_ID], sort=False)[cols].mean()
    long = per_person.reset_index().melt([CONDITION, "right_trial", Con.PARTICIPANT_ID], cols, var_name="measure")
    out = long.groupby([CONDITION, "right_trial", "measure"], sort=False)["value"].agg(["mean", "std", "size"])
    out["ci_half"] = stats.t.ppf(0.975, out["size"] - 1) * out["std"] / np.sqrt(out["size"])
    n_trials = per_trial.groupby([CONDITION, "right_trial"], sort=False).size().rename("n_trials")
    return out.rename(columns={"size": "n_people"}).reset_index().join(n_trials, on=[CONDITION, "right_trial"])


def plot_values(scores: pd.DataFrame, pred_test: np.ndarray, test_values: np.ndarray, ans: pd.DataFrame,
                contrasts: pd.DataFrame, *, dataset_key: str, conds, guesses: Optional[pd.DataFrame] = None,
                facets: Optional[dict] = None, save: Optional[bool] = None) -> pd.DataFrame:
    """Top: how well the values come back on simulated trials the model was not trained on --
    predicted against true (one dot per answer, a sample of 20,000), and how often the answer
    predicted best is the best one, for the model that sees everything and for those that see
    less. Bottom, the real trials: the mean predicted value of each letter per group or regime
    (solid: answered right, dashed: wrong); and the comparisons among the answers not chosen
    (`unchosen_contrasts`), in the predicted value and in the share of looking, each a mean over
    people with its 95% interval. With `guesses` (`guess_agreement`'s summary), top right: how
    closely the answers not chosen follow the guess shares, per regime. The tables add how far
    apart each trial's values lie (`spread`). `facets` (name: value) are added to the saved files'
    names, to tell apart runs on other fits or other trials."""
    letters = by_letter(ans)
    fig, axes = plt.subplots(2, 3, figsize=(16, 9.5))
    rng = np.random.default_rng(0)
    pick = rng.choice(pred_test.size, min(20_000, pred_test.size), replace=False)
    ax = axes[0, 0]
    ax.scatter(test_values.ravel()[pick], pred_test.ravel()[pick], s=2, alpha=0.15, color="#1f5fa8", rasterized=True)
    ax.plot([0, V_MAX], [0, V_MAX], color="0.4", lw=1, ls=":")
    ax.set(xlabel="true value (simulated)", ylabel="predicted value", title="simulated trials, held out",
           xlim=(0, V_MAX), ylim=(0, V_MAX))
    ax = axes[0, 1]
    x = np.arange(len(scores))
    ax.bar(x - 0.2, scores["best_found"], 0.4, color="#1f5fa8", label="best answer found")
    ax.bar(x + 0.2, scores["r2_within_trial"], 0.4, color="#e0782b", label="R² of how the four compare")
    ax.axhline(0.25, color="0.4", lw=1, ls=":")
    ax.set_xticks(x, scores["model"])
    ax.set(ylim=(0, 1), title="what the model needs (dotted: chance of finding the best)")
    ax.legend(frameon=False, fontsize=8)
    ax = axes[0, 2]
    if guesses is None:
        ax.axis("off")
    else:
        for k, (measure, colour) in enumerate([("r_value", "#1f5fa8"), ("r_dwell_share", "#e0782b")]):
            d = guesses[guesses["measure"] == measure].set_index(CONDITION).reindex(conds)
            y = np.arange(len(conds)) + (k - 0.5) * 0.2
            ax.errorbar(d["mean"], y, xerr=[d["mean"] - d["ci_low"], d["ci_high"] - d["mean"]], fmt="o",
                        color=colour, capsize=2, label="predicted value" if measure == "r_value" else "share of looking")
        ax.axvline(0, color="0.5", lw=1)
        ax.set_yticks(range(len(conds)), conds)
        ax.set(xlabel="correlation with the guess share (mean over people)",
               title="answers not chosen: following the guesses?")
        ax.legend(frameon=False, fontsize=8)
    ax = axes[1, 0]
    for c in conds:
        for right, ls in [(True, "-"), (False, "--")]:
            d = letters[(letters[CONDITION] == c) & (letters["right_trial"] == right)].set_index("label").reindex(LABELS)
            ax.errorbar(np.arange(4) + (0.04 if not right else 0), d["mean"], d["ci_half"], ls=ls, marker="o",
                        color=CONDITION_COLOURS[c], label=f"{c}, {'right' if right else 'wrong'}", capsize=2)
    ax.set_xticks(range(4), LABELS)
    ax.set(ylabel="mean predicted value", title="real trials: each letter's value")
    ax.legend(frameon=False, fontsize=7)
    for ax, measure in zip(axes[1, 1:], ["value", "dwell_share"]):
        s = contrasts[contrasts["measure"].str.endswith(f"__{measure}")]
        names = ["B_vs_CD", "C_vs_D", "A_vs_other_wrong"]
        for k, c in enumerate(conds):
            d = s[s[CONDITION] == c].set_index("measure").reindex([f"{n}__{measure}" for n in names])
            y = np.arange(len(names)) + (k - (len(conds) - 1) / 2) * 0.15
            ax.errorbar(d["mean"], y, xerr=[d["mean"] - d["ci_low"], d["ci_high"] - d["mean"]], fmt="o",
                        color=CONDITION_COLOURS[c], label=c, capsize=2)
        ax.axvline(0, color="0.5", lw=1)
        ax.set_yticks(range(len(names)), ["B − mean(C, D)\n(right trials)", "C − D\n(right trials)",
                                          "A − other unchosen\n(wrong trials)"])
        ax.set(title=f"answers not chosen: {'predicted value' if measure == 'value' else 'share of looking'}")
        ax.legend(frameon=False, fontsize=7)
    fig.suptitle(f"{dataset_key}: the answers' values read off the trials by inverting the "
                 + (", ".join(f"{k} {v}" for k, v in facets.items()) if facets else "best aDDM"))
    fig.tight_layout()
    save_output(fig, analysis=ANALYSIS, plot="addm_value_recovery",
                tables={"scores": scores, "by_letter": letters, "unchosen_contrasts": contrasts, "answers": ans,
                        "spread": spread(ans), **({"guess_agreement": guesses} if guesses is not None else {})},
                save=save, dataset=dataset_key, **(facets or {}))
    return letters


def recover(sim_trials: pd.DataFrame, real: pd.DataFrame, fit: dict, people: pd.DataFrame, habit: dict,
            visits: pd.DataFrame, layout: pd.DataFrame, *, variant: str, dataset_key: str, n_reps_train: int,
            n_reps_test: int, seed: int = 0, facets: Optional[dict] = None, save: Optional[bool] = None) -> dict:
    """The values read off the real trials `real`: `n_reps_train` simulated trials per trial of
    `sim_trials` to train on and `n_reps_test` more to score on, at the fit `fit` of `variant` and
    each person's `d` and `sigma` (`people`); the models and their scores; then `real`'s predicted
    values, the comparisons, and the figure with its tables (`facets` as `plot_values` takes them).
    Both trial tables are usable trials with their question's `item` and `ease`; `visits` must hold
    the visits of `real`, and `habit` is the reading habit the fit was made with."""
    train_ex = simulate_examples(sim_trials, people, fit, habit, visits, layout, n_reps=n_reps_train,
                                 seed=seed + 1_000, variant=variant)
    test_ex = simulate_examples(sim_trials, people, fit, habit, visits, layout, n_reps=n_reps_test,
                                seed=seed + 5_000_000, variant=variant)
    x_train, x_test = features(train_ex), features(test_ex)
    models, rows = {}, []
    for name, cols in SUBSETS.items():
        models[name] = train(x_train, train_ex["values"].ravel(), cols, seed=seed)
        rows.append({"model": name, **score(predict(models[name], x_test, cols), test_ex["values"]),
                     "n_train_trials": len(train_ex["rt_ms"]), "n_test_trials": len(test_ex["rt_ms"]),
                     "undecided_left_out": train_ex["undecided"] + test_ex["undecided"]})
    scores = pd.DataFrame(rows)
    pred_test = predict(models["everything"], x_test, COLUMNS)
    x_real = features(real_trials(real, visits, layout, people, variant=variant))
    ans = answer_table(real, predict(models["everything"], x_real, COLUMNS), x_real)
    contrasts = unchosen_contrasts(ans)
    guesses = guess_agreement(ans) if dataset_key == "knowqa" else None
    letters = plot_values(scores, pred_test, test_ex["values"], ans, contrasts["summary"], dataset_key=dataset_key,
                          conds=CONDITION_ORDER[dataset_key], guesses=guesses["summary"] if guesses else None,
                          facets=facets, save=save)
    return {"scores": scores, "answers": ans, "by_letter": letters, "contrasts": contrasts, "guesses": guesses,
            "models": models, "pred_test": pred_test, "test": test_ex, "x_real": x_real}


def run(dataset_key: str, *, n_reps_train: int, n_reps_test: int, seed: int = 0, save: Optional[bool] = None) -> dict:
    """Everything for one study, on all its trials: the best aDDM's fit (`addm.run_variants`, read
    from the cache where it was fitted before), then `recover` with the same trials to simulate
    and to read."""
    fix = load_fixations(dataset_key)
    trials = load_trials(dataset_key, fix)
    layout = load_layout(dataset_key)
    res = A.run_variants(fix, trials, layout, dataset_key, verbose=False)
    tr = A.trial_items(usable(trials), dataset_key)
    tr = tr.assign(ease=A.item_ease(tr, dataset_key))
    fit = res["fits"][res["fits"]["variant"] == A.BEST[0]].iloc[0].to_dict()
    people = res["people"][res["people"]["variant"] == A.BEST[1]]
    return recover(tr, tr, fit, people, res["habit"], res["visits"], layout, variant=A.BEST[0],
                   dataset_key=dataset_key, n_reps_train=n_reps_train, n_reps_test=n_reps_test, seed=seed, save=save)
