"""Where the pretend reader looks: the eyes behind the aDDM simulations (`addm.py`).

**Visits.** Consecutive fixations on one area make one visit, from the start of its first
fixation to the end of its last; the time between visits (saccades, blinks, looks off the five
areas) is a gap. Only gaze before the final selection press counts, and the visit under way at
the press is cut at it. Model and data are compared on visits on both sides, so the short
saccades inside a visit count as looking at that area in both.

**A value-blind reading habit** (`fit_habit`, `generate`), learned from real visits (in
`addm.py`, all of one study's), by place on screen (question, top, left, right, bottom), never by letter:

* where the first visit goes;
* where the next one goes, given the current place and how many of the four answers have been
  seen so far -- the first reading pass, then going back and forth;
* how long a visit lasts, drawn from real visits that the press did not cut short, by place and
  by whether it is the first visit to that area or a return, and stretched to the length of the
  text being looked at (below);
* the gap after it, drawn from real gaps.

**Look lengths follow the text.** Answers run from 2 to 13 words, and reading a long one takes
longer. So each real visit's length is first brought to a reference text length (divided by its
words over the reference, to a power), and a simulated look's length is multiplied by the same
power of the words at the place it looks at (`look_scale`). The power is measured on the visits
the habit is learned from, separately for the question and the answers and for first visits and returns, as the
within-person slope of log visit length on log words (`fit_habit`). In the data it is about 0.6
for first reads of answers, 0.4 for returns, and close to 0 for the first glance at the
question, which is not a read.

Nothing in it knows which answer is correct or chosen, so in a simulation every link between
gaze and choice comes from the decision model. Where a place and number seen have fewer than
`MIN_CELL` real transitions, that place's transitions pooled over the numbers seen are used
instead; `fit_habit` counts these cells.

**A value-conditioned habit**, as Krajbich & Rangel (2011) sampled their fixations, when
`fit_habit` is given the answers' values. Visit lengths are then drawn by the value of the answer
looked at (and first visit or return) instead of by place, and the place habit's next-look
probabilities are reweighted by the value of the answer at each place: one weight per value,
separately for the first reading pass and after all four answers have been seen, fitted as a
conditional logit on top of the place transitions (the question keeps weight 1).

**Replay** (`replay`): each trial's own visits up to its press, or up to some time before it,
then the habit from there on, starting after a gap with the place that follows the last real
one.

**Eyes driven by the evidence** are drawn inside the simulator (`addm._run_active`), from the
habit as `habit_arrays` gives it: the same first visit, visit lengths and gaps, with the place
habit's next-look probabilities reweighted by the evidence each answer has gathered so far.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from src.config import columns as Con
from src.explorations.drift_diffusion.data import KEYS, LABELS, usable

STATES = ["question", "top", "left", "right", "bottom"]  # 0 is the question, 1-4 the answer places
QUESTION = 0
MIN_CELL = 30
MAX_MS = 120_000  # gaze is generated this far; a simulated reader undecided by then never decides


def load_visits(fix: pd.DataFrame, trials: pd.DataFrame, layout: pd.DataFrame) -> pd.DataFrame:
    """One row per visit before the decision, on the usable trials: the trial ids, `area`
    (question, answer_A .. answer_D), `state` (0 question, 1-4 top, left, right, bottom),
    `start` and `end` (ms from the first fixation; the last visit cut at the press), `final`
    (the last visit before the press), `gap_after` (ms to the next visit; NaN for the final
    one) and `words` (how many words the area visited has, from `layout`)."""
    tr = usable(trials)[[*KEYS, "decision_ms"]]
    f = fix[fix["before_decision"]][[*KEYS, "area", "start", "end"]].merge(tr, on=KEYS)
    f = f.sort_values([*KEYS, "start"], kind="stable")
    new_trial = f[KEYS].ne(f[KEYS].shift()).any(axis=1)
    f["visit"] = (new_trial | f["area"].ne(f["area"].shift())).cumsum()
    v = f.groupby("visit").agg(
        **{k: (k, "first") for k in [*KEYS, "area", "decision_ms"]}, start=("start", "first"), end=("end", "max"),
    ).reset_index(drop=True)
    v["end"] = np.minimum(v["end"], v["decision_ms"])

    places = layout.assign(area=Con.ANSWER_PREFIX + layout["label"])[[*KEYS, "area", "position", "words"]]
    v = v.merge(places, on=[*KEYS, "area"], how="left")
    v = v.merge(layout.drop_duplicates(KEYS)[[*KEYS, "question_words"]], on=KEYS, how="left")
    is_q = v["area"] == Con.QUESTION_AREA
    assert v.loc[~is_q, "position"].notna().all(), "an answer visit with no place on screen"
    v["position"] = v["position"].where(~is_q, STATES[QUESTION])
    v["words"] = v["words"].where(~is_q, v["question_words"])
    v = v.drop(columns="question_words")
    assert v["words"].notna().all(), "a visit to an area with no word count"
    v["state"] = v["position"].map({s: i for i, s in enumerate(STATES)}).astype(int)
    v = v.sort_values([*KEYS, "start"], kind="stable").reset_index(drop=True)
    nxt = v.groupby(KEYS)["start"].shift(-1)
    v["gap_after"] = nxt - v["end"]
    v["final"] = nxt.isna()
    assert (v["gap_after"].dropna() >= 0).all(), "visits overlap"
    return v


def visit_rows(visits: pd.DataFrame) -> pd.DataFrame:
    """The visits in the form `signatures.py` takes fixations: one row per visit, everything
    before the decision, and no confirming press beyond it (`confirm_ms` = `decision_ms`)."""
    return visits.assign(
        duration=visits["end"] - visits["start"], confirm_ms=visits["decision_ms"], before_decision=True,
    )[[*KEYS, "area", "start", "end", "duration", "decision_ms", "confirm_ms", "before_decision"]]


def fit_habit(visits: pd.DataFrame, place_values: pd.DataFrame | None = None) -> dict:
    """The reading habit (see the module docstring), from `visits`.
    With `place_values` -- the trial ids and the value of the answer at each place (`top`,
    `left`, `right`, `bottom`) -- the habit is also conditioned on the values."""
    v = visits.sort_values([*KEYS, "start"], kind="stable").reset_index(drop=True)
    v["is_return"] = v.duplicated([*KEYS, "state"])
    first_answer_visit = (v["state"] != QUESTION) & ~v["is_return"]
    v["n_seen"] = first_answer_visit.astype(int).groupby([v[k] for k in KEYS]).cumsum()
    v["next_state"] = v.groupby(KEYS)["state"].shift(-1)
    # Each visit's length brought to its kind's reference text length, so that a simulation can
    # stretch it to the text it is looking at (`look_scale`).
    exponent, ref = _length_scaling(v)
    kind = (v["state"] != QUESTION).to_numpy().astype(int)
    v["norm_ms"] = (v["end"] - v["start"]).to_numpy(float) * (ref[kind] / v["words"].to_numpy(float)) ** (
        exponent[kind, v["is_return"].to_numpy().astype(int)])

    first = np.bincount(v.groupby(KEYS)["state"].first(), minlength=5) / v.groupby(KEYS).ngroups
    moves = v[v["next_state"].notna()]
    counts = np.zeros((5, 5, 5))
    np.add.at(counts, (moves["state"].to_numpy(), moves["n_seen"].to_numpy(), moves["next_state"].astype(int).to_numpy()), 1)
    pooled = counts.sum(axis=1)
    assert (pooled.sum(axis=1) > 0).all(), "a place never left in the data"
    sparse = counts.sum(axis=2) < MIN_CELL
    trans = np.where(sparse[:, :, None], pooled[:, None, :], counts)
    trans = trans / trans.sum(axis=2, keepdims=True)

    kept = v[~v["final"]]
    durations = {(s, ret): d["norm_ms"].to_numpy(float) for (s, ret), d in kept.groupby(["state", "is_return"])}
    habit = {
        "first": first, "trans": trans, "durations": durations, "gaps": kept["gap_after"].to_numpy(float),
        "length_exponent": exponent, "ref_words": ref,
        "n_trials": v.groupby(KEYS).ngroups, "n_visits": len(v),
        "sparse_cells": int(sparse.sum()), "moves_in_sparse_cells": int(counts.sum(axis=2)[sparse].sum()),
    }
    if place_values is None:
        return habit

    pv = v[KEYS].merge(place_values, on=KEYS, how="left")[STATES[1:]].to_numpy(float)
    assert not np.isnan(pv).any(), "a visited trial with no values at its places"
    levels = np.unique(pv)
    looked = np.where(v["state"] > 0, pv[np.arange(len(v)), np.maximum(v["state"] - 1, 0)], np.nan)
    answer_kept = (v["state"] != QUESTION).to_numpy() & ~v["final"].to_numpy()
    habit["durations_by_value"] = {
        (lev, ret): v["norm_ms"].to_numpy(float)[answer_kept & (looked == lev) & (v["is_return"].to_numpy() == ret)]
        for lev in levels for ret in (False, True)
    }

    # Where the next look goes: the place habit's probabilities times one weight per value of the
    # answer at the target place, by phase (first reading pass, or all four answers seen).
    m = v["next_state"].notna().to_numpy()
    s, ns = v["state"].to_numpy()[m], v["n_seen"].to_numpy()[m]
    target = v["next_state"].to_numpy()[m].astype(int)
    base = trans[s, ns]
    lev_idx = np.searchsorted(levels, pv[m])
    phase = (ns == 4).astype(int)
    rows = np.arange(m.sum())

    ans_t = target > 0

    def nll(beta):
        """Minus the log-likelihood of the observed next looks, and its exact gradient: for each
        phase and value, the expected number of looks to answers of that value minus the
        observed number."""
        w = np.ones_like(base)
        w[:, 1:] = np.exp(beta.reshape(2, len(levels))[phase[:, None], lev_idx])
        q = base * w
        z = q.sum(axis=1)
        grad = np.zeros((2, len(levels)))
        np.add.at(grad, (np.repeat(phase, 4), lev_idx.ravel()), (q[:, 1:] / z[:, None]).ravel())
        np.add.at(grad, (phase[ans_t], lev_idx[rows[ans_t], target[ans_t] - 1]), -1.0)
        return -np.log(q[rows, target] / z).sum(), grad.ravel()

    # Converged once the gradient is below 1e-4 on a log-likelihood summed over thousands of
    # looks; at BFGS's default 1e-5 a fit already at its optimum can stop on floating-point
    # precision instead (no knowledge, where one value is all the answers have).
    res = minimize(nll, np.zeros(2 * len(levels)), jac=True, method="BFGS", options=dict(gtol=1e-4))
    assert res.success, f"the value weights of the habit did not converge: {res.message}"
    habit.update(levels=levels, log_weights=res.x.reshape(2, len(levels)))
    return habit


def _length_scaling(v: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """How a visit's length grows with the length of the text visited, from the visits the press
    did not cut short: the exponent (2 x 2: question or answers, first visit or return), the
    within-person least-squares slope of log length on log words; and each kind's reference text
    length (2: question, answers), its median number of words over those visits."""
    kept = v[~v["final"]]
    dur = (kept["end"] - kept["start"]).to_numpy(float)
    assert (dur > 0).all(), "a visit of no length"
    words = kept["words"].to_numpy(float)
    is_answer = (kept["state"] != QUESTION).to_numpy()
    is_return = kept["is_return"].to_numpy()
    pid = kept[Con.PARTICIPANT_ID].to_numpy()
    exponent, ref = np.empty((2, 2)), np.empty(2)
    for kind in (0, 1):
        of_kind = is_answer == bool(kind)
        ref[kind] = np.median(words[of_kind])
        for ret in (0, 1):
            m = of_kind & (is_return == bool(ret))
            lx, ly = pd.Series(np.log(words[m])), pd.Series(np.log(dur[m]))
            lx, ly = lx - lx.groupby(pid[m]).transform("mean"), ly - ly.groupby(pid[m]).transform("mean")
            assert (lx * lx).sum() > 0, f"no spread in text length to scale by ({['question', 'answers'][kind]}, return={bool(ret)})"
            exponent[kind, ret] = (lx * ly).sum() / (lx * lx).sum()
    return exponent, ref


def look_scale(habit: dict, words: np.ndarray) -> np.ndarray:
    """What the habit's look lengths are multiplied by, for sequences with `words` at each place
    (n x 5: the question, top, left, right, bottom): n x 5 x 2 (first visit, return), each place's
    text length over its kind's reference length, to the habit's exponent for that kind."""
    w = np.asarray(words, float)
    assert w.ndim == 2 and w.shape[1] == 5 and (w > 0).all(), "words must be n x 5 counts, all above 0"
    kind = np.array([0, 1, 1, 1, 1])
    return (w[:, :, None] / habit["ref_words"][kind][None, :, None]) ** habit["length_exponent"][kind][None, :, :]


def habit_arrays(habit: dict) -> dict:
    """The (value-blind) habit as plain arrays, for a simulator that draws the eyes as it goes:
    `first` (5), `trans` (5 x 5 x 5: place, answers seen, next place), the real visit lengths
    in ms pooled by place and first visit or return (`pool`; pool `k = 2 * place + return` runs
    from `pool_off[k]` to `pool_off[k + 1]`), and the real gaps (`gaps`, ms)."""
    pools = []
    for s in range(5):
        for ret in (False, True):
            pool = habit["durations"].get((s, ret))
            assert pool is not None and pool.size, f"no real visits to draw from for {STATES[s]}, return={ret}"
            pools.append(pool)
    return {
        "first": np.ascontiguousarray(habit["first"], dtype=float),
        "trans": np.ascontiguousarray(habit["trans"], dtype=float),
        "pool": np.concatenate(pools).astype(float),
        "pool_off": np.concatenate([[0], np.cumsum([p.size for p in pools])]).astype(np.int64),
        "gaps": np.ascontiguousarray(habit["gaps"], dtype=float),
    }


def _categorical(p: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """One draw per row of the probabilities `p`."""
    cum = p.cumsum(axis=1)
    cum[:, -1] = 1.0
    return (rng.random(len(p))[:, None] >= cum).sum(axis=1)


def generate(habit: dict, n: int, rng: np.random.Generator, *, words, start_ms=None, after_state=None, seen=None,
             place_values=None, max_ms: float = MAX_MS) -> pd.DataFrame:
    """`n` visit sequences, from `start_ms` (default 0) until `max_ms`: value-blind, or, given
    `place_values` (n x 4, the value of the answer at top, left, right, bottom) and a habit fitted
    with values, value-conditioned. Each look's length is stretched to the text at its place,
    `words` (n x 5: the question, top, left, right, bottom), by `look_scale`.

    A sequence opens with the habit's first visit at `start_ms`; or, where `after_state` is given
    (>= 0), with the place that follows `after_state`, after a gap -- the continuation of a
    replayed trial, with `seen` (n x 4, top/left/right/bottom) the answer places already seen.
    One row per visit: `seq` (0 .. n-1), `state`, `start`, `end` (ms)."""
    valued = place_values is not None
    if valued:
        pv = np.asarray(place_values, float)
        lev_idx = np.searchsorted(habit["levels"], pv)
        assert (lev_idx < len(habit["levels"])).all() and np.array_equal(habit["levels"][lev_idx], pv), (
            "a value the habit was not fitted with")
    scale = look_scale(habit, words)
    assert len(scale) == n, "words must have one row per sequence"
    t = np.zeros(n) if start_ms is None else np.asarray(start_ms, float).copy()
    seen = np.zeros((n, 4), bool) if seen is None else np.asarray(seen, bool).copy()
    seen_q = np.zeros(n, bool)
    after = np.full(n, -1) if after_state is None else np.asarray(after_state, int)
    state = np.empty(n, int)
    fresh = after < 0
    state[fresh] = _categorical(np.tile(habit["first"], (fresh.sum(), 1)), rng)
    cont = ~fresh
    if cont.any():
        state[cont] = _categorical(habit["trans"][after[cont], seen[cont].sum(axis=1)], rng)
        t[cont] += rng.choice(habit["gaps"], cont.sum())
        seen_q[cont] = True  # a continued trial has read the question already

    out = []
    active = np.flatnonzero(t < max_ms)
    while active.size:
        s = state[active]
        answer = s != QUESTION
        is_ret = np.where(answer, seen[active, np.maximum(s - 1, 0)], seen_q[active])
        dur = np.empty(active.size)
        for st in range(5):
            if valued and st != QUESTION:
                continue
            for ret in (False, True):
                m = (s == st) & (is_ret == ret)
                if m.any():
                    pool = habit["durations"].get((st, ret))
                    assert pool is not None and pool.size, f"no real visits to draw from for {STATES[st]}, return={ret}"
                    dur[m] = rng.choice(pool, m.sum())
        if valued:
            looked = lev_idx[active, np.maximum(s - 1, 0)]
            for li, lev in enumerate(habit["levels"]):
                for ret in (False, True):
                    m = answer & (is_ret == ret) & (looked == li)
                    if m.any():
                        pool = habit["durations_by_value"][(lev, ret)]
                        assert pool.size, f"no real visits to draw from for value {lev}, return={ret}"
                        dur[m] = rng.choice(pool, m.sum())
        dur *= scale[active, s, is_ret.astype(int)]
        start = t[active]
        out.append(np.column_stack([active, s, start, start + dur]))
        seen[active[answer], s[answer] - 1] = True
        seen_q[active[~answer]] = True
        t[active] = start + dur + rng.choice(habit["gaps"], active.size)
        n_seen = seen[active].sum(axis=1)
        p = habit["trans"][s, n_seen]
        if valued:
            w = np.ones_like(p)
            w[:, 1:] = np.exp(habit["log_weights"][(n_seen == 4).astype(int)[:, None], lev_idx[active]])
            p = p * w
            p = p / p.sum(axis=1, keepdims=True)
        state[active] = _categorical(p, rng)
        active = active[t[active] < max_ms]
    arr = np.concatenate(out)
    vis = pd.DataFrame({"seq": arr[:, 0].astype(int), "state": arr[:, 1].astype(int), "start": arr[:, 2], "end": arr[:, 3]})
    return vis.sort_values(["seq", "start"], kind="stable").reset_index(drop=True)


def replay(visits: pd.DataFrame, trials: pd.DataFrame, habit: dict, rng: np.random.Generator, *, words,
           cut_ms: float = 0.0, max_ms: float = MAX_MS) -> pd.DataFrame:
    """Each trial of `trials` (usable, in order; `seq` is its position) replayed: its own visits
    up to `cut_ms` before its press, the visit under way there cut, then the habit, its looks
    stretched to the text at each place (`words`, n x 5, as `generate` takes it)."""
    tr = usable(trials).reset_index(drop=True)
    seq = tr[KEYS].assign(seq=np.arange(len(tr)), stop=tr["decision_ms"] - cut_ms)
    v = visits.merge(seq, on=KEYS)
    v = v[v["start"] < v["stop"]].copy()
    v["end"] = np.minimum(v["end"], v["stop"])
    real = v[["seq", "state", "start", "end"]]

    last = v.sort_values(["seq", "start"]).groupby("seq")["state"].last()
    after = np.full(len(tr), -1)
    after[last.index] = last.to_numpy()
    seen = np.zeros((len(tr), 4), bool)
    ans = v[v["state"] != QUESTION]
    seen[ans["seq"].to_numpy(), ans["state"].to_numpy() - 1] = True
    start = np.where(after >= 0, np.maximum(seq["stop"].to_numpy(float), 0.0), 0.0)
    cont = generate(habit, len(tr), rng, words=words, start_ms=start, after_state=after, seen=seen, max_ms=max_ms)
    vis = pd.concat([real, cont], ignore_index=True)
    return vis.sort_values(["seq", "start"], kind="stable").reset_index(drop=True)


def letter_of_place(trials: pd.DataFrame, layout: pd.DataFrame) -> np.ndarray:
    """For each trial of `trials` (usable, in order), the letter (0-3 for A-D) at each answer
    place (top, left, right, bottom): n x 4."""
    tr = usable(trials).reset_index(drop=True)[KEYS].assign(seq=lambda d: np.arange(len(d)))
    lay = layout.merge(tr, on=KEYS)
    assert len(lay) == 4 * len(tr), "a trial without its four answer places"
    out = np.empty((len(tr), 4), int)
    out[lay["seq"].to_numpy(), lay["position"].map({p: i - 1 for i, p in enumerate(STATES)}).to_numpy()] = (
        lay["label"].map({l: i for i, l in enumerate(LABELS)}).to_numpy()
    )
    return out


def place_words(trials: pd.DataFrame, layout: pd.DataFrame) -> np.ndarray:
    """For each trial of `trials` (usable, in order), how many words the question and the answers
    at top, left, right and bottom have: n x 5, in the order of `STATES`."""
    tr = usable(trials).reset_index(drop=True)[KEYS].assign(seq=lambda d: np.arange(len(d)))
    lay = layout.merge(tr, on=KEYS)
    assert len(lay) == 4 * len(tr), "a trial without its four answer places"
    out = np.zeros((len(tr), 5))
    out[lay["seq"].to_numpy(), lay["position"].map({p: i for i, p in enumerate(STATES)}).to_numpy()] = (
        lay["words"].to_numpy())
    q = lay.drop_duplicates("seq")
    out[q["seq"].to_numpy(), QUESTION] = q["question_words"].to_numpy()
    assert (out > 0).all(), "a place with no word count"
    return out
