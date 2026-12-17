"""One row per trial: how much of the looking time went to the chosen answer, and what else could
explain it.

**The measure** is the paper's: the time spent looking at the chosen answer, as a percentage of
the time spent looking at all four answers, from the start of the answer screen until the choice.
The choice is the last time an answer was selected before confirming. Time on the question is left
out, as the paper's screens had none.

Fixations and decision times come from `explorations/drift_diffusion/data.py`, which also counts
and prints the trials that cannot be used: no selection press, or no look at an answer before it.
"""

from __future__ import annotations

from typing import Dict, Iterator, Tuple

import numpy as np
import pandas as pd

from src.checks import assert_full_coverage
from src.config import columns as Con
from src.config.datasets import dataset
from src.explorations.drift_diffusion.data import (
    CONDITION, CONDITION_ORDER, GAZE_COLS, KEYS, LABELS, load_fixations, load_layout, load_trials, usable,
)

PID = Con.PARTICIPANT_ID
RIGHT = Con.IS_CORRECT_COLUMN  # 1 when the chosen answer is the correct one
ITEM = Con.TEXT_ID_WITH_Q_COLUMN

STUDY_NAMES = {"l1": "Study 1", "knowqa": "Study 2"}
EVERYONE = {"l1": "all participants", "knowqa": "all regimes"}
# The groups every table is computed for: the whole study first, then its parts.
GROUPS = {key: [EVERYONE[key], *CONDITION_ORDER[key]] for key in STUDY_NAMES}

# Time windows before the choice, in ms (0 is the choice): the paper's six half-seconds, and the
# trial cut in two at 1.5 seconds before the choice.
HALF_SECONDS = {f"{a / 1000:.1f} to {(a + 500) / 1000:.1f} s": (a, a + 500) for a in range(-3000, 0, 500)}
LAST_PART = "last 1.5 s"
BEFORE_LAST_PART = "before the last 1.5 s"
WINDOWS = {**HALF_SECONDS, LAST_PART: (-1500, 0), BEFORE_LAST_PART: (-np.inf, -1500)}


def groups(df: pd.DataFrame, dataset_key: str) -> Iterator[Tuple[str, pd.DataFrame]]:
    """Each group of `GROUPS` with its rows."""
    for name in GROUPS[dataset_key]:
        yield name, df if name == EVERYONE[dataset_key] else df[df[CONDITION] == name]


def _share_between(fix: pd.DataFrame, start, end) -> pd.Series:
    """Per trial, the chosen answer's percentage of the answer looking time between `start` and
    `end` (ms, one value per fixation row). Missing when no answer was looked at in between."""
    time = (np.minimum(fix["end"], end) - np.maximum(fix["start"], start)).clip(lower=0)
    t = fix[KEYS].assign(all_answers=time, chosen=time.where(fix["on_chosen"], 0)).groupby(KEYS).sum()
    return 100 * t["chosen"] / t["all_answers"].where(t["all_answers"] > 0)


def load(dataset_key: str, *, verbose: bool = True) -> Dict[str, pd.DataFrame]:
    """The two tables everything else uses.

    `trials`, one row per trial:

    * `share` -- the measure: % of the answer looking time spent on the chosen answer, until the choice;
    * `share_to_confirm` -- the same until the confirming press, so including looks after the choice;
    * `share_correct` -- % spent on the correct answer, whether or not it was chosen;
    * `unchosen_correct`, `unchosen_wrong` -- wrong trials only: % spent on the correct answer, and
      on each of the two wrong answers not chosen (their average);
    * `decision_s`, `log_decision` -- seconds until the choice, and their natural log;
    * `length_share` -- the chosen answer's % of the words in the four answers;
    * `confidence` -- the 1-5 rating (Study 2 only).

    `windows`, one row per trial and time window: `share` inside that window, missing when no
    answer was looked at in it.
    """
    fix = load_fixations(dataset_key, verbose=verbose)
    trials = usable(load_trials(dataset_key, fix, verbose=verbose)).reset_index(drop=True)
    trials["chosen"] = trials["chosen"].str.removeprefix(Con.ANSWER_PREFIX)
    row, chosen = np.arange(len(trials)), trials["chosen"].map(LABELS.index).to_numpy()

    gaze = 100 * trials[GAZE_COLS].to_numpy()
    wrong = trials[RIGHT] == 0
    trials["share"] = gaze[row, chosen]
    trials["share_correct"] = gaze[:, 0]  # A is the correct answer
    trials["unchosen_correct"] = trials["share_correct"].where(wrong)
    trials["unchosen_wrong"] = ((100 - trials["share_correct"] - trials["share"]) / 2).where(wrong)
    trials["decision_s"] = trials["decision_ms"] / 1000
    trials["log_decision"] = np.log(trials["decision_s"])

    words = load_layout(dataset_key).pivot(index=KEYS, columns="label", values="words")[LABELS]
    words = words.loc[pd.MultiIndex.from_frame(trials[KEYS])].to_numpy(float)
    trials["length_share"] = 100 * words[row, chosen] / words.sum(axis=1)

    extra = [ITEM] + ([Con.CONFIDENCE_RATING_COLUMN] if dataset_key == "knowqa" else [])
    extra = pd.read_csv(dataset(dataset_key).trials, usecols=[*KEYS, *extra], dtype={PID: str})
    assert_full_coverage(trials, extra, KEYS, "question and confidence")
    trials = trials.merge(extra, on=KEYS, how="left").rename(columns={Con.CONFIDENCE_RATING_COLUMN: "confidence"})

    on_answers = fix[fix["area"].isin(Con.ANSWER_AREAS)].merge(trials[[*KEYS, "chosen"]], on=KEYS)
    on_answers["on_chosen"] = on_answers["area"] == Con.ANSWER_PREFIX + on_answers["chosen"]
    choice = on_answers["decision_ms"]
    to_confirm = _share_between(on_answers, 0, on_answers["confirm_ms"])
    trials = trials.merge(to_confirm.rename("share_to_confirm").reset_index(), on=KEYS, how="left")

    windows = pd.concat(
        [trials[[*KEYS, CONDITION, RIGHT]].assign(window=name).merge(
            _share_between(on_answers, choice + a, choice + b).rename("share").reset_index(), on=KEYS, how="left")
         for name, (a, b) in WINDOWS.items()],
        ignore_index=True,
    )
    keep = [*KEYS, ITEM, CONDITION, "chosen", RIGHT, "share", "share_to_confirm", "share_correct", "unchosen_correct",
            "unchosen_wrong", "decision_s", "log_decision", "length_share"]
    return {"trials": trials[keep + (["confidence"] if dataset_key == "knowqa" else [])], "windows": windows}
