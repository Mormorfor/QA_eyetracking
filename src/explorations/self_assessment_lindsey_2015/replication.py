"""The paper's analyses on Study 2's confidence ratings.

1. **Across people** (`across_people_table`): does a person who feels sure more often score higher?
   The paper correlates the share of questions a student felt sure about with their score.
2. **By ability** (`thirds_table`): people split into thirds by score, each third's share of "sure"
   answers against its share of right ones.
3. **Within people** (`sure_unsure_table`): the paper's main test. For each person, the share of
   right answers among those they were sure of, and among the others. An analysis of variance asks
   whether the two differ, and whether the difference depends on the ability third.

The paper also tests each question on its own. We cannot: each question was answered by 6 people,
2 per regime.

"Sure" is a rating of 4 or 5, above the middle of the scale. `sure_from=5` counts only 5.
"""

from __future__ import annotations

from typing import Iterator, Tuple

import numpy as np
import pandas as pd
from scipy import stats

from src.explorations.self_assessment_lindsey_2015.data import FULL, MIXED, NONE, PARTIAL, PID, RATING, REGIME, RIGHT

THIRDS = ["bottom", "middle", "top"]
SURE_FROM = 4

# The paper's own results (pages 5 to 7): the correlation across students, then the analysis of
# variance. `p_sure` for chemistry is given only as below 0.001.
PAPER = pd.DataFrame(
    [
        dict(course="physics", r_across=0.511, n_across=60, F_sure=2.096, df_error=48, p_sure="0.154", F_by_third=1.443, p_by_third=0.246),
        dict(course="chemistry", r_across=0.465, n_across=60, F_sure=17.503, df_error=57, p_sure="<0.001", F_by_third=2.275, p_by_third=0.112),
    ]
)


def groups(trials: pd.DataFrame) -> Iterator[Tuple[str, pd.DataFrame]]:
    """All trials, then each regime."""
    yield MIXED, trials
    for regime in (PARTIAL, NONE, FULL):
        yield regime, trials[trials[REGIME] == regime]


def ability_thirds(trials: pd.DataFrame) -> pd.Series:
    """Each person's third by their score over all their trials, as the paper uses the final exam.
    Six people in each. Every person has the same number of trials per regime to within four."""
    score = trials.groupby(PID)[RIGHT].mean()
    return pd.Series(np.array(THIRDS)[(score.rank(method="first").astype(int) - 1) // (len(score) // 3)], index=score.index)


def people_table(trials: pd.DataFrame, sure_from: int = SURE_FROM) -> pd.DataFrame:
    """One row per person and group of trials: share right, share sure, mean rating, and the share
    right among the sure and the unsure answers (missing when a person has none of that kind)."""
    thirds = ability_thirds(trials)
    rows = []
    for name, sub in groups(trials):
        for pid, t in sub.groupby(PID):
            sure = t[RATING] >= sure_from
            rows.append({
                "trials": name, PID: pid, "third": thirds[pid], "n": len(t), "n_wrong": int((t[RIGHT] == 0).sum()),
                "right": t[RIGHT].mean(), "sure": sure.mean(), "mean_rating": t[RATING].mean(),
                "n_sure": int(sure.sum()), "n_unsure": int((~sure).sum()),
                "right_if_sure": t.loc[sure, RIGHT].mean(), "right_if_unsure": t.loc[~sure, RIGHT].mean(),
            })
    return pd.DataFrame(rows).assign(sure_from=sure_from)


def across_people_table(people: pd.DataFrame) -> pd.DataFrame:
    """Pearson correlation over people between the share right and the share sure, and the mean
    rating, with 95% intervals."""
    rows = []
    for name, p in people.groupby("trials", sort=False):
        for measure in ("sure", "mean_rating"):
            r = stats.pearsonr(p[measure], p["right"])
            ci = r.confidence_interval()
            rows.append({"trials": name, "measure": measure, "n_people": len(p), "r": r.statistic,
                         "ci_low": ci.low, "ci_high": ci.high, "p": r.pvalue})
    return pd.DataFrame(rows)


def thirds_table(people: pd.DataFrame) -> pd.DataFrame:
    """Mean share right, share sure, and share right among sure and unsure answers, per third."""
    cols = ["right", "sure", "right_if_sure", "right_if_unsure"]
    out = people.groupby(["trials", "third"], sort=False)[cols].agg(["mean", "sem"])
    out.columns = [f"{c}_{s}" for c, s in out.columns]
    out["n_people"] = people.groupby(["trials", "third"], sort=False).size()
    return out.reset_index()


def sure_unsure_table(people: pd.DataFrame) -> pd.DataFrame:
    """The paper's analysis of variance: sure or unsure (within people) by ability third (between).

    With two values per person it comes down to each person's difference, sure minus unsure. The
    effect of being sure is whether the differences average zero; its dependence on ability is
    whether the thirds' mean differences differ. Both are tested against the spread of the
    differences inside the thirds. A person with no sure answer, or no unsure one, has no
    difference and is left out, as in the paper; `left_out` counts them.
    """
    rows = []
    for name, p in people.groupby("trials", sort=False):
        kept = p.dropna(subset=["right_if_sure", "right_if_unsure"])
        diff = kept["right_if_sure"] - kept["right_if_unsure"]
        by_third = [d.to_numpy() for _, d in diff.groupby(kept["third"])]
        k, n = len(by_third), len(diff)
        error = sum(((d - d.mean()) ** 2).sum() for d in by_third) / (n - k)
        # The unweighted mean of the thirds' means, so unequal thirds count equally.
        F_sure = np.mean([d.mean() for d in by_third]) ** 2 / (error * sum(1 / len(d) for d in by_third) / k**2)
        by_ability = stats.f_oneway(*by_third)
        t = stats.ttest_1samp(diff, 0)
        ci = t.confidence_interval()
        rows.append({
            "trials": name, "n_people": n, "left_out": len(p) - n,
            "right_if_sure": kept["right_if_sure"].mean(), "right_if_unsure": kept["right_if_unsure"].mean(),
            "difference": diff.mean(), "ci_low": ci.low, "ci_high": ci.high, "people_higher_if_sure": int((diff > 0).sum()),
            "F_sure": F_sure, "df_error": n - k, "p_sure": stats.f.sf(F_sure, 1, n - k),
            "F_by_third": by_ability.statistic, "p_by_third": by_ability.pvalue,
        })
    return pd.DataFrame(rows).assign(sure_from=people["sure_from"].iloc[0])
