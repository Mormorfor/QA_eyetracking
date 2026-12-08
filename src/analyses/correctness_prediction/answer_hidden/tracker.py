"""How far the answer-hidden model gets on what only an eye tracker can measure.

Some of the features need no eye tracker at all. Without one, a study still logs the
presses and when they happened, and knows the text on screen, which gives:

* `total_answering_RT` and `total_answering_RT_normalized` -- from the answers appearing
  to the confirming press, and that per word on screen;
* `ANSWER_PRESS_NUMBER` -- how many times an answer was selected;
* `select_to_confirm_ms` -- from the last selection press to the confirming press.

Of the features that do need one, some measure **how long** the eyes stayed
(`GAZE_TIME_PREFIXES`): the reading times (`RT_*`, `TFD_*`, `TimeSinceOffset_*`), dwell time
and dwell share, the first-fixation duration, and the time from first looking at the chosen
answer to selecting it. Most of the rest measure **where and in what order** the eyes went:
visits, back-and-forth, fixation counts, skip rate, the last look before a press. Pupil size
is neither, and is counted with the second kind.

`tracker_feature_sets` splits the chosen set (`deliberation.CHOSEN_GROUPS`) and a wider
eye-tracker set along those lines, so the scores show what each kind adds.

`added_value_test` asks whether a difference between two of the sets is real: both models'
held-out predictions on the same trials, participants resampled with the same draws for
both, as in `discrimination.discrimination_table`.

`vs_timing_results` and `plot_vs_timing` put the chosen set, under each naming, beside the
answering time per word alone and the four no-tracker features, with the paper's pair test
(`model_pairs.py`) for the stars.

Throughout, Study 1 is scored on the validation half of each fold's held-out trials only
(`run.EVAL_SPLIT`).
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import columns as Con
from src.lib.plotting.output import save_output
from src.modeling.models.logreg_model import TrialLevelLogRegModel
from src.modeling.provenance import MODEL_FAMILY_COL, model_folder
from src.analyses.correctness_prediction.comparison import POOLED, run_model_comparison
from src.analyses.correctness_prediction.model_pairs import model_pairs
from src.analyses.correctness_prediction.answer_hidden.cache import cached, table_digest
from src.analyses.correctness_prediction.answer_hidden.deliberation import (
    DELIBERATION_GROUPS,
    base_cols,
    chosen_cols,
    plot_search_heatmap,
    run_deliberation_search,
)
from src.analyses.correctness_prediction.answer_hidden.discrimination import auc
from src.analyses.correctness_prediction.answer_hidden.run import (
    ANALYSIS, CONFUSION_TESTS, EVAL_SPLIT, l1_trial_ids, load_tables, model_key, predictions_for,
    study1_split,
)
from src.analyses.correctness_prediction.answer_hidden.selected_features import SEQUENCE_FEATURES
from src.analyses.correctness_prediction.answer_hidden.table import NAMINGS, SEP, hide_answers

# Measurable without an eye tracker (see the module docstring).
NO_TRACKER_COLS: List[str] = [
    Con.TOTAL_ANSWERING_RT,
    Con.TOTAL_ANSWERING_RT_NORMALIZED,
    Con.NUM_OF_SELECTS,
    "select_to_confirm_ms",
]

# Column name starts that measure how long the eyes stayed somewhere.
GAZE_TIME_PREFIXES = (
    *Con.RT_TFD_METRICS,
    Con.MEAN_DWELL_TIME,
    Con.AREA_DWELL_PROPORTION,
    Con.MEAN_FIRST_FIXATION_DURATION,
    "first_look_to_select_ms",
)


def is_gaze_time(col: str) -> bool:
    """True if `col` measures how long the eyes stayed somewhere."""
    return col.startswith(GAZE_TIME_PREFIXES)


def needs_tracker(col: str) -> bool:
    """True unless `col` is one of `NO_TRACKER_COLS`. Meant for the columns of
    `tracker_feature_sets`: a layout feature (where an answer sat, how long it was) needs no
    eye tracker either, but none is in those sets."""
    return col not in NO_TRACKER_COLS


def _gaze_wide() -> List[str]:
    """The base, back-and-forth, visits and the order features of the chosen answer: a
    wider set, before anything is taken out of it."""
    groups = [base_cols(), DELIBERATION_GROUPS["back_and_forth"], DELIBERATION_GROUPS["visits"], SEQUENCE_FEATURES]
    return list(dict.fromkeys(c for g in groups for c in g))


def _without(cols: Sequence[str], *, tracker_free: bool, gaze_time: bool) -> List[str]:
    """`cols` with the features that need no eye tracker and / or the gaze times taken out."""
    return [
        c for c in cols
        if not (tracker_free and not needs_tracker(c)) and not (gaze_time and is_gaze_time(c))
    ]


def tracker_feature_sets() -> Dict[str, List[str]]:
    """The sets compared, in the order shown:

    * `no_tracker_time` -- the answering time per word alone;
    * `no_tracker` -- everything measurable without an eye tracker (`NO_TRACKER_COLS`);
    * `chosen` -- the chosen set;
    * `chosen_tracker_only` -- the chosen set without what needs no eye tracker;
    * `chosen_no_time` -- the chosen set with neither that nor the gaze times;
    * `gaze_wide_tracker_only`, `gaze_wide_no_time` -- the same two cuts of a wider set
      (the base, back-and-forth, visits, and the order features of the chosen answer);
    * `gaze_wide_no_time+no_tracker` -- the wider no-time set with the no-tracker
      features added back, to show what the eye tracker adds to them.
    """
    chosen, wide = chosen_cols(), _gaze_wide()
    gaze_no_time = _without(wide, tracker_free=True, gaze_time=True)
    return {
        "no_tracker_time": [Con.TOTAL_ANSWERING_RT_NORMALIZED],
        "no_tracker": list(NO_TRACKER_COLS),
        "chosen": chosen,
        "chosen_tracker_only": _without(chosen, tracker_free=True, gaze_time=False),
        "chosen_no_time": _without(chosen, tracker_free=True, gaze_time=True),
        "gaze_wide_tracker_only": _without(wide, tracker_free=True, gaze_time=False),
        "gaze_wide_no_time": gaze_no_time,
        "gaze_wide_no_time+no_tracker": [*gaze_no_time, *NO_TRACKER_COLS],
    }


# The differences tested, each (the set with fewer features, the one with more), with what
# it asks. The first and last pairs are nested; the chosen set holds only one of the four
# no-tracker features, the answering time per word.
ADDED_VALUE_PAIRS: Dict[Tuple[str, str], str] = {
    ("no_tracker", "gaze_wide_no_time+no_tracker"): "gaze (no time) added to the no-tracker features",
    ("no_tracker", "chosen"): "the chosen set against the no-tracker features",
    ("gaze_wide_no_time", "gaze_wide_no_time+no_tracker"): "the no-tracker features added to gaze (no time)",
}


def tracker_predictions(
    tables: Dict[str, pd.DataFrame],
    pairs: Sequence[Tuple[str, str]] = tuple(ADDED_VALUE_PAIRS),
    *,
    verbose: bool = True,
    rerun: bool = False,
) -> pd.DataFrame:
    """The trial-by-trial predictions of every set in `pairs` (`run.predictions_for`):
    Study 1's held-out ones from the comparison's cross-validation, Study 2's from one fit
    on all of Study 1. Saved and read back while the sets, model, tables and which Study 1
    trials are scored (`run.study1_split`) are the same."""
    all_sets = tracker_feature_sets()
    sets = {m: all_sets[m] for m in dict.fromkeys(m for pair in pairs for m in pair)}
    hidden = ("l1_hidden", "knowqa_hidden")
    inputs = {
        "sets": sets,
        "model": model_key(TrialLevelLogRegModel),
        "tables": {k: table_digest(tables[k]) for k in hidden},
        **study1_split(),
    }
    return cached(
        "tracker_predictions", inputs,
        lambda: predictions_for(sets, *(tables[k] for k in hidden)),
        rerun=rerun, verbose=verbose,
    )


def _balanced_accuracy(y: np.ndarray, y_pred: np.ndarray) -> float:
    return 0.5 * ((y_pred[y == 1] == 1).mean() + (y_pred[y == 0] == 0).mean())


def _paired(rows: pd.DataFrame, models: Sequence[str]) -> pd.DataFrame:
    """One row per prediction, a column per model and measure: the models side by side on
    the same trials. Stops unless every model predicted exactly the same rows with the same
    outcome, since the test pairs them."""
    keys = ["fold", Con.PARTICIPANT_ID, Con.TRIAL_ID]
    rows = rows[rows["model"].isin(models)].astype({"model": str, Con.PARTICIPANT_ID: str, Con.TRIAL_ID: str})
    # Study 2 has no folds; one placeholder keeps the key whole.
    rows = rows.assign(fold=rows["fold"].fillna(-1))
    assert not rows.duplicated([*keys, "model"]).any(), "a model predicted a row twice"
    wide = rows.pivot(index=keys, columns="model", values=["y_true", "y_pred", "y_prob"])
    assert not wide.isna().any().any(), "the models did not all predict the same rows"
    y = wide["y_true"][models[0]]
    for m in models[1:]:
        assert (wide["y_true"][m] == y).all(), f"{m}: outcomes differ from {models[0]}'s"
    return wide


def added_value_test(
    preds: pd.DataFrame,
    pairs: Sequence[Tuple[str, str]] = tuple(ADDED_VALUE_PAIRS),
    *,
    n_boot: int = 2000,
    ci: float = 0.95,
    seed: int = 0,
    verbose: bool = True,
    rerun: bool = False,
) -> pd.DataFrame:
    """For each pair (smaller set, larger set) and each test of `run.CONFUSION_TESTS`: the
    AUC and the balanced accuracy of both models on the same held-out predictions, the
    larger minus the smaller, and its interval and two-sided p from resampling
    participants. Every model of a test is resampled with the same draws, so each
    difference is paired. The p-value is twice the smaller share of resampled differences
    on either side of zero, and cannot go below 1 / the number of resamples.

    On Study 1 only the validation half of each fold's held-out trials is scored
    (`run.EVAL_SPLIT`), so each trial appears once per test. The scores here are computed on
    the ten folds' predictions together, so they differ slightly from the comparison's,
    which averages the folds' scores. The resampling covers which people were tested, not
    which were trained on. The p-values are not corrected for the 42 in the table (three
    pairs, seven tests, two measures). Saved and read back while the predictions and the
    settings are the same.
    """
    models = list(dict.fromkeys(m for pair in pairs for m in pair))

    def compute():
        lo_q, hi_q = 100 * (1 - ci) / 2, 100 * (1 + ci) / 2
        out = []
        for dataset, tests in CONFUSION_TESTS.items():
            for test in tests:
                rows = preds[preds["dataset"] == dataset]
                if test != POOLED:
                    rows = rows[rows["test"] == test]
                wide = _paired(rows, models)
                y = wide["y_true"][models[0]].to_numpy(int)
                prob = {m: wide["y_prob"][m].to_numpy(float) for m in models}
                pred = {m: wide["y_pred"][m].to_numpy(int) for m in models}
                person = wide.index.get_level_values(Con.PARTICIPANT_ID)
                blocks = list(pd.Series(np.arange(len(wide))).groupby(np.asarray(person)).indices.values())
                draws = np.random.default_rng(seed).integers(0, len(blocks), size=(n_boot, len(blocks)))

                boots = {m: [] for m in models}
                for draw in draws:
                    idx = np.concatenate([blocks[i] for i in draw])
                    yy = y[idx]
                    if yy.min() == yy.max():
                        continue
                    for m in models:
                        boots[m].append((auc(yy, prob[m][idx]), _balanced_accuracy(yy, pred[m][idx])))
                boots = {m: np.array(b) for m, b in boots.items()}

                for small, large in pairs:
                    row = {
                        "dataset": dataset, "test": test, "smaller": small, "larger": large,
                        "question": ADDED_VALUE_PAIRS.get((small, large), ""),
                        "n": len(y), "n_wrong": int((y == 0).sum()), "n_participants": len(blocks),
                    }
                    for j, (measure, score) in enumerate((("auc", auc), ("bacc", _balanced_accuracy))):
                        values = prob if measure == "auc" else pred
                        a, b = score(y, values[small]), score(y, values[large])
                        d = boots[large][:, j] - boots[small][:, j]
                        row |= {
                            f"{measure}_smaller": a, f"{measure}_larger": b, f"{measure}_diff": b - a,
                            f"{measure}_diff_ci_low": np.percentile(d, lo_q),
                            f"{measure}_diff_ci_high": np.percentile(d, hi_q),
                            f"{measure}_p": float(np.clip(2 * min((d <= 0).mean(), (d >= 0).mean()), 1 / len(d), 1)),
                        }
                    row["n_boot_ok"] = len(boots[small])
                    row[MODEL_FAMILY_COL] = model_folder(rows[rows["model"].isin(models)])
                    out.append(row)
                if verbose:
                    print(f"  {dataset} / {test}: done")
        return pd.DataFrame(out).assign(n_boot=n_boot, ci=ci, seed=seed)

    inputs = {"predictions": table_digest(preds), "pairs": [list(p) for p in pairs],
              "n_boot": n_boot, "ci": ci, "seed": seed}
    return cached("tracker_added_value", inputs, compute, rerun=rerun, verbose=verbose)


# One colour and one marker per pair, so a pair is never told apart by colour alone.
PAIR_STYLE = {
    ("no_tracker", "gaze_wide_no_time+no_tracker"): ("#4C72B0", "o"),
    ("no_tracker", "chosen"): ("#DD8452", "s"),
    ("gaze_wide_no_time", "gaze_wide_no_time+no_tracker"): ("#55A868", "D"),
}

TEST_LABELS = {
    ("l1", "new_item"): "Study 1: new paragraphs",
    ("l1", "new_subject"): "Study 1: new people",
    ("l1", "both"): "Study 1: both new",
    ("knowqa", "no knowledge"): "Study 2: no knowledge",
    ("knowqa", "partial knowledge"): "Study 2: partial",
    ("knowqa", "full knowledge"): "Study 2: full",
    ("knowqa", POOLED): "Study 2: all",
}


def plot_added_value(
    table: pd.DataFrame,
    *,
    save: Optional[bool] = None,
    close: Optional[bool] = None,
):
    """The differences of `added_value_test`: the AUC difference and the balanced-accuracy
    difference, with their 95% intervals, a row per test and a mark per pair; right of the
    dashed line, the set with more features does better. Saved with the table. Returns the
    figure."""
    tests = list(dict.fromkeys(zip(table["dataset"], table["test"])))
    pairs = list(dict.fromkeys(zip(table["smaller"], table["larger"])))
    offsets = np.linspace(-0.25, 0.25, len(pairs))
    fig, axes = plt.subplots(1, 2, figsize=(12, 0.62 * len(tests) + 1.6), sharey=True, layout="constrained")
    for ax, (measure, title) in zip(axes, (("auc", "AUC"), ("bacc", "Balanced accuracy"))):
        for (small, large), off in zip(pairs, offsets):
            colour, marker = PAIR_STYLE[(small, large)]
            sub = table[(table["smaller"] == small) & (table["larger"] == large)]
            for _, r in sub.iterrows():
                y = tests.index((r["dataset"], r["test"])) + off
                ax.errorbar(
                    r[f"{measure}_diff"], y,
                    xerr=[[r[f"{measure}_diff"] - r[f"{measure}_diff_ci_low"]],
                          [r[f"{measure}_diff_ci_high"] - r[f"{measure}_diff"]]],
                    fmt=marker, color=colour, ms=6, elinewidth=1.5, capsize=0,
                )
        ax.axvline(0, color="#555555", lw=1, ls="--")
        # Study 1 and Study 2 apart.
        n_l1 = sum(ds == "l1" for ds, _ in tests)
        ax.axhline(n_l1 - 0.5, color="#BBBBBB", lw=1)
        ax.set_xlabel(f"{title}: set with more features minus set with fewer")
        ax.set_title(f"{title} difference, 95% interval")
        ax.grid(axis="x", color="#E5E5E5", lw=0.8)
        ax.set_axisbelow(True)
    axes[0].set_yticks(range(len(tests)))
    axes[0].set_yticklabels([TEST_LABELS.get(t, f"{t[0]}: {t[1]}") for t in tests])
    axes[0].invert_yaxis()
    handles = [
        plt.Line2D([], [], color=PAIR_STYLE[p][0], marker=PAIR_STYLE[p][1], ls="", ms=6,
                   label=ADDED_VALUE_PAIRS.get(p, f"{p[1]} vs {p[0]}"))
        for p in pairs
    ]
    fig.legend(handles=handles, loc="outside lower center", ncol=len(handles), frameon=False, fontsize=9)
    fig.suptitle("Eye-tracking features against what needs no eye tracker: answer-hidden models, "
                 "paired by trial", fontsize=11)
    save_output(
        fig, analysis=ANALYSIS, plot="tracker_added_value", tables={"differences": table},
        save=save, close=close, subdir=model_folder(table),
    )
    return fig


# ---------------------------------------------------------------------------
# Eye tracking against the answering time, under each naming
# ---------------------------------------------------------------------------

# The chosen set (`deliberation.CHOSEN_GROUPS`) as the paper's table names it: the correct
# answer and the wrong ones where the selected version has the chosen answer and the
# others. `hide_answers` turns it into each naming; its selected version is the chosen set
# itself (checked in `vs_timing_sets`).
CHOSEN_KNOWN: List[str] = [
    "longest_alt_answer_run", "has_xyx", "has_xyxy", "seq_len",
    f"{Con.NUM_LABEL_VISITS}{SEP}{Con.CORRECT_SUFFIX}",
    f"{Con.NUM_LABEL_VISITS}{SEP}{Con.WRONG_MEAN_SUFFIX}",
    f"{Con.NUM_LABEL_VISITS}{SEP}{Con.QUESTION_AREA}",
    Con.TOTAL_ANSWERING_RT_NORMALIZED,
    f"{Con.RT_NORMALIZED}_{Con.CORRECT_SUFFIX}",
    f"{Con.RT_NORMALIZED}_{Con.WRONG_MEAN_SUFFIX}",
    f"{Con.TIME_SINCE_OFFSET_NORMALIZED}_{Con.CORRECT_SUFFIX}",
    f"{Con.TIME_SINCE_OFFSET_NORMALIZED}_{Con.WRONG_MEAN_SUFFIX}",
]

# The three bars of each figure, left to right; the last is the chosen set under the
# figure's naming.
VS_TIMING_BASELINES = ("no_tracker_time", "no_tracker")
VS_TIMING_LABELS = {
    "no_tracker_time": "response time per word only",
    "no_tracker": "no eye tracker: time and presses",
    "chosen": "eye tracking, answer hidden",
}
VS_TIMING_COLOURS = {"no_tracker_time": "#D3DCE0", "no_tracker": "#9AA7AF", "chosen": "#1497B4"}
STAR_COLOUR = "#B8560F"

# The tests shown: Study 1's new participants reading new paragraphs, and each Study 2 regime.
VS_TIMING_TESTS = [
    ("l1", "both"),
    ("knowqa", "no knowledge"),
    ("knowqa", "partial knowledge"),
    ("knowqa", "full knowledge"),
]
VS_TIMING_TEST_LABELS = {
    ("l1", "both"): "Study 1\nboth new",
    ("knowqa", "no knowledge"): "Study 2\nno knowledge",
    ("knowqa", "partial knowledge"): "Study 2\npartial",
    ("knowqa", "full knowledge"): "Study 2\nfull",
}
NAMING_TITLES = {
    "position": "answers named by where they sat on screen",
    "selected": "the chosen answer against the others",
    "spread": "highest, average and lowest over the four answers",
}


def vs_timing_sets() -> Dict[str, List[str]]:
    """The models of `vs_timing_results`: the answering time per word alone
    (`no_tracker_time`), the four no-tracker features (`no_tracker`), and the chosen set
    under each naming (`chosen_position`, `chosen_selected`, `chosen_spread`)."""
    chosen = {by: hide_answers(CHOSEN_KNOWN, by=by) for by in NAMINGS}
    assert chosen["selected"] == chosen_cols(), (
        "CHOSEN_KNOWN no longer gives the chosen set under the selected naming: "
        f"{chosen['selected']} against {chosen_cols()}"
    )
    return {
        "no_tracker_time": [Con.TOTAL_ANSWERING_RT_NORMALIZED],
        "no_tracker": list(NO_TRACKER_COLS),
        **{f"chosen_{by}": cols for by, cols in chosen.items()},
    }


def vs_timing_results(
    tables: Dict[str, pd.DataFrame],
    *,
    n_boot: int = 10000,
    seed: int = 0,
    verbose: bool = True,
    rerun: bool = False,
) -> Dict[str, pd.DataFrame]:
    """The paper's comparison (`run_model_comparison`) of `vs_timing_sets` on the
    answer-hidden tables, and the paper's pair test (`model_pairs`) for each naming.

    Study 1 is scored on the validation half of each fold's held-out trials only; Study 2
    on every trial, from one fit on all of Study 1. The pair test compares the answering
    time per word, the no-tracker features and the chosen set of one naming, three pairs
    per test, on the same trials, resampling whole participants (`model_pairs.py`).

    Returns `scores`, one row per dataset, test and model, and `pairs`, one row per
    naming, dataset, test and pair, with the naming in `answers`. Saved and read back while
    the sets, the model, the tables and the test's settings are the same.
    """
    sets = vs_timing_sets()

    def compute():
        comparison = run_model_comparison(
            l1_trial_ids(), sets, trial_df=tables["l1_hidden"], knowqa_df=tables["knowqa_hidden"],
            model_builder=TrialLevelLogRegModel, eval_split=EVAL_SPLIT, verbose=verbose,
        )
        pairs = pd.concat([
            model_pairs(comparison, dataset=ds, models=[*VS_TIMING_BASELINES, f"chosen_{by}"],
                        n_boot=n_boot, seed=seed).assign(answers=by)
            for by in NAMINGS
            for ds in ("l1", "knowqa")
        ], ignore_index=True)
        return {"scores": comparison["scores"], "pairs": pairs}

    inputs = {
        "sets": sets,
        "model": model_key(TrialLevelLogRegModel),
        "tables": {k: table_digest(tables[k]) for k in ("l1_hidden", "knowqa_hidden")},
        **study1_split(),
        "n_boot": n_boot,
        "seed": seed,
    }
    return cached("vs_timing", inputs, compute, rerun=rerun, verbose=verbose)


def plot_vs_timing(
    results: Dict[str, pd.DataFrame],
    *,
    answers: str,
    alpha: float = 0.05,
    save: Optional[bool] = None,
    close: Optional[bool] = None,
):
    """Balanced accuracy of the answering time per word alone, the no-tracker features and
    the chosen set under naming `answers`, on each test of `VS_TIMING_TESTS`.

    A star over a grey bar means the chosen set scored higher than that bar, with p below
    `alpha` in the pair test of `vs_timing_results`. The p is not corrected for the other
    pairs; the saved table has the Holm-corrected one too. Saved with the scores and the
    pair tests it shows. Returns the figure."""
    models = [*VS_TIMING_BASELINES, f"chosen_{answers}"]
    scores, pairs = results["scores"], results["pairs"]
    pairs = pairs[pairs["answers"] == answers]

    fig, ax = plt.subplots(figsize=(11, 5.4), layout="constrained")
    width = 0.27
    shown_scores, shown_pairs = [], []
    for i, (ds, test) in enumerate(VS_TIMING_TESTS):
        for k, model in enumerate(models):
            row = scores[(scores["dataset"] == ds) & (scores["test"] == test) & (scores["model"] == model)]
            assert len(row) == 1, f"{ds} {test} {model}: {len(row)} score rows"
            value = row["balanced_accuracy"].iloc[0]
            x = i + (k - 1) * (width + 0.01)
            key = model if model in VS_TIMING_BASELINES else "chosen"
            ax.bar(x, value, width, color=VS_TIMING_COLOURS[key], label=VS_TIMING_LABELS[key] if i == 0 else None)
            ax.text(x, value + 0.005, f"{value:.2f}", ha="center", va="bottom", fontsize=12,
                    fontweight="bold", color="#1C2B33")
            shown_scores.append(row)
            if model in VS_TIMING_BASELINES:
                pair = pairs[(pairs["dataset"] == ds) & (pairs["test"] == test)
                             & (pairs["model_a"] == model) & (pairs["model_b"] == models[-1])]
                assert len(pair) == 1, f"{ds} {test} {model}: {len(pair)} pair rows"
                shown_pairs.append(pair)
                # `difference` is the baseline minus the chosen set.
                if pair["difference"].iloc[0] < 0 and pair["p"].iloc[0] < alpha:
                    ax.text(x, value + 0.028, "*", ha="center", va="bottom", fontsize=22,
                            fontweight="bold", color=STAR_COLOUR)
    shown_scores = pd.concat(shown_scores, ignore_index=True)

    ax.set_xticks(range(len(VS_TIMING_TESTS)))
    ax.set_xticklabels([VS_TIMING_TEST_LABELS[t] for t in VS_TIMING_TESTS], fontsize=13)
    ax.set_ylim(0.5, max(0.8, shown_scores["balanced_accuracy"].max() + 0.07))
    ax.set_yticks([0.5, 0.6, 0.7, 0.8])
    ax.set_ylabel("balanced accuracy", fontsize=13)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, fontsize=12)
    ax.set_title(f"{answers}: {NAMING_TITLES[answers]}", fontsize=13, pad=34)
    fig.text(
        0.5, -0.04,
        f"* eye tracking higher, p < {alpha} (paired, resampling participants; not corrected)"
        " · Study 1: validation half of the held-out trials · no eye tracker = answering time,"
        " presses, select-to-confirm time",
        ha="center", fontsize=9.5, color="#5B6B73",
    )
    save_output(
        fig, analysis=ANALYSIS, plot="vs_timing",
        tables={"scores": shown_scores, "pairs": pd.concat(shown_pairs, ignore_index=True)},
        save=save, close=close, subdir=model_folder(shown_scores), answers=answers,
    )
    return fig


def main(save: bool = True, verbose: bool = True, rerun: bool = False) -> Dict[str, pd.DataFrame]:
    """The sets of `tracker_feature_sets`, scored and saved as a heatmap with its scores;
    the paired test of `ADDED_VALUE_PAIRS`, saved as a figure with its table; and the
    figure of `plot_vs_timing` for each naming. Returns the comparison and the tests."""
    tables = load_tables(verbose=verbose)
    sets = tracker_feature_sets()
    search = run_deliberation_search(tables, sets, verbose=verbose, rerun=rerun)
    plot_search_heatmap(search["scores"], search="tracker", order=list(sets), save=save, close=True)
    preds = tracker_predictions(tables, verbose=verbose, rerun=rerun)
    test = added_value_test(preds, verbose=verbose, rerun=rerun)
    plot_added_value(test, save=save, close=True)
    vs_timing = vs_timing_results(tables, verbose=verbose, rerun=rerun)
    for by in NAMINGS:
        plot_vs_timing(vs_timing, answers=by, save=save, close=True)
    return {**search, "added_value": test, "vs_timing": vs_timing}


if __name__ == "__main__":
    main()
