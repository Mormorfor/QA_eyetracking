"""The feature sets, and every model scored on the same folds and trials as the paper's.

Each model is cross-validated by the paper's own comparison
(`analyses/correctness_prediction/comparison.py::run_model_comparison`): the ten folds, the
three kinds of held-out trial, balanced accuracy. Only Study 1 is scored, on the validation
half of the held-out trials; Study 2 has no validation half (`docs/conventions.md`). Pairs of
models are tested by the paper's pair test (`model_pairs.py`), which resamples participants.

**The feature sets.**

* `flagship` -- the paper's fourteen features (`configs/feature_sets/extended_selection`).
* `all` -- every feature of `get_full_feature_cols`, less the opening-scan features (they are
  worked out from all of a person's trials, held-out ones included: `pitfalls.md` §3), plus
  the flagship's features that list leaves out. 197 features on Study 1.
* For the answer-choice model, which can use only measures that differ between the four
  answers (`answer_choice.py`): `flagship_answers`, each answer's own version of the
  flagship's answer features (dwell share, skipping, visits, fixations, pupil, whether the
  last look before confirming was on it, its position and length), and `all_answers`, every
  measure the trial table has for all four answers.
"""

from __future__ import annotations

from typing import Callable, Dict, List, Mapping, Sequence, Tuple

import pandas as pd

from src.config import columns as Con
from src.modeling.feature_sets import get_full_feature_cols, load_feature_sets
from src.analyses.correctness_prediction.comparison import PERSON_LEVEL_COLS, run_model_comparison
from src.analyses.correctness_prediction.model_pairs import model_pairs
from src.explorations.correctness_models.answer_choice import ANSWERS, per_answer_cols

# The measures behind the flagship's answer features, as each answer's own column prefix.
# Its question features, `has_xyx` and the number of presses describe the whole trial, so the
# answer-choice model cannot use them. Position comes as three 0/1 columns, against the top.
FLAGSHIP_ANSWER_MEASURES = [
    "area_dwell_proportion__", "skip_rate__", "num_label_visits__", "mean_fixations_count__",
    "mean_max_fix_pupil_size_z__", "last_before_confirm_",
    "at_left__", "at_right__", "at_bottom__", "n_words__",
]


def feature_sets(trial_df: pd.DataFrame) -> Dict[str, List[str]]:
    """The trial-level sets: `flagship` and `all` (see the module docstring)."""
    flagship = load_feature_sets()["extended_selection"]
    full = get_full_feature_cols(trial_df)
    everything = [c for c in full if c not in PERSON_LEVEL_COLS] + [c for c in flagship if c not in full]
    return {"flagship": flagship, "all": everything}


def answer_feature_sets(trial_df: pd.DataFrame) -> Dict[str, List[str]]:
    """The answer-choice model's sets: `flagship_answers` and `all_answers`."""
    return {
        "flagship_answers": [f"{m}answer_{a}" for m in FLAGSHIP_ANSWER_MEASURES for a in ANSWERS],
        "all_answers": per_answer_cols(trial_df),
    }


def with_chosen_answer(trial_df: pd.DataFrame, word_df: pd.DataFrame) -> pd.DataFrame:
    """`trial_df` with the kind of the chosen answer (`selected_answer_label`) joined from the
    word-level table, which the answer-choice model needs to fit. Every trial must get one."""
    keys = [Con.PARTICIPANT_ID, Con.TRIAL_ID]
    chosen = word_df[keys + [Con.SELECTED_ANSWER_LABEL_COLUMN]].drop_duplicates()
    assert not chosen.duplicated(keys).any(), "a trial with more than one chosen answer"
    out = trial_df.merge(chosen, on=keys, how="left", validate="one_to_one")
    assert out[Con.SELECTED_ANSWER_LABEL_COLUMN].notna().all(), "trials with no chosen answer"
    return out


def compare_models(
    word_df: pd.DataFrame,
    trial_df: pd.DataFrame,
    models: Mapping[str, Tuple[Callable[[], object], Mapping[str, Sequence[str]]]],
) -> Dict[str, pd.DataFrame]:
    """Score every model on Study 1's validation half, and put them in one comparison.

    `models` maps a kind of model to its builder and the feature sets to fit it on, e.g.
    `{"tree": (TrialLevelTreeModel, {"flagship": [...]})}`. Each is run through
    `run_model_comparison`, and a model in the result is named "<feature set> | <kind>".
    Returns the same three tables (`scores`, `folds`, `predictions`), ready for
    `plot_model_comparison` and `model_pairs`.
    """
    runs = {
        kind: run_model_comparison(
            word_df, sets, trial_df=trial_df, model_builder=builder,
            score_knowqa=False, eval_split="val", verbose=False,
        )
        for kind, (builder, sets) in models.items()
    }
    return {
        part: pd.concat(
            [run[part].assign(model=run[part]["model"] + f" | {kind}") for kind, run in runs.items()],
            ignore_index=True,
        )
        for part in ("scores", "folds", "predictions")
    }


def pair_table(comparison: Mapping[str, pd.DataFrame], pairs: Sequence[Tuple[str, str]]) -> pd.DataFrame:
    """Each pair of models tested on its own (`model_pairs`), stacked into one table.

    The p-values are not corrected for the number of pairs.
    """
    return pd.concat(
        [model_pairs(comparison, dataset="l1", models=list(pair)) for pair in pairs],
        ignore_index=True,
    )
