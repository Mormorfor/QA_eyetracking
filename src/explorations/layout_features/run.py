"""Every feature set scored, and the tables behind the figures.

    python -m src.explorations.layout_features.run

Run from the repo root. Takes a few minutes.

Each set is scored three ways:

* **The paper's comparison** (`analyses/correctness_prediction/comparison.py`): Study 1 by its
  ten-fold cross-validation, and a model fitted on all of Study 1 scored on each Study 2
  regime. Balanced accuracy, as in the paper. On Study 2 also the AUC, which does not depend on
  a cut-off.
* **Paired by fold**, on Study 1: each fold's score with the features added minus without,
  averaged over the three kinds of held-out trial. The folds share most of their training data,
  so the p-value comes out too small; how many of the ten folds improve is the plainer guide.
* **Within Study 2**: each participant predicted by a model trained on the other participants'
  Study 2 trials. Study 2 is where the guessing biases exist, so this is the fair test of the
  guessing signs. AUC and balanced accuracy, and the change in AUC from the base set with an
  interval from resampling participants.

Two tables need no model: accuracy by each feature, per study and regime; and how much the
paper's gaze features change when the correct answer sits at the top or is long, with the
choice held fixed (right and wrong answers apart).

Every model is the paper's logistic regression (`TrialLevelLogRegModel`).
"""

from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

import src.modeling.feature_sets as FS
from src.analyses.correctness_prediction.knowledge_regimes import descriptives as D
from src.config import columns as Con
from src.explorations.answer_hidden import deliberation
from src.explorations.answer_hidden.run import compare_in_batches
from src.explorations.layout_features import data as L
from src.modeling.evaluate import AVERAGE_NOVELTY
from src.modeling.models.logreg_model import TrialLevelLogRegModel
from src.modeling.provenance import MODEL_FAMILY_COL

PID = Con.PARTICIPANT_ID
Y = Con.IS_CORRECT_COLUMN
PAPER = "select_1_plus_last_confirm"  # the paper's twelve features
ALL = "all"  # Study 2 regimes pooled
N_BOOT = 2000

STUDY_1 = "Study 1"
GROUPS = [STUDY_1, *D.REGIME_ORDER]


def feature_sets() -> Dict[str, dict]:
    """Every set, in display order: `table` ("known" or "hidden", whether its table carries the
    answer key), `base` (the set it adds to, or None) and `columns`.

    With the answer key, the base is the paper's twelve features; without it, the set
    `explorations/answer_hidden` took forward (`deliberation.CHOSEN_NAME`).
    """
    paper = list(FS.load_feature_sets()[PAPER])
    hidden = deliberation.chosen_cols()
    correct2 = [L.CORRECT_TOP, L.CORRECT_LENGTH]
    rows = [
        ("paper", "known", None, paper),
        ("paper+guessing_signs", "known", "paper", L.GUESS_SIGNS),
        ("paper+correct_top", "known", "paper", [L.CORRECT_TOP]),
        ("paper+correct_length", "known", "paper", [L.CORRECT_LENGTH]),
        ("paper+correct_first", "known", "paper", [L.CORRECT_FIRST]),
        ("paper+correct_top_length", "known", "paper", correct2),
        ("paper+all_positions", "known", "paper", L.ALL_POSITIONS),
        ("paper+all_lengths", "known", "paper", L.ALL_LENGTHS),
        ("paper+all_positions_lengths", "known", "paper", L.ALL_POSITIONS + L.ALL_LENGTHS),
        ("guessing_signs_only", "known", None, L.GUESS_SIGNS),
        ("correct_top_length_only", "known", None, correct2),
        ("all_positions_lengths_only", "known", None, L.ALL_POSITIONS + L.ALL_LENGTHS),
        ("hidden", "hidden", None, hidden),
        ("hidden+guessing_signs", "hidden", "hidden", L.GUESS_SIGNS),
        ("hidden+all_positions_lengths", "hidden", "hidden", L.SELECTED_LAYOUT),
    ]
    sets: Dict[str, dict] = {}
    for name, table, base, added in rows:
        cols = [*(sets[base]["columns"] if base else []), *added]
        assert len(set(cols)) == len(cols), f"{name}: a column appears twice"
        sets[name] = {"table": table, "base": base, "columns": cols}
    return sets


def _tables_for(tables: Dict[str, pd.DataFrame], table: str):
    suffix = "_hidden" if table == "hidden" else ""
    return tables[f"l1{suffix}"], tables[f"knowqa{suffix}"]


# --- Without a model ------------------------------------------------------------------------------

def _groups(tables: Dict[str, pd.DataFrame]):
    """Study 1, then each Study 2 regime, with its trials (answer key known)."""
    yield STUDY_1, tables["l1"]
    for regime in D.REGIME_ORDER:
        yield regime, tables["knowqa"][tables["knowqa"][D.REGIME_COL] == regime]


def accuracy_by_feature(tables: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Share of right answers by each guessing sign and correct-answer feature, per group. The
    yes/no features by their value, with trials that have no value ("reached first" with no
    gaze before the decision) as a level of their own; the lengths by thirds, cut within the
    group. Counted over trials, not averaged over participants."""
    rows = []
    for group, t in _groups(tables):
        for col in [L.CORRECT_TOP, L.CORRECT_FIRST, *L.GUESS_SIGNS[:2]]:
            for value, s in t.groupby(col, dropna=False):
                rows.append({"group": group, "feature": col,
                             "level": "no value" if pd.isna(value) else str(int(value)),
                             "n_trials": len(s), "accuracy": s[Y].mean()})
        for col in [L.CORRECT_LENGTH, L.GUESS_SIGNS[2]]:
            thirds = pd.qcut(t[col], 3, labels=["shortest third", "middle third", "longest third"])
            for value, s in t.groupby(thirds, observed=True):
                rows.append({"group": group, "feature": col, "level": str(value),
                             "n_trials": len(s), "accuracy": s[Y].mean()})
    return pd.DataFrame(rows)


def gaze_by_layout(tables: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    """For each of the paper's twelve features, within each study and outcome (right or wrong):

    * `top_effect_sd`: its mean when the correct answer sits at the top minus its mean when it
      does not, in standard deviations of the feature;
    * `length_rho`: its rank correlation with the correct answer's relative length.

    The outcome is held fixed, so a difference here is not a difference in what was chosen.
    """
    paper = list(FS.load_feature_sets()[PAPER])
    rows = []
    for study, t in ((STUDY_1, tables["l1"]), ("Study 2", tables["knowqa"])):
        for outcome, s in t.groupby(Y):
            top = s[L.CORRECT_TOP] == 1
            for col in paper:
                rows.append({
                    "study": study, "outcome": "right" if outcome == 1 else "wrong", "feature": col,
                    "top_effect_sd": (s.loc[top, col].mean() - s.loc[~top, col].mean()) / s[col].std(),
                    "length_rho": stats.spearmanr(s[L.CORRECT_LENGTH], s[col], nan_policy="omit").statistic,
                    "n_top": int(top.sum()), "n_not_top": int((~top).sum()),
                })
    return pd.DataFrame(rows)


# --- The paper's comparison -----------------------------------------------------------------------

def fold_differences(folds: pd.DataFrame, sets: Dict[str, dict]) -> pd.DataFrame:
    """Study 1, each set against its base, fold by fold. Within a fold, a kind of held-out trial
    pools its validation and test halves weighted by trials, and the three kinds are then
    averaged, as the comparison's `average` does."""
    g = folds.assign(w=folds["balanced_accuracy"] * folds["n_eval"]).groupby(["model", "novelty", "fold"])
    per = (g["w"].sum() / g["n_eval"].sum()).rename("score").reset_index()
    wide = per.pivot_table(index=["fold", "novelty"], columns="model", values="score")
    rows = []
    for name, s in sets.items():
        if s["base"] is None:
            continue
        diff = wide[name] - wide[s["base"]]
        by_fold = diff.groupby("fold").mean()
        row = {"model": name, "base": s["base"], "mean_difference": by_fold.mean(),
               "folds_better": int((by_fold > 0).sum()), "n_folds": len(by_fold),
               "p_paired_t": stats.ttest_1samp(by_fold, 0).pvalue}
        row.update({f"difference_{k}": v for k, v in diff.groupby("novelty").mean().items()})
        rows.append(row)
    return pd.DataFrame(rows)


def comparison(tables: Dict[str, pd.DataFrame], sets: Dict[str, dict], verbose: bool = True) -> Dict[str, pd.DataFrame]:
    """The paper's comparison of every set, the Study 2 AUC of the Study 1 model, and that
    model's coefficients."""
    scores, folds, aucs, coefs = [], [], [], []
    for table in ("known", "hidden"):
        names = {n: s["columns"] for n, s in sets.items() if s["table"] == table}
        l1, knowqa = _tables_for(tables, table)
        out = compare_in_batches(names, l1, knowqa, verbose=verbose)
        scores.append(out["scores"])
        folds.append(out["folds"])
        for name, cols in names.items():
            model = D.fit_l1_model(l1, feature_cols=cols, verbose=False)
            coefs.append(pd.DataFrame({
                "model": name, "feature": cols, "coefficient_per_sd": model.model.coef_[0],
                # Added to the base set; a set with no base has nothing added.
                "added": [sets[name]["base"] is not None and c not in sets[sets[name]["base"]]["columns"] for c in cols],
                MODEL_FAMILY_COL: model.family,
            }))
            scored = D.attach_predictions(knowqa, model, feature_cols=cols, verbose=False)
            for regime in [ALL, *D.REGIME_ORDER]:
                s = scored if regime == ALL else scored[scored[D.REGIME_COL] == regime]
                aucs.append({"model": name, "test": regime, "auc": roc_auc_score(s[Y], s[D.PROB_COL]),
                             "n_trials": len(s), MODEL_FAMILY_COL: model.family})
    folds = pd.concat(folds, ignore_index=True)
    return {
        "scores": pd.concat(scores, ignore_index=True),
        "fold_differences": fold_differences(folds, sets).assign(**{MODEL_FAMILY_COL: folds[MODEL_FAMILY_COL].iloc[0]}),
        "study2_auc": pd.DataFrame(aucs),
        "coefficients": pd.concat(coefs, ignore_index=True),
    }


# --- Within Study 2 -------------------------------------------------------------------------------

def within_study2_predictions(tables: Dict[str, pd.DataFrame], sets: Dict[str, dict]) -> pd.DataFrame:
    """Each Study 2 trial's predicted probability of a right answer from every set, by a model
    trained on the other participants' Study 2 trials. One row per set and trial."""
    parts = []
    for name, s in sets.items():
        _, df = _tables_for(tables, s["table"])
        for person in sorted(df[PID].unique()):
            held_out = df[PID] == person
            model = TrialLevelLogRegModel()
            model.fit(df[~held_out], target_col=Y, feature_cols=s["columns"])
            test = df[held_out]
            parts.append(pd.DataFrame({
                "model": name, PID: test[PID].to_numpy(), Con.TRIAL_ID: test[Con.TRIAL_ID].to_numpy(),
                D.REGIME_COL: test[D.REGIME_COL].to_numpy(), Y: test[Y].to_numpy(int),
                "pred_prob": model.predict_proba(test, feature_cols=s["columns"]),
                "pred_is_correct": model.predict(test, feature_cols=s["columns"]),
                MODEL_FAMILY_COL: model.family,
            }))
    return pd.concat(parts, ignore_index=True)


def within_study2_scores(preds: pd.DataFrame) -> pd.DataFrame:
    """AUC and balanced accuracy of every set, pooled and per regime."""
    rows = []
    for (name, family), p in preds.groupby(["model", MODEL_FAMILY_COL], sort=False):
        for regime in [ALL, *D.REGIME_ORDER]:
            s = p if regime == ALL else p[p[D.REGIME_COL] == regime]
            rows.append({"model": name, "test": regime, "auc": roc_auc_score(s[Y], s["pred_prob"]),
                         "balanced_accuracy": balanced_accuracy_score(s[Y], s["pred_is_correct"]),
                         "n_trials": len(s), "n_participants": s[PID].nunique(), MODEL_FAMILY_COL: family})
    return pd.DataFrame(rows)


def within_study2_differences(preds: pd.DataFrame, sets: Dict[str, dict], n_boot: int = N_BOOT,
                              seed: int = 0) -> pd.DataFrame:
    """Each set's AUC minus its base's, pooled and per regime, with a 95% interval and a
    two-sided p from resampling participants. Both sets are scored on the same resampled
    trials each time."""
    rng = np.random.default_rng(seed)
    key = [PID, Con.TRIAL_ID]
    rows = []
    for name, s in sets.items():
        if s["base"] is None:
            continue
        both = preds[preds["model"] == s["base"]].merge(
            preds[preds["model"] == name][[*key, "pred_prob"]], on=key, suffixes=("_base", ""),
            validate="one_to_one")
        for regime in [ALL, *D.REGIME_ORDER]:
            b = both if regime == ALL else both[both[D.REGIME_COL] == regime]
            y, p0, p1 = b[Y].to_numpy(), b["pred_prob_base"].to_numpy(), b["pred_prob"].to_numpy()
            people = b[PID].to_numpy()
            index = {q: np.flatnonzero(people == q) for q in np.unique(people)}
            names = list(index)
            boot = []
            for _ in range(n_boot):
                take = np.concatenate([index[q] for q in rng.choice(names, len(names))])
                # A resample with only right or only wrong answers has no AUC; it is skipped and counted.
                if y[take].min() == y[take].max():
                    continue
                boot.append(roc_auc_score(y[take], p1[take]) - roc_auc_score(y[take], p0[take]))
            boot = np.array(boot)
            rows.append({
                "model": name, "base": s["base"], "test": regime,
                "auc_difference": roc_auc_score(y, p1) - roc_auc_score(y, p0),
                "ci_low": np.percentile(boot, 2.5), "ci_high": np.percentile(boot, 97.5),
                "p": min(1.0, 2 * min((boot <= 0).mean(), (boot >= 0).mean())),
                "n_boot_used": len(boot), "n_trials": len(b), "n_participants": len(names),
                MODEL_FAMILY_COL: b[MODEL_FAMILY_COL].iloc[0],
            })
    return pd.DataFrame(rows)


# --- Everything -----------------------------------------------------------------------------------

def compute(tables: Optional[Dict[str, pd.DataFrame]] = None, *, n_boot: int = N_BOOT, seed: int = 0,
            verbose: bool = True) -> Dict[str, pd.DataFrame]:
    """Every table. `tables` is `data.load_tables()`, loaded if not given."""
    if tables is None:
        tables = L.load_tables(verbose=verbose)
    sets = feature_sets()
    t = {
        "feature_sets": pd.DataFrame([
            {"model": n, "table": s["table"], "base": s["base"] or "", "n_features": len(s["columns"]),
             "columns": " ".join(s["columns"])} for n, s in sets.items()
        ]),
        "accuracy_by_feature": accuracy_by_feature(tables),
        "gaze_by_layout": gaze_by_layout(tables),
    }
    t.update(comparison(tables, sets, verbose=verbose))
    preds = within_study2_predictions(tables, sets)
    t["within_study2"] = within_study2_scores(preds)
    t["within_study2_differences"] = within_study2_differences(preds, sets, n_boot=n_boot, seed=seed)
    if verbose:
        _print_summary(t, sets)
    return t


def _print_summary(t: Dict[str, pd.DataFrame], sets: Dict[str, dict]) -> None:
    order = list(sets)
    ba = t["scores"].pivot_table(index="model", columns=["dataset", "test"], values="balanced_accuracy")
    print("\nBalanced accuracy (Study 1: cross-validated; Study 2: the Study 1 model):")
    print(ba.reindex(order)[[("l1", AVERAGE_NOVELTY), *(("knowqa", r) for r in D.REGIME_ORDER)]].round(3).to_string())
    print("\nStudy 1, paired by fold:")
    print(t["fold_differences"][["model", "mean_difference", "folds_better", "p_paired_t"]].round(4).to_string(index=False))
    print("\nWithin Study 2, AUC:")
    w = t["within_study2"].pivot_table(index="model", columns="test", values="auc")
    print(w.reindex(order)[[ALL, *D.REGIME_ORDER]].round(3).to_string())


def main(save: Optional[bool] = True, verbose: bool = True) -> Dict[str, pd.DataFrame]:
    """Compute every table and save every figure with its tables."""
    from src.explorations.layout_features import plots
    t = compute(verbose=verbose)
    plots.plot_scores(t, save=save, close=True)
    plots.plot_within_study2(t, save=save, close=True)
    plots.plot_gaze_by_layout(t, save=save, close=True)
    plots.save_tables_only(t, save=save)
    return t


if __name__ == "__main__":
    main()
