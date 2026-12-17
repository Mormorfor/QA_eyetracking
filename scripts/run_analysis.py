"""Run one analysis end to end: figures and the numbers behind them.

    python scripts/run_analysis.py --list
    python scripts/run_analysis.py --name scan_strategies
    python scripts/run_analysis.py --name attention_allocation --no-save

`--name` is validated against `lib/plotting/output.py::ANALYSES`, the same registry
`save_output` validates against -- so a typo fails here the way it would fail there, rather
than inventing a folder.

**What this is not.** It is not a replacement for the overview notebooks: several analyses have
parameters worth varying interactively, and this runs them at their defaults. It is the
way to regenerate these figures without opening Jupyter, which the release standard in
`conventions.md` asks for.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# Draw figures off-screen. Some plotting functions call plt.show() for the
# notebooks; from the command line that would open a window for every figure.
# Must run before anything imports matplotlib.pyplot.
import matplotlib  # noqa: E402

matplotlib.use("Agg")

# analysis -> [(module, function), ...], or (module, function, {arguments}) where a runner is
# called with something other than its defaults. Every runner listed here takes the
# word-level frame as its first argument; the one that does not (`run_all_area_mixed_models`,
# which wants the two group frames) is handled in `_run` below.
RUNNERS: dict[str, list[tuple]] = {
    "attention_allocation": [
        ("src.analyses.attention_allocation.plots", "run_all_area_barplots"),
        ("src.analyses.attention_allocation.plots", "run_all_area_bar_grids"),
        ("src.analyses.attention_allocation.plots", "run_all_area_metric_plots"),
        ("src.analyses.attention_allocation.stats", "run_all_area_mixed_models"),
    ],
    "scan_strategies": [
        ("src.analyses.scan_strategies.plots", "run_all_strategy_plots"),
        ("src.analyses.scan_strategies.plots", "run_all_simplified_visit_matrices"),
        ("src.analyses.scan_strategies.dominant_eye", "run_dominant_strategy_eye_analysis"),
    ],
    "correctness_by_length": [
        ("src.analyses.correctness_by_length.plots", "run_all_correctness_seq_len_threshold_plots"),
        ("src.analyses.correctness_by_length.plots", "run_all_correctness_seq_len_continuous_plots"),
        ("src.analyses.correctness_by_length.plots", "run_all_trial_mean_dwell_threshold_plots"),
        ("src.analyses.correctness_by_length.plots", "run_all_trial_mean_dwell_continuous_plots"),
        ("src.analyses.correctness_by_length.plots", "run_all_total_answering_rt_continuous_plots"),
        ("src.analyses.correctness_by_length.plots", "run_all_back_and_forth_pattern_plots"),
        ("src.analyses.correctness_by_length.plots", "run_all_back_and_forth_pattern_plots",
         {"use_xyxy": True}),
        ("src.analyses.correctness_by_length.plots", "run_all_correctness_alt_run_threshold_plots"),
        ("src.analyses.correctness_by_length.plots", "run_all_correctness_alt_run_continuous_plots"),
        ("src.analyses.correctness_by_length.plots", "run_all_matching_correctness_plots"),
    ],
    "last_visitation": [
        ("src.analyses.last_visitation.plots", "run_all_last_label_before_confirm_plots"),
    ],
    # Takes held-out predictions, not the word-level frame, so `_run`
    # cross-validates first, once per model -- see the special case below.
    "error_analysis": [
        ("src.analyses.error_analysis.plots", "run_error_analysis"),
    ],
    # The model comparison only: the saved feature sets on Study 1 and Study 2, about
    # a minute. The coefficient figures are drawn from the analysis's overview notebook.
    "correctness_prediction": [
        ("src.analyses.correctness_prediction.plots.model_comparison", "run_model_comparison_figures"),
    ],
}

# Analyses that exist but have no single-call runner, with the reason. Listed rather than
# omitted so `--list` tells the whole truth.
NO_RUNNER: dict[str, str] = {
    "answer_rt_comparison": "one plotting function, called directly; takes the trial table",
    "text_qa_relationship": "a sequence of map/contrast calls; see the analysis's overview.ipynb",
    "correctness_prediction/person_variance": "360 per-person fits, about 5 minutes; see the analysis's overview.ipynb",
    "correctness_prediction/knowledge_regimes": "Study 2; see the analysis's overview.ipynb",
    "correctness_prediction/answer_hidden": (
        "build its tables first (python scripts/build_answer_hidden.py --dataset l1, then --dataset knowqa); "
        "each module has its own `main`: python -m src.analyses.correctness_prediction.answer_hidden.<module>, "
        "for run first, then discrimination, deliberation, matching, tracker, showcase, wrong_trials; "
        "about ten minutes the first time; see the analysis's overview.ipynb"
    ),
}


def _run(name: str, save: bool, verbose: bool) -> None:
    import importlib

    import pandas as pd

    from src.config.datasets import dataset as get_dataset

    from src.features.build import load_model_input

    ds = get_dataset("l1")

    # The word-level frame, rebuilt from the three tables (`load_model_input`). The
    # raw report columns it leaves out are ones nothing under `analyses/` reads.
    if verbose:
        print("loading the grain tables")
    all_participants = load_model_input(ds, verbose=verbose)

    # The one analysis that takes a model's predictions rather than the
    # measurements. Each model is cross-validated once and feeds every figure: the
    # logistic regression, then the mixed model scored on its fixed effects, each
    # saved in its own folder. The mixed model is the slowest thing this script
    # does, about three minutes.
    preds_by_model = None
    if name == "error_analysis":
        from src.analyses.error_analysis.compute import run_crossval_predictions
        from src.modeling.models.glmm_model import TrialLevelJuliaGLMERModel

        preds_by_model = [
            run_crossval_predictions(all_participants, verbose=verbose),
            run_crossval_predictions(
                all_participants, model_builder=TrialLevelJuliaGLMERModel, verbose=verbose
            ),
        ]

    for mod_name, fn_name, *extra in RUNNERS[name]:
        kwargs = extra[0] if extra else {}
        fn = getattr(importlib.import_module(mod_name), fn_name)
        if verbose:
            print(f"  {fn_name}" + (f" {kwargs}" if kwargs else ""))
        if preds_by_model is not None:
            for preds in preds_by_model:
                fn(preds, save=save, verbose=verbose)
            # The two models side by side, at every threshold. The class ratio is that
            # of all Study 1 trials, which every training fold is close to.
            from src.analyses.error_analysis.plots import run_threshold_comparison
            from src.features.build import load_model_ready
            import src.config.columns as Con

            y = load_model_ready()[Con.IS_CORRECT_COLUMN]
            run_threshold_comparison(
                {"logistic regression": preds_by_model[0],
                 "mixed model (fixed effects)": preds_by_model[1]},
                class_ratio=float((y == 1).sum() / (y == 0).sum()),
                save=save,
            )
        elif fn_name == "run_all_area_mixed_models":
            # The one runner that wants the two groups' frames rather than the pooled
            # one. The groups' tables are written in the same build as the pooled
            # ones, so the two cannot be out of step.
            fn(
                load_model_input(ds, facet="hunters", verbose=False),
                load_model_input(ds, facet="gatherers", verbose=False),
                save=save,
            )
        else:
            fn(all_participants, save=save, **kwargs)


def main(argv: list[str] | None = None) -> int:
    from src.lib.plotting.output import ANALYSES

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--name")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--no-save", action="store_true")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args(argv)

    if args.list or not args.name:
        print("runnable from here:")
        for k in sorted(RUNNERS):
            print(f"  {k:42s} {len(RUNNERS[k])} step(s)")
        print("\nregistered but not runnable from here:")
        for k, why in sorted(NO_RUNNER.items()):
            print(f"  {k:42s} {why}")
        unknown = sorted(set(ANALYSES) - set(RUNNERS) - set(NO_RUNNER))
        if unknown:
            print("\nin ANALYSES but unaccounted for here:")
            for k in unknown:
                print(f"  {k}")
        return 0

    if args.name not in ANALYSES:
        raise SystemExit(f"{args.name!r} is not in ANALYSES; see --list.")
    if args.name not in RUNNERS:
        raise SystemExit(f"{args.name!r}: {NO_RUNNER.get(args.name, 'no runner registered')}")

    _run(args.name, save=not args.no_save, verbose=not args.quiet)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
