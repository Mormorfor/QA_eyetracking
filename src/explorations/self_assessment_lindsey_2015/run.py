"""Every table and figure of this exploration, saved.

    python -m src.explorations.self_assessment_lindsey_2015.run

Run from the repo root. Under a minute.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

from src.explorations.self_assessment_lindsey_2015 import per_person, plots, replication
from src.explorations.self_assessment_lindsey_2015.data import load
from src.lib.plotting.output import save_output
from src.modeling.provenance import MODEL_FAMILY_COL, model_folder


def compute(*, verbose: bool = True) -> Dict[str, Any]:
    """Every table, and under `folder` the name of the model's output folder."""
    trials = load(verbose=verbose)
    ratings = replication.people_table(trials)
    people = per_person.people_auc_table(trials)
    t = {
        "trials": trials,
        "paper": replication.PAPER,
        "rating_people": ratings,
        "across_people": replication.across_people_table(ratings),
        "thirds": replication.thirds_table(ratings),
        "sure_unsure": replication.sure_unsure_table(ratings),
        "sure_is_5": replication.sure_unsure_table(replication.people_table(trials, sure_from=5)),
        "people": people,
        "group": per_person.group_table(people),
        "regime_change": per_person.regime_change_table(people),
        "spread": per_person.spread_table(trials, people),
        "what_goes_with_it": per_person.what_goes_with_it_table(people),
        "folder": model_folder(trials),
    }
    for name in ("people", "group", "regime_change", "spread", "what_goes_with_it"):
        t[name][MODEL_FAMILY_COL] = t["folder"]
    return t


def run(*, save: Optional[bool] = True, verbose: bool = True) -> Dict[str, Any]:
    """Every table and figure."""
    t = compute(verbose=verbose)
    plots.plot_replication(t, save=save, close=True)
    plots.plot_per_person(t, save=save, close=True)
    plots.plot_regime_change(t, save=save, close=True)
    save_output(None, analysis=plots.ANALYSIS, plot="replication_sure_is_5", tables={"sure_unsure": t["sure_is_5"]}, save=save)
    return t


if __name__ == "__main__":
    run()
