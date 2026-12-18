"""The figures. Each takes the tables `run.compute` builds and saves itself, with the tables behind
it, through `save_output`. Gaze is blue and the person's own rating orange throughout, as in the
paper's Study 2 figures. Intervals are 95%."""

from __future__ import annotations

from typing import Dict, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.explorations.self_assessment_lindsey_2015.data import NONE, PARTIAL, PID, SETS
from src.explorations.self_assessment_lindsey_2015.replication import THIRDS
from src.lib.plotting.output import save_output

ANALYSIS = "explorations/self_assessment_lindsey_2015"
GAZE, OWN, INK, GREY = "#4c72b0", "#dd8452", "#222222", "#BBBBBB"
COLOURS = {"gaze": GAZE, "confidence": OWN}
NAMES = {"gaze": "gaze model", "confidence": "own rating"}

Tables = Dict[str, pd.DataFrame]


def _style(ax, grid: str = "y"):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis=grid, color="#E5E5E5", lw=0.8)
    ax.set_axisbelow(True)


def _p(p: float) -> str:
    return "p < 0.001" if p < 0.001 else f"p = {p:.2g}"


def plot_replication(t: Tables, *, save: Optional[bool] = None, close: Optional[bool] = None):
    """The paper's three results on our ratings, with partial knowledge on top and no knowledge
    below: across people, within people, and within people by ability third."""
    people, across, anova, thirds = (t[k] for k in ("rating_people", "across_people", "sure_unsure", "thirds"))
    fig, axes = plt.subplots(2, 3, figsize=(12.5, 8), layout="constrained", width_ratios=[1.1, 0.9, 1.1])
    for (a, b, c), name in zip(axes, (PARTIAL, NONE)):
        p = people[people["trials"] == name]
        r = across[(across["trials"] == name) & (across["measure"] == "sure")].iloc[0]
        f = anova[anova["trials"] == name].iloc[0]

        a.plot([0, 1], [0, 1], color=GREY, lw=1, ls=":")
        a.scatter(p["right"], p["sure"], s=45, color=OWN, edgecolor="white", linewidth=1, zorder=3)
        a.set(xlim=(0, 1), ylim=(-0.03, 1.03), xlabel="share of answers that were right", ylabel="share of answers rated sure (4 or 5)")
        a.set_title(f"Across people: r = {r['r']:.2f} [{r['ci_low']:.2f}, {r['ci_high']:.2f}], {_p(r['p'])}", fontsize=10)
        a.annotate(SETS[name], (0, 1.14), xycoords="axes fraction", fontsize=12, fontweight="bold", color=INK)

        both = p.dropna(subset=["right_if_sure", "right_if_unsure"])
        for _, person in both.iterrows():
            b.plot([0, 1], [person["right_if_unsure"], person["right_if_sure"]], color=GREY, lw=1, marker="o", ms=3.5, zorder=1)
        b.plot([0, 1], [f["right_if_unsure"], f["right_if_sure"]], color=OWN, lw=2.5, marker="o", ms=9, zorder=3)
        b.set(xlim=(-0.35, 1.35), ylim=(-0.03, 1.03), ylabel="share right")
        b.set_xticks([0, 1], ["unsure\n(1 to 3)", "sure\n(4 or 5)"])
        left_out = f", {f['left_out']} never sure" if f["left_out"] else ""
        b.set_title(f"Within people ({f['n_people']} people{left_out})\n"
                    f"{f['difference']:+.2f} [{f['ci_low']:.2f}, {f['ci_high']:.2f}], {_p(f['p_sure'])}", fontsize=10)

        g = thirds[thirds["trials"] == name].set_index("third").loc[THIRDS]
        for shift, kind, face in ((-0.09, "unsure", "white"), (0.09, "sure", OWN)):
            c.errorbar(np.arange(3) + shift, g[f"right_if_{kind}_mean"], yerr=g[f"right_if_{kind}_sem"], fmt="o", ms=8, color=OWN,
                       mfc=face, mew=1.8, elinewidth=1.6, capsize=0, label=kind, zorder=3)
        c.set(xlim=(-0.5, 2.5), ylim=(-0.03, 1.03), ylabel="share right (mean ± SE)")
        c.set_xticks(range(3), [f"{x} third" for x in THIRDS])
        c.set_title(f"By ability: does the gap depend on it? {_p(f['p_by_third'])}", fontsize=10)
        c.legend(frameon=False, fontsize=9, loc="lower right" if name == PARTIAL else "upper right")
        for ax in (a, b, c):
            _style(ax)
    save_output(fig, analysis=ANALYSIS, plot="replication",
                tables={k: t[k] for k in ("rating_people", "across_people", "sure_unsure", "thirds", "paper")}, save=save, close=close)
    return fig


def plot_per_person(t: Tables, *, save: Optional[bool] = None, close: Optional[bool] = None):
    """Each person's two AUCs and the difference, under partial and no knowledge. Same order of
    people in both, by their difference under partial knowledge. The mean over people is below."""
    people, group = t["people"], t["group"]
    order = people[people["trials"] == PARTIAL].sort_values("difference")[PID].tolist()
    y = {pid: i for i, pid in enumerate(order)}
    mean_y = len(order) + 0.8
    fig, axes = plt.subplots(1, 4, figsize=(14, 7), sharey=True, layout="constrained", width_ratios=[1.15, 1, 1.15, 1])
    for (a, b), name in zip((axes[:2], axes[2:]), (PARTIAL, NONE)):
        p = people[people["trials"] == name].set_index(PID).loc[order]
        g = group[group["trials"] == name].set_index("measure")
        ys = np.arange(len(p))
        a.hlines(ys, p["confidence"], p["gaze"], color=GREY, lw=1.5, zorder=1)
        for m in ("confidence", "gaze"):
            a.scatter(p[m], ys, s=48, color=COLOURS[m], edgecolor="white", linewidth=1, zorder=3, label=NAMES[m])
            a.errorbar(g.loc[m, "mean"], mean_y, xerr=[[g.loc[m, "mean"] - g.loc[m, "ci_low"]], [g.loc[m, "ci_high"] - g.loc[m, "mean"]]],
                       fmt="D", color=COLOURS[m], ms=8, elinewidth=2, capsize=0)
        a.axvline(0.5, color=INK, lw=0.8, ls=":")
        a.set(xlim=(0.38, 1.02), xlabel="AUC, right against wrong answers (0.5 is chance)")
        a.set_title(SETS[name], fontsize=11, fontweight="bold", loc="left")
        b.hlines(ys, p["difference_low"], p["difference_high"], color=INK, lw=1.4)
        b.scatter(p["difference"], ys, s=36, color=INK, zorder=3)
        d = g.loc["difference"]
        b.errorbar(d["mean"], mean_y, xerr=[[d["mean"] - d["ci_low"]], [d["ci_high"] - d["mean"]]], fmt="D", color=INK, ms=8, elinewidth=2, capsize=0)
        b.axvline(0, color=INK, lw=0.8)
        b.set(xlim=(-0.3, 0.75), xlabel="gaze minus own rating")
        b.set_title(f"mean {d['mean']:+.2f} [{d['ci_low']:.2f}, {d['ci_high']:.2f}]\n"
                    f"gaze higher in {d['people_above']} of {d['n_people']}, clearly in {d['interval_above']}", fontsize=10)
        for ax in (a, b):
            _style(ax, "x")
            ax.axhline(len(order) - 0.1, color="#E5E5E5", lw=1)
    axes[0].set_yticks([*y.values(), mean_y], [*y, "mean"])
    axes[0].invert_yaxis()
    axes[0].set_ylabel("participant, ordered by the difference under partial knowledge")
    axes[0].legend(facecolor="white", edgecolor="white", framealpha=1, fontsize=9, loc="upper left")
    save_output(fig, analysis=ANALYSIS, plot="per_person",
                tables={k: t[k] for k in ("people", "group", "spread", "what_goes_with_it")}, save=save, close=close, subdir=t["folder"])
    return fig


def plot_regime_change(t: Tables, *, save: Optional[bool] = None, close: Optional[bool] = None):
    """Each person's AUC under no and partial knowledge, for the rating and for gaze."""
    people, group, change = t["people"], t["group"], t["regime_change"].set_index("measure")
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.8), sharey=True, layout="constrained")
    for ax, m in zip(axes, ("confidence", "gaze")):
        for _, p in people[people["trials"].isin([NONE, PARTIAL])].groupby(PID):
            ax.plot([0, 1], p.set_index("trials").loc[[NONE, PARTIAL], m], color=GREY, lw=1, marker="o", ms=3.5, zorder=1)
        g = group[group["measure"] == m].set_index("trials").loc[[NONE, PARTIAL]]
        ax.errorbar([0, 1], g["mean"], yerr=[g["mean"] - g["ci_low"], g["ci_high"] - g["mean"]], color=COLOURS[m], lw=2.5, marker="o",
                    ms=9, elinewidth=2, capsize=0, zorder=3)
        c = change.loc[m]
        ax.set_title(f"{NAMES[m]}\nchange {c['change']:+.2f} [{c['ci_low']:.2f}, {c['ci_high']:.2f}], {_p(c['p_t'])}; "
                     f"higher in {c['people_higher']} of {c['n_people']}", fontsize=10)
        ax.axhline(0.5, color=INK, lw=0.8, ls=":")
        ax.set_xticks([0, 1], ["no knowledge", "partial knowledge"])
        ax.set(xlim=(-0.3, 1.3), ylim=(0.38, 1.02))
        _style(ax)
    axes[0].set_ylabel("AUC, right against wrong answers")
    save_output(fig, analysis=ANALYSIS, plot="regime_change", tables={"change": t["regime_change"]}, save=save, close=close, subdir=t["folder"])
    return fig
