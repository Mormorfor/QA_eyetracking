"""The figures. Each takes the tables `run.compute` builds and saves itself, with the tables behind
it, through `save_output`. Right answers are blue circles and wrong ones orange squares throughout.
Points are means over participants with their standard error, unless the figure says otherwise; an
interval around a difference is always a 95% interval."""

from __future__ import annotations

from typing import Dict, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FixedLocator, NullLocator, ScalarFormatter

from src.explorations.selected_gaze_gap_urgolites_2018.adjusted import BY_PARTICIPANT, BY_TRIAL, PARTICIPANT_SETS, TRIAL_SETS
from src.explorations.selected_gaze_gap_urgolites_2018.data import EVERYONE, GROUPS, HALF_SECONDS, STUDY_NAMES
from src.explorations.selected_gaze_gap_urgolites_2018.effect import PAPER_CORRELATIONS
from src.lib.plotting.output import save_output

ANALYSIS = "explorations/selected_gaze_gap_urgolites_2018"
OUTCOMES = {"right": dict(color="#257de0", marker="o"), "wrong": dict(color="#f47230", marker="s")}
SHIFT = {"right": -0.1, "wrong": 0.1}  # keeps the two markers apart where the values are equal
METHODS = {BY_PARTICIPANT: dict(color="#8a8a8a", marker="D"), BY_TRIAL: dict(color="#222222", marker="o")}
INK = "#222222"
PAPER_ROW = "Urgolites et al."
CHANCE = 25  # four answers
YLABEL = "looking time on the chosen answer (%)"

Tables = Dict[str, pd.DataFrame]


def _style(ax, grid: str = "y"):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis=grid, color="#E5E5E5", lw=0.8)
    ax.set_axisbelow(True)


def _p(p: float) -> str:
    return "p < 0.001" if p < 0.001 else f"p = {p:.2g}"


def _interval(ax, row, y, style, value="difference"):
    ax.errorbar(row[value], y, xerr=[[row[value] - row["ci_low"]], [row["ci_high"] - row[value]]],
                fmt=style["marker"], color=style["color"], ms=7, elinewidth=1.8, capsize=0, zorder=3)


def _rows(by_study: Dict[str, Tables]):
    """The groups of both studies in order, with a gap between studies: (y, study, group)."""
    y = 0
    for key in by_study:
        for group in GROUPS[key]:
            yield y, key, group
            y += 1
        y += 0.6


def _name(key: str, group: str) -> str:
    return f"{STUDY_NAMES[key]}, {group}" if group == EVERYONE[key] else group


def plot_effect(by_study: Dict[str, Tables], *, save: Optional[bool] = None, close: Optional[bool] = None):
    """(a) The chosen answer's share of the looking time on right and wrong trials; (b) right minus
    wrong. The paper's result on top, then every group of both studies."""
    paper = by_study["l1"]["paper"].iloc[0]
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 5.2), sharey=True, layout="constrained")
    labels = {-1.6: f"{PAPER_ROW}\n({paper['n_participants']} people)"}
    for outcome, style in OUTCOMES.items():
        a.errorbar(paper[outcome], -1.6 + SHIFT[outcome], xerr=paper[f"se_{outcome}"], fmt=style["marker"],
                   color=style["color"], ms=7.5, elinewidth=1.5, capsize=0, label=outcome)
    _interval(b, paper, -1.6, dict(color=INK, marker="o"))
    b.annotate(_p(paper["p"]), (paper["ci_high"], -1.6), xytext=(8, 0), textcoords="offset points", va="center", fontsize=9)
    for y, key, group in _rows(by_study):
        t = by_study[key]["effect"]
        r = t[(t["group"] == group) & (t["until"] == "choice")].iloc[0]
        labels[y] = f"{_name(key, group)}\n({r['n_participants']} people, {r['n_wrong']:,} wrong trials)"
        for outcome, style in OUTCOMES.items():
            a.errorbar(r[outcome], y + SHIFT[outcome], xerr=r[f"se_{outcome}"], fmt=style["marker"], color=style["color"], ms=7.5,
                       elinewidth=1.5, capsize=0, zorder=3)
        _interval(b, r, y, dict(color=INK, marker="o"))
        b.annotate(_p(r["p"]), (r["ci_high"], y), xytext=(8, 0), textcoords="offset points", va="center", fontsize=9)
    a.set_yticks(list(labels), list(labels.values()), fontsize=9)
    a.invert_yaxis()
    a.axvline(CHANCE, color="k", lw=0.8, ls=":")
    a.set_xlabel(YLABEL)
    a.set_title("(a) Right and wrong trials (mean ± SE)\ndotted: one answer in four; the paper's chance level is 33%", fontsize=10)
    a.legend(title="chosen answer was", frameon=False, fontsize=9, title_fontsize=9, loc="center right")
    b.axvline(0, color="k", lw=0.8)
    b.set_xlabel("right minus wrong (percentage points)")
    b.set_title("(b) The difference, with its 95% interval\n(paired t-test over participants)", fontsize=10)
    b.margins(x=0.2)
    for ax in (a, b):
        _style(ax, "x")
    fig.suptitle("Do people look more at the answer they choose when it is right?", fontsize=12)
    tables = {"paper": by_study["l1"]["paper"]}
    tables |= {f"{key}_{name}": by_study[key][name] for key in by_study for name in ("effect", "description")}
    save_output(fig, analysis=ANALYSIS, plot="effect", tables=tables, save=save, close=close)
    return fig


def plot_windows(t: Tables, dataset_key: str, *, save: Optional[bool] = None, close: Optional[bool] = None):
    """The share on the chosen answer in each half-second before the choice, one panel per group
    (the paper's Figure 2B)."""
    names = GROUPS[dataset_key]
    fig, axes = plt.subplots(1, len(names), figsize=(4.1 * len(names), 4.2), sharey=True, layout="constrained")
    w = t["windows"][t["windows"]["window"].isin(HALF_SECONDS)]
    for ax, name in zip(axes, names):
        g = w[w["group"] == name]
        middle = (g["from_ms"] + g["to_ms"]) / 2000
        for outcome, style in OUTCOMES.items():
            ax.errorbar(middle, g[outcome], yerr=g[f"se_{outcome}"], fmt=style["marker"] + "-", color=style["color"],
                        ms=6, lw=2, elinewidth=1.5, capsize=0, label=outcome)
        ax.axhline(CHANCE, color="k", lw=0.8, ls=":")
        ax.set_title(name, fontsize=10)
        ax.set_xlabel("seconds before the choice")
        _style(ax)
    axes[0].set_ylabel(YLABEL)
    axes[0].legend(title="chosen answer was", frameon=False, fontsize=9, title_fontsize=9)
    fig.suptitle(f"{STUDY_NAMES[dataset_key]}: the last three seconds before the choice (mean ± SE)", fontsize=11)
    save_output(fig, analysis=ANALYSIS, plot="windows", tables={"windows": t["windows"]}, save=save, close=close,
                dataset=dataset_key)
    return fig


def plot_time(by_study: Dict[str, Tables], *, save: Optional[bool] = None, close: Optional[bool] = None):
    """The share on the chosen answer against decision time, right and wrong trials apart. Each
    study's trials are cut into bins with equal numbers of trials; points are means over trials."""
    fig, axes = plt.subplots(1, len(by_study), figsize=(5.8 * len(by_study), 4.4), sharey=True, layout="constrained")
    for ax, (key, t) in zip(axes, by_study.items()):
        b = t["time_bins"]
        for outcome, style in OUTCOMES.items():
            ax.errorbar(b["decision_s_median"] * (1 + 0.15 * SHIFT[outcome]), b[outcome], yerr=b[f"se_{outcome}"], fmt=style["marker"] + "-",
                        color=style["color"], ms=6, lw=2, elinewidth=1.5, capsize=0, label=outcome)
        m = t["matched_time"].iloc[0]
        ax.text(0.97, 0.95, "right minus wrong, same person, same bin:\n"
                f"{m['difference']:+.1f} [{m['ci_low']:+.1f}, {m['ci_high']:+.1f}], {_p(m['p'])}",
                transform=ax.transAxes, ha="right", va="top", fontsize=9, color=INK)
        ax.axhline(CHANCE, color="k", lw=0.8, ls=":")
        ax.set_xscale("log")
        ax.xaxis.set_major_locator(FixedLocator([1, 2, 3, 5, 10, 20]))
        ax.xaxis.set_major_formatter(ScalarFormatter())
        ax.xaxis.set_minor_locator(NullLocator())
        ax.set_xlabel("seconds until the choice (middle trial of each bin)")
        ax.set_title(STUDY_NAMES[key], fontsize=10)
        _style(ax)
    axes[0].set_ylabel(YLABEL)
    axes[0].legend(title="chosen answer was", frameon=False, fontsize=9, title_fontsize=9, loc="lower left",
                   bbox_to_anchor=(0.0, 0.1))
    fig.suptitle("The faster the choice, the larger the chosen answer's share, right or wrong (mean over trials ± SE)", fontsize=11)
    tables = {f"{key}_{name}": t[name] for key, t in by_study.items() for name in ("time_bins", "matched_time")}
    save_output(fig, analysis=ANALYSIS, plot="decision_time", tables=tables, save=save, close=close)
    return fig


def plot_adjusted(by_study: Dict[str, Tables], *, save: Optional[bool] = None, close: Optional[bool] = None):
    """What is left of the effect once other things are accounted for, by the paper's method and
    trial by trial. Each study as a whole."""
    fig, axes = plt.subplots(1, len(by_study), figsize=(6.4 * len(by_study), 5.6), layout="constrained")
    for ax, (key, t) in zip(axes, by_study.items()):
        adjusted = t["adjusted"][t["adjusted"]["group"] == EVERYONE[key]].set_index(["method", "accounting_for"])
        y, ticks = 0, {}
        for method, sets in [(BY_PARTICIPANT, PARTICIPANT_SETS[key]), (BY_TRIAL, TRIAL_SETS[key])]:
            ax.text(0.01, y - 0.55, method, transform=ax.get_yaxis_transform(), fontsize=9, style="italic", va="center")
            for covariates in sets:
                name = " + ".join(covariates) or "nothing"
                _interval(ax, adjusted.loc[(method, name)], y, METHODS[method])
                ticks[y] = name
                y += 1
            y += 0.9
        ax.axvline(0, color="k", lw=0.8)
        ax.set_yticks(list(ticks), list(ticks.values()), fontsize=9)
        ax.set_ylim(y - 1.3, -1)
        ax.set_xlabel("right minus wrong (percentage points)")
        ax.set_title(f"{STUDY_NAMES[key]}, {EVERYONE[key]}", fontsize=10)
        _style(ax, "x")
    axes[0].set_ylabel("accounting for")
    fig.suptitle("What is left of the effect (95% intervals)", fontsize=11)
    save_output(fig, analysis=ANALYSIS, plot="adjusted", tables={key: t["adjusted"] for key, t in by_study.items()},
                save=save, close=close)
    return fig


def plot_confidence(t: Tables, *, save: Optional[bool] = None, close: Optional[bool] = None):
    """Study 2. (a) Right and wrong trials at each confidence rating. (b) How much more the chosen
    answer is looked at per step of confidence, before and after accounting for time."""
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4.4), layout="constrained")
    levels = t["confidence_levels"]
    for offset, (outcome, style) in zip((-0.07, 0.07), OUTCOMES.items()):
        a.errorbar(levels["confidence"] + offset, levels[outcome], yerr=levels[f"se_{outcome}"], fmt=style["marker"],
                   color=style["color"], ms=7, elinewidth=1.5, capsize=0, label=outcome)
    a.set_xticks(levels["confidence"], [f"{r.confidence}\n{r.n_right} / {r.n_wrong}" for r in levels.itertuples()], fontsize=9)
    a.set_xlabel("confidence rating (1 = pure guess), with the number of right / wrong trials")
    a.set_ylabel(YLABEL)
    a.axhline(CHANCE, color="k", lw=0.8, ls=":")
    a.set_title("(a) Right and wrong trials at each rating (mean ± SE)", fontsize=10)
    a.legend(title="chosen answer was", frameon=False, fontsize=9, title_fontsize=9, loc="upper left")
    _style(a)

    slopes = t["confidence_slopes"]
    shown = {"nothing": dict(color="#8a8a8a", marker="D", label="nothing"), "time": dict(color=INK, marker="o", label="time")}
    for offset, (name, style) in zip((-0.13, 0.13), shown.items()):
        s = slopes[slopes["accounting_for"] == name].reset_index(drop=True)
        b.errorbar(s["points_per_step"], s.index + offset, xerr=[s["points_per_step"] - s["ci_low"], s["ci_high"] - s["points_per_step"]],
                   fmt=style["marker"], color=style["color"], ms=7, elinewidth=1.8, capsize=0, label=style["label"])
    b.set_yticks(range(len(GROUPS["knowqa"])), GROUPS["knowqa"], fontsize=9)
    b.invert_yaxis()
    b.axvline(0, color="k", lw=0.8)
    b.set_xlabel("percentage points per step of confidence")
    b.set_title("(b) More looking at the chosen answer with more confidence?\n(95% intervals)", fontsize=10)
    b.legend(title="accounting for", frameon=False, fontsize=9, title_fontsize=9, loc="upper right")
    _style(b, "x")
    fig.suptitle("Study 2: confidence", fontsize=11)
    save_output(fig, analysis=ANALYSIS, plot="confidence", tables={"levels": levels, "slopes": slopes}, save=save,
                close=close, dataset="knowqa")
    return fig


ACROSS_LABELS = {"time": "seconds saved on right trials", "confidence": "confidence gained on right trials",
                 "accuracy": "accuracy"}


def plot_across_people(by_study: Dict[str, Tables], *, save: Optional[bool] = None, close: Optional[bool] = None):
    """Each participant's effect against how much faster and more confident they were on right
    trials, and how accurate they were (the paper's Figure 4). One row per study."""
    fig, axes = plt.subplots(len(by_study), 3, figsize=(12.5, 3.7 * len(by_study)), layout="constrained")
    for row, (key, t) in zip(axes, by_study.items()):
        people, r = t["people"], t["correlations"].set_index("with")
        for ax, (column, label) in zip(row, ACROSS_LABELS.items()):
            if column not in people:
                ax.axis("off")
                ax.text(0.5, 0.5, "no confidence ratings\nin Study 1", ha="center", va="center", fontsize=10,
                        transform=ax.transAxes, color="#666666")
                continue
            ax.scatter(people[column], people["effect"], s=18 if key == "l1" else 40, color=INK,
                       alpha=0.35 if key == "l1" else 0.8, lw=0)
            ax.axhline(0, color="k", lw=0.8)
            ax.set_xlabel(label)
            ax.set_title(f"{STUDY_NAMES[key]}: r = {r.loc[column, 'r']:.2f}, {_p(r.loc[column, 'p'])}"
                         f"   (paper: r = {PAPER_CORRELATIONS[column]:.2f})", fontsize=10)
            _style(ax)
        row[0].set_ylabel("right minus wrong\n(percentage points)")
    fig.suptitle("Who shows the effect? One dot per participant", fontsize=11)
    tables = {f"{key}_{name}": t[name] for key, t in by_study.items() for name in ("people", "correlations")}
    save_output(fig, analysis=ANALYSIS, plot="across_people", tables=tables, save=save, close=close)
    return fig


def plot_correct_answer(by_study: Dict[str, Tables], *, save: Optional[bool] = None, close: Optional[bool] = None):
    """On wrong trials, looking time on the correct answer minus each wrong answer that was not
    chosen either: do the eyes show something the choice does not?"""
    fig, ax = plt.subplots(figsize=(8, 4.8), layout="constrained")
    paper = by_study["l1"]["paper"].iloc[2]
    style = dict(color=INK, marker="o")
    labels = {-1.6: f"{PAPER_ROW}\n({paper['right']:.1f}% vs {paper['wrong']:.1f}%)"}
    rows = [(-1.6, paper)]
    for y, key, group in _rows(by_study):
        t = by_study[key]["correct_answer"]
        r = t[(t["group"] == group) & (t["measure"] == "wrong trials, answers not chosen")].iloc[0]
        labels[y] = f"{_name(key, group)}\n({r['correct_answer']:.1f}% vs {r['each_other']:.1f}%)"
        rows.append((y, r))
    for y, r in rows:
        _interval(ax, r, y, style)
        ax.annotate(_p(r["p"]), (r["ci_high"], y), xytext=(8, 0), textcoords="offset points", va="center", fontsize=9)
    ax.set_yticks(list(labels), list(labels.values()), fontsize=9)
    ax.invert_yaxis()
    ax.axvline(0, color="k", lw=0.8)
    ax.margins(x=0.14)
    ax.set_xlabel("correct answer minus each other answer not chosen (percentage points)")
    ax.set_title("Wrong trials: looking at the correct answer that was not chosen\n(95% intervals)", fontsize=11)
    _style(ax, "x")
    tables = {"paper": by_study["l1"]["paper"]} | {key: t["correct_answer"] for key, t in by_study.items()}
    save_output(fig, analysis=ANALYSIS, plot="correct_answer_not_chosen", tables=tables, save=save, close=close)
    return fig
