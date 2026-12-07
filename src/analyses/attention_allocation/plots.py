"""Figures: how attention is spread over the four answers, by the answer chosen.

Behind the paper's attention-allocation result: people look more at the answer
they end up choosing. Each figure shows one per-area measurement (dwell time,
skip rate, pupil size, ...) for the trials where one answer (A-D) was chosen, in
one group (hunters, gatherers or all participants). Answers are named by meaning,
so `answer_A` is always the correct one.

    area_bars                   the mean on each answer, with 95% intervals
                                (`run_all_area_barplots`)
    area_bars_grid              the same, the question included, as one 2x2 grid
                                per measurement: a panel per chosen answer
                                (`run_all_area_bar_grids`)
    area_label_by_loc_heatmap   the mean by answer and screen position
                                (`run_all_area_metric_plots`)
    area_pairwise_significance  which pairs of answers differ, from the mixed
                                models (`stats.run_all_area_mixed_models`)

Each figure first reduces the word-level table to one row per trial and area. The
sweeps save one figure per combination under reports/attention_allocation/, and
pool the numbers into one long table per kind of figure.
"""

from typing import Optional
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from src.config import columns as Con
from src.lib.plotting.output import collect_tables, save_output
from src.features.scope import split_participant_groups


# ---------------------------------------------------------------------------
# Bar charts: the mean on each answer
# ---------------------------------------------------------------------------


def plot_area_ci_bar(
    df: pd.DataFrame,
    stat_col: str = Con.MEAN_DWELL_TIME,
    trial_cols=(Con.TRIAL_ID, Con.PARTICIPANT_ID, Con.TEXT_ID_COLUMN),
    area_col: str = Con.AREA_LABEL_COLUMN,
    figsize=(8, 5),
    save: Optional[bool] = None,
    to_paper=None,
    h_or_g: str = "hunters",
    selected: str = "A",
    title: Optional[str] = None,
):
    """Bar chart of one measurement's mean on each of the four answers.

    `df` holds the trials to show, usually those where one answer was chosen;
    `selected` and `h_or_g` only label the figure and its file name. It is reduced
    to one row per trial and area, and the question is not shown. The error bars
    are seaborn's 95% bootstrap interval over trials, which treats trials as
    independent and is not in the saved table.

    Saves the figure and a summary (mean, sd and n per answer; n counts the trials
    with a value) through `save_output`, under reports/attention_allocation/ in a
    subfolder per measurement. Returns (fig, summary).

    For first-fixation duration and pupil size, an answer nobody looked at has no
    value and is left out, so n differs between answers (pitfalls.md §2).
    """

    dedup = df[list(trial_cols) + [area_col, stat_col]].drop_duplicates(
        subset=list(trial_cols) + [area_col]
    )

    area_order = [
        a
        for a in ["answer_A", "answer_B", "answer_C", "answer_D"]
        if a in dedup[area_col].unique()
    ]

    fig, ax = plt.subplots(figsize=figsize)
    sns.barplot(
        data=dedup,
        x=area_col,
        y=stat_col,
        order=area_order if area_order else None,
        estimator=np.mean,
        errorbar=("ci", 95),
        capsize=0.1,
        ax=ax,
    )

    ax.set_xlabel(area_col)
    ax.set_ylabel(stat_col)
    if title:
        ax.set_title(title)
    else:
        ax.set_title(
            f"{stat_col}: mean ± 95% CI by {area_col}\n" f"Selected answer = {selected}"
        )
    ax.margins(x=0.02)

    summary_df_basic = (
        dedup.groupby(area_col)[stat_col]
        .agg(mean="mean", sd="std", n="count")
        .reset_index()
    )
    if area_order:
        summary_df_basic = (
            summary_df_basic.set_index(area_col).loc[area_order].reset_index()
        )

    save_output(
        fig,
        analysis="attention_allocation",
        plot="area_bars",
        tables={"summary": summary_df_basic},
        save=save,
        to_paper=to_paper,
        subdir=stat_col,
        group=h_or_g,
        metric=stat_col,
        selected=selected,
    )

    return fig, summary_df_basic


def run_all_area_barplots(
    all_participants: pd.DataFrame,
    metrics=None,
    save: Optional[bool] = None,
    to_paper=None,
    print_summaries: bool = True,
    split_groups: bool = True,
):
    """Draw `plot_area_ci_bar` for every measurement, chosen answer and group.

    Groups are hunters, gatherers and all participants (only all participants if
    `split_groups=False`). `metrics` defaults to the model's list of per-area
    measurements (pupil size z-scored). The summaries are pooled into one long
    table instead of one per figure.

    Returns results[group][metric][answer] = {"fig", "summary"}.
    """
    if metrics is None:
        metrics = Con.AREA_METRIC_COLUMNS_MODELING

    def _run_for_group(df: pd.DataFrame, group_name: str) -> dict:
        df = df.copy()
        group_results = {}

        for metric in metrics:
            metric_results = {}

            available_labels = [
                lab
                for lab in ["A", "B", "C", "D"]
                if lab in df[Con.SELECTED_ANSWER_LABEL_COLUMN].unique()
            ]

            if print_summaries:
                print(f"\n=== {group_name.upper()} — metric: {metric} ===")

            for ans in available_labels:
                subset = df[df[Con.SELECTED_ANSWER_LABEL_COLUMN] == ans].copy()
                if subset.empty:
                    continue

                fig, summary = plot_area_ci_bar(
                    subset,
                    stat_col=metric,
                    h_or_g=group_name,
                    selected=ans,
                    save=save,
                    to_paper=to_paper,
                )

                if print_summaries:
                    print(f"\n--- {group_name.upper()}, selected = {ans} ---")
                    print(summary)

                metric_results[ans] = {"fig": fig, "summary": summary}

            group_results[metric] = metric_results

        return group_results

    groups = split_participant_groups(all_participants, split=split_groups)

    # Up to 120 figures: 3 groups x 10 measurements x 4 chosen answers.
    with collect_tables("attention_allocation", plots=["area_bars"]):
        results = {name: _run_for_group(df, name) for name, df in groups.items()}

    return results


# ---------------------------------------------------------------------------
# Bar grids: the mean on each area, one panel per chosen answer
# ---------------------------------------------------------------------------

_GRID_AREA_ORDER = ["question", "answer_A", "answer_B", "answer_C", "answer_D"]
_GRID_AREA_DISPLAY = {
    "question": "Question",
    "answer_A": "Answer A",
    "answer_B": "Answer B",
    "answer_C": "Answer C",
    "answer_D": "Answer D",
}
_CHOSEN_ANSWERS = ["A", "B", "C", "D"]

# Every per-area measurement once: the model's list (pupil size z-scored) and
# the plots' list (pupil size in mm) share the other six.
ALL_AREA_METRICS = list(
    dict.fromkeys(Con.AREA_METRIC_COLUMNS_MODELING + Con.AREA_METRIC_COLUMNS_VIZES)
)


def summarize_area_by_chosen(
    df: pd.DataFrame,
    stat_col: str,
    include_question: bool = True,
    trial_cols=(Con.TRIAL_ID, Con.PARTICIPANT_ID, Con.TEXT_ID_COLUMN),
    area_col: str = Con.AREA_LABEL_COLUMN,
    selected_col: str = Con.SELECTED_ANSWER_LABEL_COLUMN,
) -> pd.DataFrame:
    """One measurement's mean on each area, for the trials where each answer was
    chosen, with a 95% interval.

    `df` is reduced to one row per trial and area first. Returns one row per
    chosen answer and area, with:

        selected        the answer chosen (A-D)
        area            the area measured
        n_trials        trials where that answer was chosen
        n               of those, trials where the area has a value
        n_no_value      the rest: for first-fixation duration and pupil size, an
                        area nobody looked at has no value and is left out
                        (pitfalls.md §2), so n differs between areas
        mean, sd
        ci_low, ci_high mean ± 1.96 × sd / √n. Like any interval over trials, it
                        treats every trial as independent, although trials from
                        the same participant are alike

    A chosen answer or area with no trials keeps its row, with n = 0 and no mean.
    """
    area_order = (
        _GRID_AREA_ORDER if include_question
        else [a for a in _GRID_AREA_ORDER if a != "question"]
    )
    per_area = df[list(trial_cols) + [area_col, selected_col, stat_col]].drop_duplicates(
        subset=list(trial_cols) + [area_col]
    )
    per_area = per_area[per_area[area_col].isin(area_order)]

    rows = []
    for ans in _CHOSEN_ANSWERS:
        chosen = per_area[per_area[selected_col] == ans]
        n_trials = int(chosen[list(trial_cols)].drop_duplicates().shape[0])
        for area in area_order:
            values = chosen.loc[chosen[area_col] == area, stat_col]
            n = int(values.notna().sum())
            mean = values.mean() if n else np.nan
            sd = values.std() if n > 1 else np.nan
            half = 1.96 * sd / np.sqrt(n) if n > 1 else np.nan
            rows.append(
                dict(
                    selected=ans,
                    area=area,
                    n_trials=n_trials,
                    n=n,
                    n_no_value=n_trials - n,
                    mean=mean,
                    sd=sd,
                    ci_low=mean - half,
                    ci_high=mean + half,
                )
            )
    return pd.DataFrame(rows)


def plot_area_bars_grid(
    df: pd.DataFrame,
    stat_col: str = Con.MEAN_DWELL_TIME,
    include_question: bool = True,
    figsize=(12, 9),
    save: Optional[bool] = None,
    to_paper=None,
    h_or_g: str = "all_participants",
    title: Optional[str] = None,
):
    """2x2 grid of bar charts for one measurement: one panel per chosen answer
    (A-D), one bar per area with its mean and 95% interval.

    The panels share one y-axis, so they can be compared directly. If people
    look more at what they choose, the chosen answer's bar stands out in its
    panel. `include_question=False` leaves the question's bar out. `h_or_g` only
    goes into the file name.

    The bars and intervals are drawn from the table that is saved with the
    figure (`summarize_area_by_chosen`), so the two always agree. Saves under
    reports/attention_allocation/, in a subfolder per measurement. Returns
    (fig, summary).
    """
    summary = summarize_area_by_chosen(df, stat_col, include_question=include_question)
    area_order = list(dict.fromkeys(summary["area"]))
    x = np.arange(len(area_order))

    fig, axes = plt.subplots(2, 2, figsize=figsize, sharey=True)
    for ans, ax in zip(_CHOSEN_ANSWERS, axes.ravel()):
        panel = summary[summary["selected"] == ans].set_index("area").loc[area_order]
        means = panel["mean"].to_numpy(dtype=float)
        ax.bar(x, means, color=sns.color_palette()[0])
        ax.errorbar(
            x,
            means,
            yerr=[means - panel["ci_low"].to_numpy(dtype=float),
                  panel["ci_high"].to_numpy(dtype=float) - means],
            fmt="none",
            ecolor="black",
            capsize=4,
            lw=1,
        )
        ax.axhline(0, color="black", lw=0.8)
        ax.set_xticks(x, labels=[_GRID_AREA_DISPLAY[a] for a in area_order], fontsize=11)
        ax.set_title(f"Chose {ans}  (n = {int(panel['n_trials'].iloc[0]):,})", fontsize=14)
        ax.set_xlabel("Area", fontsize=12)
        ax.set_ylabel(stat_col if ans in ("A", "C") else "", fontsize=12)
        sns.despine(ax=ax)

    fig.suptitle(
        title or f"{stat_col}: mean on each area, by the answer chosen",
        y=1.02,
        fontsize=18,
    )
    fig.tight_layout()

    save_output(
        fig,
        analysis="attention_allocation",
        plot="area_bars_grid",
        tables={"summary": summary},
        save=save,
        to_paper=to_paper,
        subdir=stat_col,
        group=h_or_g,
        metric=stat_col,
        questions="included" if include_question else "removed",
    )

    return fig, summary


def run_all_area_bar_grids(
    all_participants: pd.DataFrame,
    metrics=None,
    include_question: bool = True,
    save: Optional[bool] = None,
    to_paper=None,
    print_summaries: bool = False,
    split_groups: bool = True,
):
    """Draw `plot_area_bars_grid` for every measurement and group.

    Groups are hunters, gatherers and all participants (only all participants if
    `split_groups=False`). `metrics` defaults to all 14 per-area measurements:
    the model's ten, with pupil size z-scored, and pupil size in mm for the four
    pupil measurements. The summaries are pooled into one long table instead of
    one per figure. Each figure is closed once saved, as there are up to 42.

    Returns results[group][metric] = summary.
    """
    if metrics is None:
        metrics = ALL_AREA_METRICS

    groups = split_participant_groups(all_participants, split=split_groups)

    results = {}
    with collect_tables("attention_allocation", plots=["area_bars_grid"]):
        for group_name, df in groups.items():
            results[group_name] = {}
            for metric in metrics:
                fig, summary = plot_area_bars_grid(
                    df,
                    stat_col=metric,
                    include_question=include_question,
                    save=save,
                    to_paper=to_paper,
                    h_or_g=group_name,
                )
                plt.close(fig)
                if print_summaries:
                    print(f"\n=== {group_name.upper()} — metric: {metric} ===")
                    print(summary)
                results[group_name][metric] = summary

    return results


# ---------------------------------------------------------------------------
# Heatmaps: answer by screen position
# ---------------------------------------------------------------------------

def matrix_plot_ABCD(
    df: pd.DataFrame,
    stat: str,
    selected: str = "A",
    h_or_g: str = "hunters",
    drop_questions: bool = True,
    show: bool = True,
    save: Optional[bool] = None,
    to_paper=None,
) -> pd.DataFrame:
    """Heatmap of one measurement by answer (rows) and screen position (columns).

    Each cell is the measurement's mean over the trials with a value, for that
    answer when it was shown in that position. `df` must already hold only the trials where
    `selected` was chosen: `selected` and `h_or_g` only label the figure and its
    file name. `stat` is meant to come from `AREA_METRIC_COLUMNS_VIZES` (pupil
    size in mm). `drop_questions=True` leaves the question out.

    Saves the figure and the matrix through `save_output`, under
    reports/attention_allocation/ in a subfolder per measurement, then shows the
    figure if `show`, else closes it. Returns the matrix.
    """
    df = df[
        [Con.TRIAL_ID, Con.PARTICIPANT_ID, Con.AREA_LABEL_COLUMN, Con.AREA_SCREEN_LOCATION, stat]
    ].drop_duplicates().copy()

    if drop_questions:
        df = df[df[Con.AREA_LABEL_COLUMN] != "question"]

    matrix = pd.pivot_table(
        data=df,
        index=Con.AREA_LABEL_COLUMN,
        columns=Con.AREA_SCREEN_LOCATION,
        values=stat,
        aggfunc="mean",
    )

    if drop_questions:
        label_order = [lbl for lbl in Con.LABEL_CHOICES if lbl != "question"]
    else:
        label_order = list(Con.LABEL_CHOICES)

    row_order = [lbl for lbl in label_order if lbl in matrix.index]
    col_order = [loc for loc in Con.LOC_CHOICES if loc in matrix.columns]

    matrix = matrix.reindex(index=row_order, columns=col_order)

    fig = plt.figure(figsize=(8, 6))
    ax = sns.heatmap(
        matrix,
        annot=True,
        cmap="Blues",
        fmt=".2f",
        cbar_kws={"label": stat},
    )
    ax.set_xticklabels(ax.get_xticklabels(), rotation=30, ha="right")
    ax.set_yticklabels(ax.get_yticklabels(), rotation=0)

    title_suffix = " (questions removed)" if drop_questions else ""
    plt.title(f"{stat} of those who chose {selected}{title_suffix}")
    plt.xlabel(Con.AREA_SCREEN_LOCATION)
    plt.ylabel(Con.AREA_LABEL_COLUMN)
    plt.tight_layout()

    save_output(
        fig,
        analysis="attention_allocation",
        plot="area_label_by_loc_heatmap",
        tables={"matrix": matrix.reset_index()},
        save=save,
        to_paper=to_paper,
        subdir=stat,
        group=h_or_g,
        metric=stat,
        selected=selected,
        questions="removed" if drop_questions else "included",
    )

    if show:
        plt.show()
    else:
        plt.close()

    return matrix



def label_vs_loc_mat(
    metric: str,
    all_participants: pd.DataFrame,
    drop_questions: bool = False,
    split_groups: bool = True,
    **plot_kwargs,
) -> None:
    """Draw `matrix_plot_ABCD` for one measurement, for each chosen answer (A-D)
    and each group: hunters, gatherers and all participants, or only all
    participants if `split_groups=False`. Other keyword arguments go to
    `matrix_plot_ABCD`.
    """
    def _run(df: pd.DataFrame, group_label: str) -> None:
        print(f"{group_label.upper()} (drop_questions={drop_questions})")
        for ans in ["A", "B", "C", "D"]:
            subset = df[df[Con.SELECTED_ANSWER_LABEL_COLUMN] == ans]
            matrix_plot_ABCD(
                subset,
                metric,
                selected=ans,
                h_or_g=group_label,          # used in filename
                drop_questions=drop_questions,
                **plot_kwargs,
            )

    groups = split_participant_groups(all_participants, split=split_groups)
    for group_label, df in groups.items():
        _run(df, group_label)




def run_all_area_metric_plots(
    all_participants: pd.DataFrame,
    metrics=None,
    drop_question_variants=(False, True),
    show=True,
    save=None,
    to_paper=None,
    split_groups: bool = True,
):
    """Draw the answer-by-position heatmaps for every measurement, chosen answer and
    group, with and without the question (`drop_question_variants`).

    `metrics` defaults to the plots' list of per-area measurements (pupil size in
    mm). The matrices are pooled into one long table instead of one per figure.
    With `show=True` (the default) every figure is also displayed.
    """
    if metrics is None:
        metrics = Con.AREA_METRIC_COLUMNS_VIZES

    # Up to 240 figures: 10 measurements x 2 question settings x 3 groups x 4
    # chosen answers.
    with collect_tables("attention_allocation", plots=["area_label_by_loc_heatmap"]):
        for metric in metrics:
            for dq in drop_question_variants:
                print(f"\n=== {metric} (drop_questions={dq}) ===")

                label_vs_loc_mat(
                    metric,
                    all_participants,
                    drop_questions=dq,
                    split_groups=split_groups,
                    show=show,
                    save=save,
                    to_paper=to_paper,
                )


# ---------------------------------------------------------------------------
# Significance heatmaps for the mixed models in stats.py
# ---------------------------------------------------------------------------

def _stars_from_p(p):
    """*** below .001, ** below .01, * below .05, otherwise nothing."""
    if pd.isna(p):
        return ""
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return ""


def plot_pairwise_significance_heatmap(
    pairwise,
    title,
    alpha=0.05,
    areas=None,
    show=False,
):
    """Heatmap of the pairwise answer comparisons from `mixed_area_analysis`.

    Each cell's colour is -log10 of the pair's Holm-adjusted p-value, so larger
    means more significant. In the upper triangle, a pair with p below `alpha` also
    shows stars and an arrow: ↑ if the row's answer has the higher value, ↓ if the
    lower. `pairwise` needs the columns area_i, area_j, p_adj_holm and
    diff_i_minus_j; `areas` sets the order (default: answer_A-D, those present).

    Returns the figure, or None with fewer than two areas. It saves nothing:
    `stats.run_models_for_group` saves it together with the tables behind it.
    """
    if areas is None:
        canonical = ["answer_A", "answer_B", "answer_C", "answer_D"]
        present = set(pairwise["area_i"]).union(set(pairwise["area_j"]))
        areas = [a for a in canonical if a in present]
        if not areas:
            areas = sorted(present)

    areas = list(areas)
    if len(areas) < 2:
        return None

    idx = {a: i for i, a in enumerate(areas)}
    n = len(areas)

    P = np.full((n, n), np.nan, dtype=float)
    E = np.full((n, n), np.nan, dtype=float)

    for _, r in pairwise.iterrows():
        a = r["area_i"]
        b = r["area_j"]
        if a not in idx or b not in idx:
            continue
        i, j = idx[a], idx[b]
        p = r.get("p_adj_holm", np.nan)
        eff = r.get("diff_i_minus_j", np.nan)

        P[i, j] = p
        P[j, i] = p
        E[i, j] = eff
        E[j, i] = -eff

    # For the colour only: keeps -log10 finite if a p-value underflows to 0.
    P_clip = np.clip(P, 1e-300, 1.0)
    intensity = -np.log10(P_clip)
    np.fill_diagonal(intensity, 0.0)

    fig, ax = plt.subplots(figsize=(6, 5), dpi=140)
    im = ax.imshow(intensity, aspect="equal")

    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(areas, rotation=45, ha="right")
    ax.set_yticklabels(areas)
    ax.set_title(title)

    # Minor ticks on the cell edges, to draw lines between the cells.
    ax.set_xticks(np.arange(-.5, n, 1), minor=True)
    ax.set_yticks(np.arange(-.5, n, 1), minor=True)
    ax.grid(which="minor", linewidth=0.5)
    ax.tick_params(which="minor", bottom=False, left=False)

    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("-log10(p_adj_holm)")

    # Only the upper triangle is annotated: the lower one mirrors it.
    for i in range(n):
        for j in range(i + 1, n):
            p = P[i, j]
            eff = E[i, j]
            if pd.isna(p):
                continue
            if p < alpha:
                stars = _stars_from_p(p)
                sign = "↑" if eff > 0 else ("↓" if eff < 0 else "0")
                ax.text(j, i, "{}\n{}".format(stars, sign),
                        ha="center", va="center", fontsize=9)

    fig.tight_layout()

    if show:
        plt.show()

    return fig
