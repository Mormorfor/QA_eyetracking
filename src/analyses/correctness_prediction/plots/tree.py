"""The decision tree (`modeling/models/tree_model.py`) drawn, from a table of its nodes.

`tree_nodes` lists every node of a fitted tree: the question it asks, how many training
trials reach it, the share of them answered correctly, and the model's probability.
`plot_decision_tree` draws that table and saves it beside the figure.

The tree is fitted on standardised features. The split points are drawn in each feature's
own units, after the 0 fill, so they can be read against the data.
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LinearSegmentedColormap, Normalize

from src.config import columns as Con
from src.lib.plotting.output import save_output
from src.modeling.models.tree_model import TrialLevelTreeModel
from src.modeling.provenance import MODEL_FAMILY_COL, model_folder

ANALYSIS = "correctness_prediction"

# Leaves are coloured by the model's probability of a correct answer: red towards 0, blue
# towards 1, gray at 0.5. The same colours as the pair matrix in `model_comparison.py`.
LEAF_CMAP = LinearSegmentedColormap.from_list("tree_leaves", ["#C44E52", "#EFEFEF", "#4C72B0"])
SPLIT_COLOR = "#FFFFFF"
EDGE_COLOR = "#888888"


def tree_nodes(
    model: TrialLevelTreeModel,
    train_df: pd.DataFrame,
    target_col: str = Con.IS_CORRECT_COLUMN,
) -> pd.DataFrame:
    """One row per node of a fitted tree, in sklearn's order (the root first, then each
    node's "yes" side before its "no" side).

    `train_df` must be the table the tree was fitted on. The share of correct answers at
    each node is counted from it, and the trial counts are checked against the ones the
    tree stored.

    Columns:

    * `node`, `depth`, `parent` (-1 for the root), and `branch`: "yes" if the parent's
      question was answered yes, "no" if not, "" for the root;
    * `is_leaf`;
    * `feature` and `threshold`: the question the node asks, "is `feature` <= `threshold`?",
      with the threshold in the feature's own units after the 0 fill. `threshold_sd` is
      the same threshold in standard deviations, as the tree stores it. Empty for a leaf;
    * `n_trials`: how many training trials reach the node, and `share_correct`: the share
      of them answered correctly;
    * `prob_correct`: the model's probability of a correct answer for a trial that ends
      here (on a leaf). It is the share of correct answers with correct and wrong answers
      weighted to count equally, so it is lower than `share_correct`: a leaf at the
      training trials' own rate of correct answers gets 0.5. `predicted` is 1 when it is
      above 0.5;
    * `model_family`.
    """
    tree = model.model.tree_
    X = model.prepare_X(train_df)
    y = train_df[target_col].astype(int).to_numpy()

    # Which nodes each training trial passes through: one row per trial, one column per node.
    path = model.model.decision_path(X)
    n_trials = np.asarray(path.sum(axis=0)).ravel()
    n_correct = np.asarray(path.T @ y).ravel()
    assert (n_trials == tree.n_node_samples).all(), (
        "the trial counts differ from the tree's own: train_df is not the table it was fitted on"
    )

    n = tree.node_count
    parent = np.full(n, -1)
    branch = np.full(n, "", dtype=object)
    depth = np.zeros(n, dtype=int)
    # sklearn numbers a node before its children, so a parent's depth is always set first.
    for node in range(n):
        for child, side in ((tree.children_left[node], "yes"), (tree.children_right[node], "no")):
            if child != -1:
                parent[child], branch[child], depth[child] = node, side, depth[node] + 1

    is_leaf = tree.children_left == -1
    cols = model.feature_cols_
    scaler = model.scaler_
    feature, threshold, threshold_sd = [], [], []
    for node in range(n):
        if is_leaf[node]:
            feature.append("")
            threshold.append(np.nan)
            threshold_sd.append(np.nan)
            continue
        f = tree.feature[node]
        feature.append(cols[f])
        threshold_sd.append(tree.threshold[node])
        threshold.append(tree.threshold[node] * scaler.scale_[f] + scaler.mean_[f])

    prob_correct = tree.value[:, 0, 1]
    return pd.DataFrame({
        "node": np.arange(n),
        "depth": depth,
        "parent": parent,
        "branch": branch,
        "is_leaf": is_leaf,
        "feature": feature,
        "threshold": threshold,
        "threshold_sd": threshold_sd,
        "n_trials": n_trials,
        "share_correct": n_correct / n_trials,
        "prob_correct": prob_correct,
        "predicted": (prob_correct > 0.5).astype(int),
        MODEL_FAMILY_COL: model.family,
    })


def _positions(nodes: pd.DataFrame) -> Dict[int, Tuple[float, float]]:
    """Where each node is drawn: leaves one unit apart from left to right, each split
    centred over its two children, one row per depth."""
    children = {
        node: (rows.loc[rows["branch"] == "yes", "node"].item(),
               rows.loc[rows["branch"] == "no", "node"].item())
        for node, rows in nodes[nodes["parent"] >= 0].groupby("parent")
    }
    x: Dict[int, float] = {}

    def place(node: int) -> None:
        if node not in children:
            x[node] = float(len([v for v in x if v not in children]))
            return
        yes, no = children[node]
        place(yes)
        place(no)
        x[node] = (x[yes] + x[no]) / 2

    place(0)
    depth = nodes.set_index("node")["depth"]
    return {node: (x[node], -float(depth[node])) for node in x}


def _number(value: float) -> str:
    """A split point, short: three significant figures, whole numbers from 1,000 up."""
    return f"{value:,.0f}" if abs(value) >= 1000 else f"{value:.3g}"


def plot_decision_tree(
    model: TrialLevelTreeModel,
    train_df: pd.DataFrame,
    *,
    title: Optional[str] = None,
    figsize: Optional[Tuple[float, float]] = None,
    save: Optional[bool] = None,
    to_paper=None,
    close: Optional[bool] = None,
    **facets,
) -> Tuple[plt.Figure, pd.DataFrame]:
    """Draw a fitted tree. `train_df` must be the table it was fitted on (see `tree_nodes`).

    Each split asks "is the feature <= this value?"; "yes" goes left. Every box gives how
    many training trials reach it and the share of them answered correctly. A leaf also
    gives `p`, the model's probability for a trial that ends there, and is coloured by it.

    Saved with the node table, in the tree's folder, as `decision_tree`; `**facets` go into
    the file name. Returns the figure and the node table.
    """
    nodes = tree_nodes(model, train_df)
    pos = _positions(nodes)
    n_leaves = int(nodes["is_leaf"].sum())
    max_depth = int(nodes["depth"].max())

    if figsize is None:
        figsize = (max(8.0, 1.3 * n_leaves), 1.6 * (max_depth + 1))
    fig, ax = plt.subplots(figsize=figsize)
    norm = Normalize(0, 1)

    for row in nodes.itertuples(index=False):
        x, y = pos[row.node]
        if row.parent >= 0:
            px, py = pos[row.parent]
            ax.plot([px, x], [py, y], color=EDGE_COLOR, lw=1, zorder=1)
            ax.text((px + x) / 2, (py + y) / 2, row.branch, ha="center", va="center",
                    fontsize=7, color="#555555", zorder=2,
                    bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none"))

        counts = f"{row.n_trials:,} trials\n{row.share_correct:.0%} correct"
        if row.is_leaf:
            text, color = f"{counts}\np = {row.prob_correct:.2f}", LEAF_CMAP(norm(row.prob_correct))
        else:
            # "<measure>__<area>" over two lines, so the boxes stay narrow.
            name = row.feature.replace("__", "\n__")
            text, color = f"{name}\n<= {_number(row.threshold)} ?\n{counts}", SPLIT_COLOR
        ax.text(x, y, text, ha="center", va="center", fontsize=8, zorder=3,
                bbox=dict(boxstyle="round,pad=0.4", fc=color, ec=EDGE_COLOR))

    xs = [p[0] for p in pos.values()]
    ax.set_xlim(min(xs) - 0.7, max(xs) + 0.7)
    ax.set_ylim(-max_depth - 0.35, 0.35)
    ax.axis("off")
    fig.colorbar(ScalarMappable(norm=norm, cmap=LEAF_CMAP), ax=ax, fraction=0.015, pad=0.01,
                 label="p, the model's probability of a correct answer (leaves)")
    ax.set_title(
        title or (f"{model.name}: at most {model.max_depth} splits deep, "
                  f"at least {model.min_samples_leaf} trials per leaf"),
        fontsize=11,
    )

    subdir = model_folder(nodes, facets.pop("subdir", None))
    save_output(
        fig,
        analysis=ANALYSIS,
        plot="decision_tree",
        tables={"nodes": nodes},
        save=save,
        to_paper=to_paper,
        close=close,
        subdir=subdir,
        **facets,
    )
    return fig, nodes
