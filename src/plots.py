"""Matplotlib helpers producing the report figures (saved as PNG in outputs/)."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from .utils import out_path  # noqa: E402

# Categorical palette, assigned in fixed order (validated for colour-vision deficiency).
PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 200, "savefig.bbox": "tight",
    "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold",
    "axes.edgecolor": MUTED, "axes.labelcolor": TEXT, "text.color": TEXT,
    "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.axisbelow": True, "legend.frameon": False, "lines.linewidth": 2,
})


def _save(fig, name):
    if name:
        fig.savefig(out_path(name))
    return fig


def plot_loss_curves(histories: dict, name=None, title="Training and validation loss",
                     show_acc=True):
    """histories: {label: DataFrame with train_loss / val_loss (/ acc) per epoch}.

    Solid line = training, dashed = validation; colour identifies the model.
    """
    ncols = 2 if show_acc else 1
    fig, axes = plt.subplots(1, ncols, figsize=(5.2 * ncols, 3.8))
    axes = np.atleast_1d(axes)
    for i, (label, h) in enumerate(histories.items()):
        c = PALETTE[i % len(PALETTE)]
        axes[0].plot(h.epoch, h.train_loss, color=c, label=f"{label} - train")
        axes[0].plot(h.epoch, h.val_loss, color=c, ls="--", label=f"{label} - validation")
        best = h.val_loss.idxmin()
        axes[0].plot(h.epoch[best], h.val_loss[best], "o", color=c, ms=7,
                     mec="white", mew=1.5, zorder=5)
        if show_acc:
            tr_col = "clean_train_acc" if "clean_train_acc" in h else "train_acc"
            axes[1].plot(h.epoch, h[tr_col] * 100, color=c, label=f"{label} - train")
            axes[1].plot(h.epoch, h.val_acc * 100, color=c, ls="--", label=f"{label} - validation")
    axes[0].set(xlabel="Epoch", ylabel="Cross-entropy loss", title=title)
    axes[0].legend(fontsize=8)
    if show_acc:
        axes[1].set(xlabel="Epoch", ylabel="Accuracy (%)", title="Training and validation accuracy")
        axes[1].legend(fontsize=8)
    fig.tight_layout()
    return _save(fig, name)


def plot_confusion(cm: np.ndarray, classes, name=None, title="Confusion matrix (test set)"):
    cm_n = cm / cm.sum(1, keepdims=True)
    fig, ax = plt.subplots(figsize=(6.2, 5.4))
    im = ax.imshow(cm_n, cmap="Blues", vmin=0, vmax=1)
    ax.grid(False)
    ax.set_xticks(range(len(classes)), classes, rotation=45, ha="right")
    ax.set_yticks(range(len(classes)), classes)
    for i in range(len(classes)):
        for j in range(len(classes)):
            ax.text(j, i, f"{cm_n[i, j]*100:.0f}", ha="center", va="center", fontsize=7.5,
                    color="white" if cm_n[i, j] > 0.55 else TEXT)
    ax.set(xlabel="Predicted class", ylabel="True class", title=title)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Row-normalised rate")
    fig.tight_layout()
    return _save(fig, name)


def plot_grouped_bars(df: pd.DataFrame, label_col: str, value_cols: dict, name=None,
                      title="", ylabel="Accuracy (%)", scale=100.0, ylim=None, fmt="{:.1f}"):
    """Grouped bar chart. value_cols: {column: legend label}."""
    n_groups, n_series = len(df), len(value_cols)
    width = 0.8 / n_series
    x = np.arange(n_groups)
    fig, ax = plt.subplots(figsize=(max(5.5, 1.7 * n_groups + 1.5), 3.9))
    for k, (col, lab) in enumerate(value_cols.items()):
        vals = df[col].values * scale
        bars = ax.bar(x + (k - (n_series - 1) / 2) * width, vals, width * 0.92,
                      color=PALETTE[k], label=lab, edgecolor="white", linewidth=1)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, b.get_height(), fmt.format(v + 1e-9),  # round half up
                    ha="center", va="bottom", fontsize=7.5, color=TEXT)
    ax.set_xticks(x, df[label_col])
    ax.set(ylabel=ylabel, title=title)
    if ylim:
        ax.set_ylim(*ylim)
    ax.legend(fontsize=8, ncol=min(n_series, 4), loc="upper center",
              bbox_to_anchor=(0.5, -0.12))
    fig.tight_layout()
    return _save(fig, name)


def plot_curves(histories: dict, col: str, name=None, title="", ylabel="", scale=1.0):
    fig, ax = plt.subplots(figsize=(6, 3.8))
    for i, (label, h) in enumerate(histories.items()):
        ax.plot(h.epoch, h[col] * scale, color=PALETTE[i % len(PALETTE)], label=label)
    ax.set(xlabel="Epoch", ylabel=ylabel, title=title)
    ax.legend(fontsize=8)
    fig.tight_layout()
    return _save(fig, name)
