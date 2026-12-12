"""Render exact TeReL neuron-state trajectories and empirical distributions."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

# Axym house colours: purple shades and greys that separate the four neurons.
PRIMARY = "#3F007D"
LIGHT = "#9E9AC8"
GREY = "#BDBDBD"
GREY_DARK = "#777A80"
COLORS = (PRIMARY, LIGHT, GREY_DARK, GREY)
INK = "#20232A"
GRID = "#E3E5E8"
# The figure is placed at 0.88\linewidth of main.tex, so the font sizes below
# are the sizes in the paper.
WIDTH = 0.88 * 489.1 / 72.27


def _load(path: Path):
    values = np.load(path)
    return values["state_values"], values["neuron_indices"]


def _style():
    mpl.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["P052", "Palatino", "DejaVu Serif"],
            "font.size": 7,
            "axes.labelsize": 7,
            "axes.titlesize": 7,
            "xtick.labelsize": 6.5,
            "ytick.labelsize": 6.5,
            "legend.fontsize": 6.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.45,
            "axes.edgecolor": INK,
            "axes.labelcolor": INK,
            "axes.labelpad": 3.0,
            "axes.axisbelow": True,
            "xtick.color": INK,
            "ytick.color": INK,
            "xtick.major.width": 0.4,
            "ytick.major.width": 0.4,
            "xtick.major.size": 2.5,
            "ytick.major.size": 2.5,
            "xtick.major.pad": 2.0,
            "ytick.major.pad": 2.0,
            "grid.color": GRID,
            "grid.linewidth": 0.35,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def _trace_panel(ax, values, indices, window):
    shown = values[:window]
    steps = np.arange(shown.shape[0])
    for column, (index, color) in enumerate(zip(indices, COLORS, strict=True)):
        ax.plot(
            steps,
            shown[:, column],
            color=color,
            linewidth=0.6,
            label=f"Neuron {int(index)}",
        )
    ax.axhline(0.0, color=GREY, linewidth=0.5, zorder=1)
    ax.set_xlim(0, shown.shape[0] - 1)
    ax.set_xlabel("Observation")
    ax.set_ylabel("Neuron state")
    ax.margins(y=0.08)
    ax.grid(axis="y")


def _distribution_panel(ax, values, indices):
    positions = np.arange(len(indices))
    violin = ax.violinplot(
        [values[:, column] for column in range(values.shape[1])],
        positions=positions,
        orientation="horizontal",
        widths=0.72,
        showextrema=False,
        showmedians=True,
        bw_method="scott",
    )
    for body, color in zip(violin["bodies"], COLORS, strict=True):
        body.set_facecolor(color)
        body.set_edgecolor(color)
        body.set_alpha(0.7)
        body.set_linewidth(0.5)
    violin["cmedians"].set_color("black")
    violin["cmedians"].set_linewidth(0.8)
    ax.axvline(0.0, color=GREY, linewidth=0.5, zorder=0)
    ax.set_yticks(positions, [f"Neuron {int(index)}" for index in indices])
    ax.set_xlabel("Neuron state")
    ax.tick_params(axis="y", length=0, pad=4)
    ax.spines["left"].set_visible(False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mnist", type=Path, required=True)
    parser.add_argument("--cifar", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--window", type=int, default=512)
    args = parser.parse_args()

    _style()
    datasets = [("MNIST", args.mnist)] + ([("CIFAR-100", args.cifar)] if args.cifar else [])
    fig, axes = plt.subplots(
        len(datasets), 2, figsize=(WIDTH, 0.25 + 1.75 * len(datasets)),
        gridspec_kw={"width_ratios": (1.65, 1.0)},
        layout="constrained",
        squeeze=False,
    )
    fig.get_layout_engine().set(w_pad=0.02, h_pad=0.04, wspace=0.08, hspace=0.12)
    for row, (name, path) in enumerate(datasets):
        values, indices = _load(path)
        _trace_panel(axes[row, 0], values, indices, args.window)
        _distribution_panel(axes[row, 1], values, indices)
        for column, ax in enumerate(axes[row]):
            text = ax.set_title("abcd"[2 * row + column], loc="left", fontweight="bold",
                                color=INK, pad=6)
            if len(datasets) > 1:
                ax.annotate(name, xy=(1, 0), xycoords=text, xytext=(5, 0),
                            textcoords="offset points", va="bottom", color=INK)
    # One legend row above the panels.
    fig.legend(
        *axes[0, 0].get_legend_handles_labels(),
        loc="outside upper center",
        ncol=len(COLORS),
        frameon=False,
        handlelength=1.6,
        columnspacing=1.6,
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output.with_suffix(".pdf"), transparent=True)
    fig.savefig(args.output.with_suffix(".png"), transparent=True, dpi=320)
    plt.close(fig)


if __name__ == "__main__":
    main()
