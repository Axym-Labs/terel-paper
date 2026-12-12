"""Render downstream quality and the most informative matched effects."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

# Axym house colours: own methods in purple shades, every comparison in grey.
PRIMARY = "#3F007D"
MID = "#6950A3"
GREY = "#BDBDBD"
GREY_DARK = "#777A80"
INK = "#20232A"
GRID = "#E3E5E8"
# \linewidth of main.tex (letter paper, 2.2 cm margins); the figure is placed at
# this width, so the font sizes below are the sizes in the paper.
WIDTH = 489.1 / 72.27


def _style() -> None:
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


def _panel_label(ax, label, title=None) -> None:
    text = ax.set_title(label, loc="left", fontweight="bold", color=INK, pad=6)
    if title:
        ax.annotate(title, xy=(1, 0), xycoords=text, xytext=(5, 0),
                    textcoords="offset points", va="bottom", color=INK)


def _rows_axis(ax, labels, colors, *, xlabel, xlim, span) -> None:
    y = np.arange(len(labels))[::-1]
    ax.set_yticks(y, labels)
    for tick, color in zip(ax.get_yticklabels(), colors, strict=True):
        tick.set_color(INK if color in (GREY, GREY_DARK) else color)
    ax.tick_params(axis="y", length=0, pad=4)
    ax.spines["left"].set_visible(False)
    ax.grid(axis="y")
    centre = (len(labels) - 1) / 2
    ax.set_ylim(centre - span / 2, centre + span / 2)
    ax.set_xlim(*xlim)
    ax.set_xlabel(xlabel)


def _point_rows(ax, rows, *, xlabel, xlim, span) -> None:
    y = np.arange(len(rows))[::-1]
    for position, (_, summary, color) in zip(y, rows, strict=True):
        mean = 100.0 * summary["mean"]
        sd = 100.0 * summary["sample_sd"]
        ax.errorbar(
            mean, position, xerr=sd, color=color, marker="o", markersize=3.6,
            linewidth=0.9, capsize=1.6, capthick=0.9, zorder=3,
        )
    _rows_axis(ax, [row[0] for row in rows], [row[2] for row in rows],
               xlabel=xlabel, xlim=xlim, span=span)


def _difference_rows(ax, rows, *, xlabel, xlim, span) -> None:
    y = np.arange(len(rows))[::-1]
    for position, (_, mean, low, high, color) in zip(y, rows, strict=True):
        ax.errorbar(
            100.0 * mean,
            position,
            xerr=np.array([[100.0 * (mean - low)], [100.0 * (high - mean)]]),
            color=color, marker="o", markersize=3.6,
            linewidth=0.9, capsize=1.6, capthick=0.9, zorder=3,
        )
    ax.axvline(0.0, color=GREY_DARK, linewidth=0.5, zorder=1)
    _rows_axis(ax, [row[0] for row in rows], [INK for _ in rows],
               xlabel=xlabel, xlim=xlim, span=span)


def _limits(values, pad):
    low, high = min(values), max(values)
    span = max(high - low, 1e-6)
    return low - pad * span, high + pad * span


def _dataset_rows(axes, data, name, *, label_offset, titled):
    methods = data["methods"]
    primary_rows = (
        ("Supervised offline", methods["supervised-offline"]["accuracy"], GREY),
        ("TeReL-Offline", methods["terel-offline"]["accuracy"], MID),
        ("Layer-local SupCon", methods["layer-local-supcon"]["accuracy"], GREY),
        ("TeReL", methods["terel"]["accuracy"], PRIMARY),
        ("Random encoder", methods["random"]["accuracy"], GREY),
        ("Linear input", methods["supervised-linear"]["accuracy"], GREY),
        ("Batch SFA", methods["batch-sfa"]["accuracy"], GREY),
        ("Incremental SFA", methods["incremental-sfa"]["accuracy"], GREY),
    )
    span = len(primary_rows) + 0.2
    accuracies = [100 * row[1]["mean"] for row in primary_rows]
    _point_rows(
        axes[0], primary_rows, xlabel=f"{name} accuracy (%)",
        xlim=_limits(accuracies, 0.08), span=span,
    )

    shuffled = data["contrasts"]["terel-minus-shuffled-order"]
    no_temporal = data["contrasts"]["terel-minus-no-temporal"]
    mechanism_rows = (
        ("Shuffled order", -shuffled["mean_difference"], -shuffled["student_t_ci95_high"],
         -shuffled["student_t_ci95_low"], PRIMARY),
        ("No temporal term", -no_temporal["mean_difference"],
         -no_temporal["student_t_ci95_high"], -no_temporal["student_t_ci95_low"], PRIMARY),
    )
    ends = [100 * v for row in mechanism_rows for v in row[2:4]] + [0.0]
    _difference_rows(
        axes[1], mechanism_rows, xlabel=f"{name} accuracy change from TeReL (points)",
        xlim=_limits(ends, 0.12), span=span,
    )
    for offset, ax in enumerate(axes):
        _panel_label(ax, "abcd"[label_offset + offset], name if titled else None)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", type=Path, required=True, help="MNIST analysis JSON")
    parser.add_argument("--cifar", type=Path, help="CIFAR-100 analysis JSON")
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()

    _style()
    datasets = [("MNIST", json.loads(arguments.summary.read_text())["mnist"])]
    if arguments.cifar is not None:
        datasets.append(("CIFAR-100", json.loads(arguments.cifar.read_text())["cifar100"]))
    fig, axes = plt.subplots(
        len(datasets), 2,
        figsize=(WIDTH, 2.45 * len(datasets)),
        gridspec_kw={"width_ratios": (1.1, 1.0)},
        layout="constrained",
        squeeze=False,
    )
    fig.get_layout_engine().set(w_pad=0.02, h_pad=0.04, wspace=0.12, hspace=0.12)
    for row, (name, data) in enumerate(datasets):
        _dataset_rows(axes[row], data, name, label_offset=2 * row, titled=len(datasets) > 1)

    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(arguments.output.with_suffix(".pdf"), transparent=True)
    fig.savefig(arguments.output.with_suffix(".png"), transparent=True, dpi=320)
    plt.close(fig)


if __name__ == "__main__":
    main()
