"""Render Laplacian projections with a full-space neighborhood audit."""

from __future__ import annotations

import argparse
import colorsys
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from sklearn.manifold import SpectralEmbedding
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import normalize

# Axym house colours: own methods in purple shades, references in grey.
PRIMARY = "#3F007D"
MID = "#6950A3"
GREY_DARK = "#777A80"
INK = "#20232A"
GRID = "#E3E5E8"
# The figure is placed at 0.88\linewidth of main.tex, so the font sizes below
# are the sizes in the paper.
WIDTH = 0.88 * 489.1 / 72.27


def _muted(color, saturation=0.6, lighten=0.04):
    hue, lightness, chroma = colorsys.rgb_to_hls(*mpl.colors.to_rgb(color))
    return colorsys.hls_to_rgb(hue, min(1.0, lightness + lighten), chroma * saturation)


# Digit colours: the categorical tab10 palette with reduced saturation.
MNIST_COLORS = tuple(_muted(color) for color in plt.get_cmap("tab10").colors)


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
            "xtick.minor.width": 0.3,
            "xtick.major.size": 2.5,
            "ytick.major.size": 2.5,
            "xtick.minor.size": 1.5,
            "xtick.major.pad": 2.0,
            "ytick.major.pad": 2.0,
            "grid.color": GRID,
            "grid.linewidth": 0.35,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def _load(path: Path):
    values = np.load(path)
    x = normalize(values["geometry_representations"].astype(np.float64))
    y = values["geometry_labels"].astype(np.int64)
    return x, y


def _embedding(x):
    return SpectralEmbedding(
        n_components=2,
        affinity="nearest_neighbors",
        n_neighbors=20,
        eigen_solver="arpack",
        random_state=1701,
        n_jobs=-1,
    ).fit_transform(x)


def _purity(x, y, ks):
    neighbors = NearestNeighbors(
        n_neighbors=max(ks) + 1,
        metric="cosine",
        n_jobs=-1,
    ).fit(x)
    indices = neighbors.kneighbors(return_distance=False)[:, 1:]
    values = [np.mean(y[indices[:, :k]] == y[:, None]) for k in ks]
    proportions = np.unique(y, return_counts=True)[1] / len(y)
    chance = float(np.sum(proportions**2))
    return np.asarray(values), chance


def _projection_panel(ax, embedding, labels, colors):
    classes = np.unique(labels)
    for color, class_id in zip(colors, classes, strict=True):
        selected = labels == class_id
        ax.scatter(
            embedding[selected, 0],
            embedding[selected, 1],
            s=2.2,
            alpha=0.7,
            color=color,
            linewidths=0,
            rasterized=True,
        )
    ax.set_xlabel("Laplacian coordinate 1")
    ax.set_ylabel("Laplacian coordinate 2")
    ax.set_xticks([])
    ax.set_yticks([])


def _panel_title(ax, label, title=None):
    text = ax.set_title(label, loc="left", fontweight="bold", color=INK, pad=6)
    if title:
        ax.annotate(title, xy=(1, 0), xycoords=text, xytext=(5, 0),
                    textcoords="offset points", va="bottom", color=INK)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mnist", type=Path, required=True)
    parser.add_argument("--cifar", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()

    _style()
    ks = (1, 2, 5, 10, 20, 50)
    datasets = [("MNIST", *_load(arguments.mnist))]
    if arguments.cifar is not None:
        datasets.append(("CIFAR-100", *_load(arguments.cifar)))
    fig, axes = plt.subplots(
        1, len(datasets) + 1, figsize=(WIDTH, 2.2),
        gridspec_kw={"width_ratios": (1.0,) * len(datasets) + (1.15,)},
        layout="constrained",
    )
    fig.get_layout_engine().set(w_pad=0.02, h_pad=0.04, wspace=0.1)
    record = {"neighbors": list(ks)}
    styles = {"MNIST": PRIMARY, "CIFAR-100": MID}
    for index, (name, x, y) in enumerate(datasets):
        classes = np.unique(y)
        if len(classes) > 10:
            # Visualize ten fixed classes; neighborhoods below use all classes.
            shown = np.sort(np.random.default_rng(1701).choice(classes, 10, replace=False))
            selected = np.isin(y, shown)
            embedding_x, embedding_y = x[selected], y[selected]
            title = f"{name} (10 classes)"
        else:
            embedding_x, embedding_y, title = x, y, name
        _projection_panel(axes[index], _embedding(embedding_x), embedding_y, MNIST_COLORS)
        _panel_title(axes[index], "abc"[index], title if len(datasets) > 1 else None)
        purity, chance = _purity(x, y, ks)
        color = styles[name]
        axes[-1].plot(ks, purity, color=color, marker="o", markersize=3.0,
                      linewidth=1.0, label=name, zorder=3)
        axes[-1].axhline(chance, color=GREY_DARK, linewidth=0.7, linestyle=":", zorder=2)
        record[name.lower().replace("-", "")] = {
            "observations": int(len(y)),
            "same_class_fraction": purity.tolist(),
            "class_frequency_chance": chance,
        }
    neighborhood_axis = axes[-1]
    neighborhood_axis.set_xscale("log")
    neighborhood_axis.set_xticks(ks, [str(k) for k in ks])
    neighborhood_axis.set_ylim(0.0, 1.02)
    neighborhood_axis.set_xlabel("Neighbors, k")
    neighborhood_axis.set_ylabel("Same-class neighbor fraction")
    neighborhood_axis.grid(axis="y")
    if len(datasets) > 1:
        fig.legend(loc="outside upper center", ncol=len(datasets), frameon=False)
    _panel_title(neighborhood_axis, "abc"[len(datasets)])

    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(arguments.output.with_suffix(".pdf"), transparent=True, dpi=600)
    fig.savefig(arguments.output.with_suffix(".png"), transparent=True, dpi=320)
    plt.close(fig)
    arguments.output.with_suffix(".json").write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
