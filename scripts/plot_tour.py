"""Dibuja el primer nivel de la descomposición y el tour final.

Uso:
    python scripts/plot_tour.py data/synthetic/C500.tsp results/tour_C500.png
    python scripts/plot_tour.py data/synthetic/C500.tsp results/tour_C500_som.png som_rbf
"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial import ConvexHull
from sklearn.cluster import DBSCAN

from dbscan_huff_tsp import DBSCANHuffTSP, tour_length
from dbscan_huff_tsp.clustering import partition_dbscan_huff, partition_som_rbf, train_som
from dbscan_huff_tsp.tsplib import load_tsplib

BLUE, ORANGE, GRAY, INK, INK2 = "#257de0", "#f47230", "#c2c2c2", "#191919", "#666666"


def first_level(X, partition, solver):
    """Etiquetas finales, máscara de nodos reasignados y textos de la leyenda."""
    if partition == "dbscan_huff":
        lab, info = partition_dbscan_huff(X)
        raw = DBSCAN(eps=info["eps"], min_samples=info["min_samples"]).fit(X).labels_
        return lab, raw == -1, "En un clúster de DBSCAN", "Ruido, asignado con Huff", None
    units = min(solver.som_units, -(-len(X) // solver.max_exact))
    lab, _ = partition_som_rbf(X, units, solver.som_min_hits, solver.rbf_width)
    W, bmu = train_som(X, units)
    hits = np.bincount(bmu, minlength=len(W))
    moved = hits[bmu] < max(1.0, solver.som_min_hits * len(X) / len(W))
    return (lab, moved, "En una concentración del SOM",
            "De una neurona disuelta, asignado con la función radial", W)


def main(path, out, partition="dbscan_huff"):
    path = Path(path)
    name, X = load_tsplib(path)
    ref = json.loads((path.parent / "optima.json").read_text())[name]
    solver = DBSCANHuffTSP(partition=partition, round_dist=True)
    lab, moved, txt_in, txt_moved, W = first_level(X, partition, solver)
    res = solver.solve(X)
    gap = 100 * (tour_length(X, res.tour, True) / ref - 1)

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 12, "text.color": INK})
    fig, axes = plt.subplots(2, 1, figsize=(7.5, 14))
    ax = axes[0]
    for g in range(lab.max() + 1):
        P = X[(lab == g) & ~moved]
        if len(P) >= 3 and np.ptp(P, axis=0).min() > 0:
            h = ConvexHull(P).vertices
            ax.plot(*P[np.r_[h, h[0]]].T, color=GRAY, lw=1)
        if len(P):
            c = P.mean(axis=0)
            for q in X[moved & (lab == g)]:
                ax.plot([q[0], c[0]], [q[1], c[1]], color=ORANGE, lw=0.6, alpha=0.45)
    ax.scatter(*X[~moved].T, s=14, color=BLUE, edgecolors="white", linewidths=0.4,
               label=f"{txt_in} ({(~moved).sum()})")
    ax.scatter(*X[moved].T, s=22, color=ORANGE, edgecolors="white", linewidths=0.4,
               label=f"{txt_moved} ({moved.sum()})")
    if W is not None:
        ax.scatter(*W.T, s=90, facecolors="none", edgecolors=INK, linewidths=1.6, zorder=4,
                   label=f"Neuronas del SOM ({len(W)})")
    ax.set_title(f"{name}: primer nivel, {lab.max() + 1} grupos", loc="left",
                 fontsize=14, fontweight="bold")
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.01), ncol=1)

    ax = axes[1]
    t = np.r_[res.tour, res.tour[0]]
    ax.plot(*X[t].T, color=BLUE, lw=1.2, solid_joinstyle="round")
    ax.scatter(*X.T, s=5, color=INK, zorder=3)
    ax.set_title(f"Tour final: {gap:.1f} % sobre la referencia", loc="left",
                 fontsize=14, fontweight="bold")
    for ax in axes:
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)
    fig.tight_layout()
    fig.savefig(out, dpi=200, facecolor="white")


if __name__ == "__main__":
    main(*sys.argv[1:4])
