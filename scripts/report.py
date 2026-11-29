"""Tablas (Markdown) y figuras a partir de ``results/benchmark.csv``.

Uso:  python scripts/report.py results/benchmark.csv results
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BLUE, ORANGE, GRAY = "#257de0", "#f47230", "#c2c2c2"
INK, INK2, GRID = "#191919", "#666666", "#e7e7e7"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 12, "text.color": INK,
    "axes.edgecolor": GRAY, "axes.labelcolor": INK2, "xtick.color": INK2,
    "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 1, "axes.axisbelow": True,
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.dpi": 200,
})
OURS = "DBSCAN+Huff (fusión)"
ORDER = [OURS, "DBSCAN+Huff (camino)", "DBSCAN+Huff (fusión) + 2-opt",
         "k-means (fusión)", "NN", "NN + 2-opt", "LKH"]


def md_table(df, fmt="{:.2f}"):
    cols = [df.index.name or ""] + [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |",
             "|" + "|".join(["---"] + ["---:"] * len(df.columns)) + "|"]
    for idx, row in df.astype(object).iterrows():
        cells = [fmt.format(v) if isinstance(v, (float, np.floating)) else str(v) for v in row]
        lines.append("| " + " | ".join([str(idx)] + cells) + " |")
    return "\n".join(lines)


def fig_methods(main, out):
    mean = main.groupby("method")["gap"].mean().sort_values()
    ours = [m.startswith("DBSCAN") for m in mean.index]
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    y = np.arange(len(mean))
    ax.barh(y, mean.values, height=0.5, color=[BLUE if o else GRAY for o in ours])
    for yi, v in zip(y, mean.values):
        ax.text(v + 0.6, yi, f"{v:.1f} %", va="center", color=INK, fontsize=12)
    ax.set_yticks(y, mean.index, color=INK)
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.set_xlim(0, mean.max() * 1.15)
    ax.set_xlabel("Distancia media al óptimo (%), menos es mejor")
    ax.set_title(f"Gap medio por método ({main.instance.nunique()} instancias)", loc="left",
                 fontsize=14, fontweight="bold")
    handles = [plt.Rectangle((0, 0), 1, 1, color=BLUE), plt.Rectangle((0, 0), 1, 1, color=GRAY)]
    ax.legend(handles, ["Método propuesto", "Referencias"], frameon=False, loc="upper right")
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def fig_max_exact(df, out):
    g = df.groupby(["method", "max_exact"]).agg(gap=("gap", "mean"), time=("time", "sum")).reset_index()
    fig, axes = plt.subplots(2, 1, figsize=(7.5, 7.5), sharex=True)
    for ax, col, title, unit in (
        (axes[0], "gap", "Gap medio según el tamaño máximo de clúster exacto", " %"),
        (axes[1], "time", f"Tiempo total de las {df.instance.nunique()} instancias", " s"),
    ):
        for method, color, dy in ((OURS, BLUE, 1), ("k-means (fusión)", ORANGE, -1)):
            d = g[g.method == method].sort_values("max_exact")
            ax.plot(d.max_exact, d[col], "-o", color=color, lw=2, ms=8, mec="white", mew=2,
                    label=method)
            last = d.iloc[-1]
            ax.annotate(f"{last[col]:.1f}{unit}", (last.max_exact, last[col]),
                        xytext=(8, 6 * dy), textcoords="offset points", color=INK,
                        va="bottom" if dy > 0 else "top")
        ax.set_title(title, loc="left", fontsize=13, fontweight="bold")
        ax.set_ylim(0, None)
        ax.margins(x=0.12)
    axes[0].set_ylabel("Gap medio (%)")
    axes[1].set_ylabel("Tiempo (s)")
    axes[1].set_xlabel("max_exact: nodos máximos por clúster resuelto de forma exacta")
    axes[1].set_xticks(sorted(g.max_exact.unique()))
    axes[0].legend(frameon=False, loc="upper right")
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def main(csv, out):
    out = Path(out)
    df = pd.read_csv(csv)
    md = []

    main_ = df[df.exp == "main"]
    order = main_.drop_duplicates("instance").sort_values("n").instance.tolist()
    gap = main_.pivot(index="instance", columns="method", values="gap").loc[order, ORDER]
    gap.insert(0, "n", main_.drop_duplicates("instance").set_index("instance").n.loc[order])
    gap.loc["**media**"] = gap.mean()
    gap["n"] = gap["n"].round().astype(int).astype(object)
    gap.loc["**media**", "n"] = ""
    md += ["## Gap (%) respecto al óptimo, por instancia\n", md_table(gap), ""]

    tm = main_.pivot(index="instance", columns="method", values="time").loc[order, ORDER]
    md += ["## Tiempo (s)\n", md_table(tm.agg(["sum", "max"]).rename(
        index={"sum": f"total ({len(order)} instancias)", "max": "máximo por instancia"})), ""]

    ours = main_[main_.method == OURS].set_index("instance").loc[order]
    st = ours[["n", "leaves", "mean_leaf", "noise_frac", "max_depth", "leaves_unproven", "partitions"]]
    st = st.astype({"leaves": int, "max_depth": int, "leaves_unproven": int})
    md += ["## Estadísticas internas del método (configuración base)\n", md_table(st), ""]

    me = df[df.exp == "max_exact"]
    t = me.groupby(["method", "max_exact"]).agg(
        gap_medio=("gap", "mean"), tiempo_total_s=("time", "sum"),
        hojas_no_probadas=("leaves_unproven", "sum")).reset_index()
    t["max_exact"] = t["max_exact"].astype(int)
    t["hojas_no_probadas"] = t["hojas_no_probadas"].astype(int)
    md += ["## Sensibilidad a `max_exact`\n", md_table(t.set_index("method")), ""]

    hf = df[df.exp == "huff"]
    t = hf.pivot_table(index="huff_lambda", columns="huff_dist", values="gap", aggfunc="mean")
    md += ["## Sensibilidad a Huff: gap medio (%) según lambda y tipo de distancia\n", md_table(t), ""]

    sc = df[df.exp == "stochastic"].groupby("instance")["gap"].agg(["mean", "std", "min", "max"])
    sc = sc.loc[order]
    sc.insert(0, "determinista", ours.gap)
    sc.loc["**media**"] = sc.mean()
    md += ["## Huff estocástico: gap (%) en 30 corridas por instancia\n", md_table(sc), ""]

    (out / "summary.md").write_text("\n".join(md))
    fig_methods(main_, out / "gap_por_metodo.png")
    fig_max_exact(me, out / "gap_vs_max_exact.png")
    print("\n".join(md))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
