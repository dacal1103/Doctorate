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
from scipy.stats import wilcoxon

BLUE, ORANGE, AQUA, GRAY = "#257de0", "#f47230", "#00b894", "#c2c2c2"
INK, INK2, GRID = "#191919", "#666666", "#e7e7e7"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 12, "text.color": INK,
    "axes.edgecolor": GRAY, "axes.labelcolor": INK2, "xtick.color": INK2,
    "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 1, "axes.axisbelow": True,
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.dpi": 200,
})
DBH, SOM, KM = "DBSCAN+Huff (fusión)", "SOM+RBF (fusión)", "k-means (fusión)"
ORDER = [DBH, "DBSCAN+Huff (camino)", DBH + " + 2-opt", SOM, SOM + " + 2-opt",
         KM, "NN", "NN + 2-opt", "LKH"]
# El color sigue al método en todas las figuras.
SERIES = [(DBH, BLUE), (KM, ORANGE), (SOM, AQUA)]
ILS = "SOM+RBF + ventanas + ILS"
META = ["SOM+RBF + ventanas", "DBSCAN+Huff + ventanas", "NN + ventanas",
        ILS, "DBSCAN+Huff + ventanas + ILS", "NN + ventanas + ILS",
        "Recocido simulado", "Colonia de hormigas (MMAS)", "Genético memético"]


def md_table(df, fmt="{:.2f}"):
    cols = [df.index.name or ""] + [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |",
             "|" + "|".join(["---"] + ["---:"] * len(df.columns)) + "|"]
    for idx, row in df.astype(object).iterrows():
        cells = ["–" if isinstance(v, (float, np.floating)) and np.isnan(v)
                 else fmt.format(v) if isinstance(v, (float, np.floating)) else str(v) for v in row]
        lines.append("| " + " | ".join([str(idx)] + cells) + " |")
    return "\n".join(lines)


def fig_methods(main, out):
    mean = main.groupby("method")["gap"].mean().sort_values()
    ours = [m.startswith(("DBSCAN", "SOM")) for m in mean.index]
    fig, ax = plt.subplots(figsize=(7.5, 5.6))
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
    ax.legend(handles, ["Métodos propuestos", "Referencias"], frameon=False, loc="upper right")
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def fig_meta(mean, out, n_inst):
    mean = mean.sort_values()
    ours = ["ventanas" in m for m in mean.index]
    fig, ax = plt.subplots(figsize=(7.5, 6))
    y = np.arange(len(mean))
    ax.barh(y, mean.values, height=0.5, color=[BLUE if o else GRAY for o in ours])
    for yi, v in zip(y, mean.values):
        ax.text(v + 0.12, yi, f"{v:.2f} %", va="center", color=INK, fontsize=12)
    ax.set_yticks(y, mean.index, color=INK)
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.set_xlim(0, mean.max() * 1.18)
    ax.set_xlabel("Distancia media al óptimo (%), menos es mejor")
    fig.suptitle(f"Gap medio con el ciclo de mejora, a igual tiempo ({n_inst} instancias)",
                 x=0.02, ha="left", fontsize=14, fontweight="bold")
    handles = [plt.Rectangle((0, 0), 1, 1, color=BLUE), plt.Rectangle((0, 0), 1, 1, color=GRAY)]
    ax.legend(handles, ["Ciclo de mejora propuesto", "Referencias"], frameon=False,
              loc="center right")
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(out)
    plt.close(fig)


def fig_max_exact(df, out):
    g = df.groupby(["method", "max_exact"]).agg(gap=("gap", "mean"), time=("time", "sum")).reset_index()
    fig, axes = plt.subplots(2, 1, figsize=(7.5, 8), sharex=True)
    for ax, col, title in (
        (axes[0], "gap", "Gap medio según el tamaño máximo de clúster exacto"),
        (axes[1], "time", f"Tiempo total de las {df.instance.nunique()} instancias"),
    ):
        for method, color in SERIES:
            d = g[g.method == method].sort_values("max_exact")
            ax.plot(d.max_exact, d[col], "-o", color=color, lw=2, ms=8, mec="white", mew=2,
                    label=method)
        ax.set_title(title, loc="left", fontsize=13, fontweight="bold")
        ax.set_ylim(0, None)
    axes[0].set_ylabel("Gap medio (%)")
    axes[1].set_ylabel("Tiempo (s)")
    axes[1].set_xlabel("max_exact: nodos máximos por clúster resuelto de forma exacta")
    axes[1].set_xticks(sorted(g.max_exact.unique()))
    axes[0].legend(frameon=False, loc="lower left")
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

    res = main_.groupby("method").agg(
        gap_medio=("gap", "mean"), gap_min=("gap", "min"), gap_max=("gap", "max"),
        tiempo_total_s=("time", "sum"), tiempo_max_s=("time", "max")).loc[ORDER]
    md += ["## Resumen por método\n", md_table(res), ""]

    for method in (DBH, SOM):
        ours = main_[main_.method == method].set_index("instance").loc[order]
        st = ours[["n", "leaves", "mean_leaf", "noise_frac", "max_depth", "leaves_unproven", "partitions"]]
        st = st.astype({"leaves": int, "max_depth": int, "leaves_unproven": int})
        md += [f"## Estadísticas internas: {method}\n",
               "`noise_frac` es la fracción de nodos reasignados (ruido de DBSCAN con Huff, "
               "o nodos de neuronas disueltas con la función radial).\n", md_table(st), ""]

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

    dbh = main_[main_.method == DBH].set_index("instance").loc[order]
    sc = df[df.exp == "stochastic"].groupby("instance")["gap"].agg(["mean", "std", "min", "max"])
    sc = sc.loc[order]
    sc.insert(0, "determinista", dbh.gap)
    sc.loc["**media**"] = sc.mean()
    md += ["## Huff estocástico: gap (%) en 30 corridas por instancia\n", md_table(sc), ""]

    so = df[(df.exp == "som") & (df.method == SOM)]
    t = so.pivot_table(index="som_units", columns=["som_min_hits", "rbf_width"], values="gap",
                       aggfunc="mean")
    t.columns = [f"min_hits={h:g}, {w}" for h, w in t.columns]
    t.index = t.index.astype(int)
    md += ["## Sensibilidad del SOM + RBF: gap medio (%)\n",
           "Filas: neuronas máximas por nivel. Columnas: umbral de concentración y anchura "
           "de la función radial.\n", md_table(t), ""]
    t = so.pivot_table(index="som_units", columns="som_min_hits", values="noise_frac", aggfunc="mean")
    t.columns = [f"min_hits={h:g}" for h in t.columns]
    t.index = t.index.astype(int)
    md += ["Fracción media de nodos reasignados con la función radial:\n", md_table(t, "{:.3f}"), ""]
    path = df[(df.exp == "som") & (df.method == "SOM+RBF (camino)")].gap.mean()
    md += [f"SOM + RBF con unión por camino (configuración base): gap medio {path:.2f} %.", ""]

    mt = df[df.exp == "meta"]
    if len(mt):
        per = mt.groupby(["instance", "method"]).gap.agg(["mean", "min", "std"]).reset_index()
        tab = per.pivot(index="instance", columns="method", values="mean").loc[order, META]
        tab["LKH"] = main_[main_.method == "LKH"].set_index("instance").gap.loc[order]
        full = tab.copy()
        full.loc["**media**"] = full.mean()
        md += ["## Ciclo de mejora frente a metaheurísticas clásicas, a igual tiempo\n",
               "Gap (%) medio de las corridas de cada instancia. Los métodos con ILS y las tres "
               "metaheurísticas clásicas reciben el mismo tiempo por instancia; `+ ventanas` sin "
               "ILS es determinista y se detiene sola. LKH se muestra como referencia.\n",
               md_table(full), ""]
        tm = mt.groupby(["method", "instance"]).time.mean().groupby("method").sum()
        res = pd.DataFrame({
            "gap_medio": tab[META].mean(),
            "gap_mejor_corrida": per.pivot(index="instance", columns="method", values="min")[META].mean(),
            "desv_entre_corridas": per.pivot(index="instance", columns="method", values="std")[META].mean(),
            "tiempo_total_s": tm.loc[META],
            "corridas_por_instancia": mt.groupby("method").seed.nunique().loc[META],
        })
        md += ["### Resumen\n", md_table(res), ""]
        rows = []
        for m in META:
            if m == ILS:
                continue
            a, b = tab[ILS], tab[m]
            pv = wilcoxon(a, b).pvalue if (a != b).any() else 1.0
            rows.append({"método": m, "gana SOM+RBF+ILS": int((a < b - 1e-9).sum()),
                         "empates": int(((a - b).abs() <= 1e-9).sum()),
                         "pierde": int((a > b + 1e-9).sum()), "p (Wilcoxon)": pv})
        md += [f"### {ILS} contra cada método (prueba de Wilcoxon pareada por instancia)\n",
               md_table(pd.DataFrame(rows).set_index("método"), "{:.4f}"), ""]
        fig_meta(tab.mean(), out / "comparacion_metaheuristicas.png", len(order))

    wd = df[df.exp == "window"]
    if len(wd):
        t = wd.groupby("window").agg(gap_medio=("gap", "mean"), tiempo_total_s=("time", "sum"),
                                     ventanas_resueltas=("windows", "sum"))
        t.index = t.index.astype(int)
        t["ventanas_resueltas"] = t["ventanas_resueltas"].astype(int)
        md += ["## Sensibilidad al tamaño de la ventana exacta (SOM+RBF + ventanas, sin ILS)\n",
               md_table(t), ""]

    (out / "summary.md").write_text("\n".join(md))
    fig_methods(main_, out / "gap_por_metodo.png")
    fig_max_exact(me, out / "gap_vs_max_exact.png")
    print("\n".join(md))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
