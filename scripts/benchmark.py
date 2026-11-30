"""Benchmark de las metaheurísticas de descomposición (DBSCAN + Huff, SOM + RBF).

Experimentos (columna ``exp`` del CSV):
    main        métodos y referencias, una fila por instancia
    max_exact   sensibilidad al tamaño máximo de clúster resuelto de forma exacta
    huff        sensibilidad al modelo de Huff (lambda y tipo de distancia)
    stochastic  Huff estocástico (sorteo según P_ij), varias semillas
    som         sensibilidad del SOM + RBF (neuronas, umbral de concentración, anchura)
    meta        ciclo de mejora (ventanas exactas y búsqueda local iterada) frente a
                recocido simulado, colonia de hormigas y genético, a igual tiempo
    window      sensibilidad al tamaño de la ventana exacta

Uso:
    python scripts/benchmark.py --data data/tsplib data/synthetic --out results/benchmark.csv
    python scripts/benchmark.py --only SOM --append     # solo los métodos que contienen "SOM"
"""
import argparse
import json
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from dbscan_huff_tsp import DBSCANHuffTSP, tour_length
from dbscan_huff_tsp.baselines import lkh, nearest_neighbor, two_opt
from dbscan_huff_tsp.metaheuristics import ant_colony, memetic_ga, simulated_annealing
from dbscan_huff_tsp.refine import refine
from dbscan_huff_tsp.tsplib import load_tsplib

MAX_EXACT = (5, 8, 12, 16, 25, 40, 60)
LAMBDAS = (1.0, 2.0, 4.0, float("inf"))
N_SEEDS = 30
SOM = dict(join="merge", partition="som_rbf")
SOM_UNITS = (4, 9, 16, 25)
SOM_MIN_HITS = (0.0, 0.5, 1.0)
BUDGET = 0.02          # segundos por nodo para las metaheurísticas a igual tiempo (mínimo 1 s)
META_SEEDS = 3
WINDOWS = (8, 10, 12, 14)
STARTS = (("SOM+RBF", SOM), ("DBSCAN+Huff", dict(join="merge")), ("NN", None))
CLASSIC = {"Recocido simulado": simulated_annealing, "Colonia de hormigas (MMAS)": ant_colony,
           "Genético memético": memetic_ga}


def tasks():
    """Lista de (exp, método, kwargs del solver, pulido 2-opt)."""
    t = [
        ("main", "DBSCAN+Huff (fusión)", dict(join="merge"), False),
        ("main", "DBSCAN+Huff (camino)", dict(join="path"), False),
        ("main", "DBSCAN+Huff (fusión) + 2-opt", dict(join="merge"), True),
        ("main", "SOM+RBF (fusión)", SOM, False),
        ("main", "SOM+RBF (fusión) + 2-opt", SOM, True),
        ("main", "k-means (fusión)", dict(join="merge", partition="kmeans"), False),
        ("main", "NN", None, False),
        ("main", "NN + 2-opt", None, True),
        ("main", "LKH", None, False),
    ]
    for m in MAX_EXACT:
        t.append(("max_exact", "DBSCAN+Huff (fusión)", dict(join="merge", max_exact=m), False))
        t.append(("max_exact", "SOM+RBF (fusión)", dict(**SOM, max_exact=m), False))
        t.append(("max_exact", "k-means (fusión)", dict(join="merge", partition="kmeans", max_exact=m), False))
    for lam in LAMBDAS:
        for dist in ("centroid", "nearest"):
            t.append(("huff", "DBSCAN+Huff (fusión)",
                      dict(join="merge", huff_lambda=lam, huff_dist=dist), False))
    for seed in range(N_SEEDS):
        t.append(("stochastic", "DBSCAN+Huff (fusión), Huff estocástico",
                  dict(join="merge", huff_mode="sample", seed=seed), False))
    for units in SOM_UNITS:
        for hits in SOM_MIN_HITS:
            for width in ("cluster", "common"):
                t.append(("som", "SOM+RBF (fusión)",
                          dict(**SOM, som_units=units, som_min_hits=hits, rbf_width=width), False))
    t.append(("som", "SOM+RBF (camino)", dict(partition="som_rbf", join="path"), False))
    t = [(*x, None) for x in t]
    for name, kw in STARTS:
        t.append(("meta", f"{name} + ventanas", kw, False, dict(kind="windows")))
        for seed in range(META_SEEDS):
            t.append(("meta", f"{name} + ventanas + ILS", kw, False, dict(kind="ils", seed=seed)))
    for name in CLASSIC:
        for seed in range(META_SEEDS):
            t.append(("meta", name, None, False, dict(kind="classic", seed=seed)))
    for w in WINDOWS:
        t.append(("window", "SOM+RBF + ventanas", SOM, False, dict(kind="windows", window=w)))
    return t


_WARM = False


def warm_up():
    """Compila el código numba antes de medir tiempos (una vez por proceso)."""
    global _WARM
    if not _WARM:
        X = np.random.default_rng(0).random((60, 2)) * 1000
        refine(X, nearest_neighbor(X), kicks_per_node=1.0, rounded=True)
        refine(X, nearest_neighbor(X), kicks_per_node=1.0, rounded=False)
        for algo in CLASSIC.values():
            algo(X, 0.05, 0, True)
        _WARM = True


def run(path, ref, exp, method, kw, polish, extra):
    warm_up()
    name, X = load_tsplib(path)
    row = {"exp": exp, "instance": name, "n": len(X), "method": method, "ref": ref}
    budget = max(1.0, BUDGET * len(X))
    t0 = time.perf_counter()
    if extra is not None and extra["kind"] == "classic":
        row.update(seed=extra["seed"], budget=budget)
        tour = CLASSIC[method](X, budget, extra["seed"], True)
    elif extra is not None:
        if kw is None:
            tour = nearest_neighbor(X)
        else:
            tour = DBSCANHuffTSP(**{"max_exact": 12, "round_dist": True, **kw}).solve(X).tour
        ils = extra["kind"] == "ils"
        left = budget - (time.perf_counter() - t0) if ils else None
        window, seed = extra.get("window", 10), extra.get("seed", 0)
        tour, info = refine(X, tour, window, time_limit=left, rounded=True, seed=seed)
        row.update(seed=seed, window=window, budget=budget if ils else None, **info)
    elif kw is not None:
        solver = DBSCANHuffTSP(**{"max_exact": 12, "round_dist": True, **kw})
        res = solver.solve(X)
        tour, st = res.tour, res.stats
        row.update(
            max_exact=solver.max_exact, huff_lambda=solver.huff_lambda,
            huff_dist=solver.huff_dist, seed=solver.seed, som_units=solver.som_units,
            som_min_hits=solver.som_min_hits, rbf_width=solver.rbf_width, leaves=st["leaves"],
            mean_leaf=float(np.mean(st["leaf_sizes"])), leaves_unproven=st["leaves_unproven"],
            noise_frac=st["noise_frac"], partitions=json.dumps(st["partitions"]),
            t_cluster=st["t_cluster"], t_exact=st["t_exact"], max_depth=st["max_depth"],
        )
    elif method == "LKH":
        tour = lkh(X)
    else:
        tour = nearest_neighbor(X)
    if polish:
        tour = two_opt(X, tour, rounded=True)
    row["time"] = time.perf_counter() - t0
    assert sorted(tour.tolist()) == list(range(len(X)))
    row["length"] = tour_length(X, tour, rounded=True)
    row["gap"] = 100.0 * (row["length"] / ref - 1.0)
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", nargs="+", default=["data/tsplib", "data/synthetic"])
    ap.add_argument("--out", default="results/benchmark.csv")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--only", help="solo los métodos cuyo nombre contiene esta expresión regular")
    ap.add_argument("--append", action="store_true",
                    help="conserva del CSV existente las filas de los demás métodos")
    args = ap.parse_args()

    jobs = []
    for d in map(Path, args.data):
        refs = json.loads((d / "optima.json").read_text())
        for name, ref in refs.items():
            for exp, method, kw, polish, extra in tasks():
                if args.only and not re.search(args.only, method):
                    continue
                jobs.append(delayed(run)(d / f"{name}.tsp", ref, exp, method, kw, polish, extra))
    rows = Parallel(n_jobs=args.jobs, verbose=1)(jobs)
    df = pd.DataFrame(rows)
    if args.append and Path(args.out).exists():
        old = pd.read_csv(args.out)
        if args.only:
            old = old[~old.method.str.contains(args.only, regex=True)]
        df = pd.concat([old, df], ignore_index=True)
    df = df.sort_values(["exp", "n", "instance", "method"], kind="stable")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)
    print(f"{len(df)} filas -> {args.out}")


if __name__ == "__main__":
    main()
