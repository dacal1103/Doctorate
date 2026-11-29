"""Benchmark de la metaheurística DBSCAN + Huff + solver exacto.

Experimentos (columna ``exp`` del CSV):
    main        método y referencias, una fila por instancia
    max_exact   sensibilidad al tamaño máximo de clúster resuelto de forma exacta
    huff        sensibilidad al modelo de Huff (lambda y tipo de distancia)
    stochastic  Huff estocástico (sorteo según P_ij), varias semillas

Uso:
    python scripts/benchmark.py --data data/tsplib data/synthetic --out results/benchmark.csv
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from dbscan_huff_tsp import DBSCANHuffTSP, tour_length
from dbscan_huff_tsp.baselines import lkh, nearest_neighbor, two_opt
from dbscan_huff_tsp.tsplib import load_tsplib

MAX_EXACT = (5, 8, 12, 16, 25, 40, 60)
LAMBDAS = (1.0, 2.0, 4.0, float("inf"))
N_SEEDS = 30


def tasks():
    """Lista de (exp, método, kwargs del solver, pulido 2-opt)."""
    t = [
        ("main", "DBSCAN+Huff (fusión)", dict(join="merge"), False),
        ("main", "DBSCAN+Huff (camino)", dict(join="path"), False),
        ("main", "DBSCAN+Huff (fusión) + 2-opt", dict(join="merge"), True),
        ("main", "k-means (fusión)", dict(join="merge", partition="kmeans"), False),
        ("main", "NN", None, False),
        ("main", "NN + 2-opt", None, True),
        ("main", "LKH", None, False),
    ]
    for m in MAX_EXACT:
        t.append(("max_exact", "DBSCAN+Huff (fusión)", dict(join="merge", max_exact=m), False))
        t.append(("max_exact", "k-means (fusión)", dict(join="merge", partition="kmeans", max_exact=m), False))
    for lam in LAMBDAS:
        for dist in ("centroid", "nearest"):
            t.append(("huff", "DBSCAN+Huff (fusión)",
                      dict(join="merge", huff_lambda=lam, huff_dist=dist), False))
    for seed in range(N_SEEDS):
        t.append(("stochastic", "DBSCAN+Huff (fusión), Huff estocástico",
                  dict(join="merge", huff_mode="sample", seed=seed), False))
    return t


def run(path, ref, exp, method, kw, polish):
    name, X = load_tsplib(path)
    row = {"exp": exp, "instance": name, "n": len(X), "method": method, "ref": ref}
    t0 = time.perf_counter()
    if kw is not None:
        solver = DBSCANHuffTSP(**{"max_exact": 12, "round_dist": True, **kw})
        res = solver.solve(X)
        tour, st = res.tour, res.stats
        row.update(
            max_exact=solver.max_exact, huff_lambda=solver.huff_lambda,
            huff_dist=solver.huff_dist, seed=solver.seed, leaves=st["leaves"],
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
    args = ap.parse_args()

    jobs = []
    for d in map(Path, args.data):
        refs = json.loads((d / "optima.json").read_text())
        for name, ref in refs.items():
            for exp, method, kw, polish in tasks():
                jobs.append(delayed(run)(d / f"{name}.tsp", ref, exp, method, kw, polish))
    rows = Parallel(n_jobs=args.jobs, verbose=1)(jobs)
    df = pd.DataFrame(rows).sort_values(["exp", "n", "instance", "method"])
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)
    print(f"{len(df)} filas -> {args.out}")


if __name__ == "__main__":
    main()
