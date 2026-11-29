"""Genera instancias sintéticas con clústeres (blobs gaussianos + fondo uniforme).

Es el tipo de dato para el que está pensado el método: zonas densas más puntos
dispersos. La referencia de cada instancia es el mejor tour de LKH (no es un
óptimo demostrado).

Uso:  python scripts/make_synthetic.py data/synthetic
"""
import json
import sys
from pathlib import Path

import numpy as np

from dbscan_huff_tsp import tour_length
from dbscan_huff_tsp.baselines import lkh

# nombre: (n, nº de clústeres, dispersión, fracción de fondo uniforme)
SPECS = {
    "C500": (500, 10, 0.020, 0.10),
    "C1000": (1000, 20, 0.015, 0.10),
    "C2000": (2000, 30, 0.012, 0.15),
}


def generate(name, seed=42):
    n, k, spread, bg = SPECS[name]
    rng = np.random.default_rng([seed, n])
    centers = rng.random((k, 2))
    nb = int(bg * n)
    pts = centers[rng.integers(k, size=n - nb)] + rng.normal(scale=spread, size=(n - nb, 2))
    return np.round(np.vstack([pts, rng.random((nb, 2))]) * 1e5)


def main(out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    best = {}
    for name in SPECS:
        X = generate(name)
        lines = [f"NAME: {name}", "TYPE: TSP", f"DIMENSION: {len(X)}",
                 "EDGE_WEIGHT_TYPE: EUC_2D", "NODE_COORD_SECTION"]
        lines += [f"{i + 1} {int(x)} {int(y)}" for i, (x, y) in enumerate(X)]
        (out / f"{name}.tsp").write_text("\n".join(lines + ["EOF", ""]))
        best[name] = int(tour_length(X, lkh(X, runs=5), rounded=True))
        print(name, len(X), best[name])
    (out / "optima.json").write_text(json.dumps(best, indent=2) + "\n")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "data/synthetic")
