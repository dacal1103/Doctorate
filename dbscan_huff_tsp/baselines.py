"""Métodos de referencia para comparar: vecino más cercano, 2-opt y LKH."""
from __future__ import annotations

import math

import numpy as np
from scipy.spatial import cKDTree


def nearest_neighbor(X, start: int = 0):
    X = np.asarray(X, dtype=float)
    n = len(X)
    left = np.ones(n, dtype=bool)
    tour = [start]
    left[start] = False
    cur = start
    for _ in range(n - 1):
        d = np.hypot(*(X - X[cur]).T)
        d[~left] = np.inf
        cur = int(d.argmin())
        left[cur] = False
        tour.append(cur)
    return np.asarray(tour)


def two_opt(X, tour, n_neighbors: int = 8, rounded: bool = False):
    """Búsqueda local 2-opt con listas de vecinos y bits 'don't look'."""
    X = np.asarray(X, dtype=float)
    n = len(tour)
    if n < 5:
        return np.asarray(tour)
    xs, ys = X[:, 0].tolist(), X[:, 1].tolist()
    if rounded:
        def d(a, b):
            return float(int(math.hypot(xs[a] - xs[b], ys[a] - ys[b]) + 0.5))
    else:
        def d(a, b):
            return math.hypot(xs[a] - xs[b], ys[a] - ys[b])

    _, nb = cKDTree(X).query(X, k=min(n_neighbors + 1, n))
    neigh = [[int(v) for v in row if v != i] for i, row in enumerate(nb)]
    tour = [int(v) for v in tour]
    pos = [0] * n
    for i, c in enumerate(tour):
        pos[c] = i
    dlb = [False] * n

    def reverse(i, j):
        """Invierte el segmento cíclico i..j (el lado más corto del ciclo)."""
        length = (j - i) % n + 1
        if 2 * length > n:
            i, j = (j + 1) % n, (i - 1) % n
            length = n - length
        for _ in range(length // 2):
            a, b = tour[i], tour[j]
            tour[i], tour[j] = b, a
            pos[b], pos[a] = i, j
            i = (i + 1) % n
            j = (j - 1) % n

    improved = True
    while improved:
        improved = False
        for a in range(n):
            if dlb[a]:
                continue
            found = False
            for direction in (1, -1):
                b = tour[(pos[a] + direction) % n]
                dab = d(a, b)
                for c in neigh[a]:
                    dac = d(a, c)
                    if dac >= dab:
                        break
                    e = tour[(pos[c] + direction) % n]
                    if c == b or e == a:
                        continue
                    if dac + d(b, e) - dab - d(c, e) < -1e-9:
                        if direction == 1:
                            reverse(pos[b], pos[c])
                        else:
                            reverse(pos[a], pos[e])
                        dlb[a] = dlb[b] = dlb[c] = dlb[e] = False
                        found = improved = True
                        break
                if found:
                    break
            if not found:
                dlb[a] = True
    return np.asarray(tour)


def lkh(X, runs: int = 1):
    """LKH (estado del arte) vía ``elkai``; usa la métrica EUC_2D redondeada."""
    import elkai

    X = np.asarray(X, dtype=float)
    cities = {str(i): (float(x), float(y)) for i, (x, y) in enumerate(X)}
    tour = elkai.Coordinates2D(cities).solve_tsp(runs=runs)
    return np.asarray([int(c) for c in tour[:-1]])
