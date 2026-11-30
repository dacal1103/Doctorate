"""Metaheurística de descomposición recursiva para el TSP: DBSCAN + Huff + solver exacto.

Idea:
    1. DBSCAN sobre los nodos.
    2. Los puntos que quedan fuera (ruido) se asignan a un clúster con el modelo de Huff.
    3. Cada clúster: si es lo bastante pequeño se resuelve con un solver exacto;
       si es demasiado grande, se vuelve a hacer clustering sobre él (recursión).

Para unir los clústeres en un solo tour hay dos variantes (parámetro ``join``):
    * ``"merge"`` (por defecto): cada clúster hoja se resuelve como tour cerrado
      óptimo y los tours se fusionan quitando una arista de cada uno y
      reconectándolos de la forma más barata.
    * ``"path"``: el orden de visita de los clústeres se obtiene resolviendo un TSP
      sobre sus centroides; entre clústeres consecutivos se conecta el par de nodos
      más cercano (nodo de entrada y de salida de cada clúster) y dentro de cada
      clúster se resuelve el camino hamiltoniano óptimo entrada -> salida.
"""
from __future__ import annotations

import sys
import time
from dataclasses import dataclass, field

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist

from .clustering import partition_dbscan_huff, partition_kmeans, partition_som_rbf
from .exact import solve_exact
from .refine import refine


def tour_length(X, tour, rounded: bool = False) -> float:
    """Longitud del tour cerrado. ``rounded=True`` usa la métrica EUC_2D de TSPLIB."""
    P = np.asarray(X, dtype=float)[np.asarray(tour)]
    d = np.hypot(*(P - np.roll(P, -1, axis=0)).T)
    if rounded:
        d = np.floor(d + 0.5)
    return float(d.sum())


def _closest_pair(XA, XB):
    """Índices (i, j) del par más cercano entre dos conjuntos de puntos."""
    if len(XA) * len(XB) <= 250_000:
        D = cdist(XA, XB)
        i, j = np.unravel_index(D.argmin(), D.shape)
        return int(i), int(j)
    d, j = cKDTree(XB).query(XA)
    i = int(d.argmin())
    return i, int(j[i])


def _best_merge(X, A, B, tree, n_neighbors: int = 8):
    """Mejor fusión de los tours cíclicos ``A`` y ``B``: quitar la arista
    (A[i], A[i+1]) y la (B[j], B[j+1]) y reconectar. Devuelve ``(costo, i, j, rev)``;
    ``rev`` indica que ``B`` se recorre en sentido inverso. Solo se evalúan aristas
    de ``A`` incidentes a los vecinos más cercanos de cada nodo de ``B``."""
    nA, nB = len(A), len(B)
    K = min(n_neighbors, nA)
    _, nn = tree.query(X[B], k=K)
    nn = nn.reshape(nB, K)
    jb = np.arange(nB)[:, None]
    best = (np.inf, 0, 0, False)

    def dist(u, v):
        return np.hypot(X[u, 0] - X[v, 0], X[u, 1] - X[v, 1])

    for di in (-1, 0):
        i = (nn + di) % nA
        a0, a1 = A[i], A[(i + 1) % nA]
        dA = dist(a0, a1)
        for dj in (-1, 0):
            j = np.broadcast_to((jb + dj) % nB, i.shape)
            b0, b1 = B[j], B[(j + 1) % nB]
            base = -dA - dist(b0, b1)
            for rev, cost in ((False, dist(a0, b1) + dist(b0, a1) + base),
                              (True, dist(a0, b0) + dist(b1, a1) + base)):
                k = int(cost.argmin())
                c = float(cost.flat[k])
                if c < best[0]:
                    best = (c, int(i.flat[k]), int(j.flat[k]), rev)
    return best


@dataclass
class Result:
    tour: np.ndarray
    length: float
    stats: dict = field(default_factory=dict)


class DBSCANHuffTSP:
    """Descomposición recursiva DBSCAN + Huff + solver exacto.

    Parámetros
    ----------
    max_exact : tamaño máximo de clúster que se resuelve de forma exacta; por
        encima de ese tamaño el clúster se vuelve a partir.
    dp_limit : hasta este tamaño el solver exacto es Held-Karp; por encima, MILP.
    min_samples, max_frac : parámetros de DBSCAN (eps es adaptativo, ver
        ``partition_dbscan_huff``).
    huff_lambda, huff_alpha, huff_dist, huff_mode : modelo de Huff.
    partition : ``"dbscan_huff"``, ``"som_rbf"`` (SOM + función radial) o ``"kmeans"``
        (referencia).
    som_units : nº máximo de neuronas del SOM en cada nivel (``partition="som_rbf"``).
    som_min_hits : una neurona es una "concentración" si tiene al menos esta fracción
        del número medio de nodos por neurona; las demás se disuelven.
    rbf_width : anchura de la función radial con la que se reasignan los nodos de las
        neuronas disueltas (``"cluster"`` o ``"common"``).
    window : si es > 0, tras construir el tour se aplica el ciclo de mejora: se
        reoptimizan de forma exacta ventanas de hasta ``window`` nodos (ver ``refine``).
    kicks_per_node, time_limit, kick_segment : búsqueda local iterada sobre ese ciclo;
        ``time_limit`` es el tiempo total del método, construcción incluida.
    join : ``"merge"`` o ``"path"``; cómo se unen los clústeres (ver arriba).
    round_dist : resolver los subproblemas con distancias redondeadas (TSPLIB EUC_2D).
    """

    def __init__(self, max_exact: int = 12, dp_limit: int = 13, min_samples: int = 4,
                 max_frac: float = 0.75, huff_lambda: float = 2.0, huff_alpha: float = 1.0,
                 huff_dist: str = "centroid", huff_mode: str = "argmax",
                 partition: str = "dbscan_huff", round_dist: bool = False,
                 join: str = "merge", milp_time_limit: float = 60.0, seed: int = 0,
                 som_units: int = 9, som_min_hits: float = 0.5, rbf_width: str = "cluster",
                 window: int = 0, kicks_per_node: float = 0.0, time_limit: float | None = None,
                 kick_segment: int = 200):
        if max_exact < 3:
            raise ValueError("max_exact debe ser >= 3")
        self.max_exact = max_exact
        self.dp_limit = dp_limit
        self.min_samples = min_samples
        self.max_frac = max_frac
        self.huff_lambda = huff_lambda
        self.huff_alpha = huff_alpha
        self.huff_dist = huff_dist
        self.huff_mode = huff_mode
        self.partition = partition
        self.round_dist = round_dist
        self.milp_time_limit = milp_time_limit
        self.seed = seed
        self.join = join
        self.som_units = som_units
        self.som_min_hits = som_min_hits
        self.rbf_width = rbf_width
        self.window = window
        self.kicks_per_node = kicks_per_node
        self.time_limit = time_limit
        self.kick_segment = kick_segment

    # ------------------------------------------------------------------ API
    def solve(self, coords) -> Result:
        X = np.asarray(coords, dtype=float)
        n = len(X)
        self._rng = np.random.default_rng(self.seed)
        self._st = {
            "n": n, "leaves": 0, "leaf_sizes": [], "leaves_unproven": 0,
            "partitions": {}, "noise_points": 0, "partition_points": 0,
            "endpoint_splits": 0, "max_depth": 0, "t_cluster": 0.0, "t_exact": 0.0,
        }
        sys.setrecursionlimit(max(sys.getrecursionlimit(), 20_000))
        t0 = time.perf_counter()
        if self.join == "path":
            tour = self._route(X, np.arange(n), None, None, 0, True)
        elif self.join == "merge":
            tour = self._tour_merge(X, np.arange(n), 0)
        else:
            raise ValueError(f"join desconocido: {self.join}")
        tour = np.asarray(tour, dtype=int)
        st = self._st
        st["t_build"] = time.perf_counter() - t0
        if self.window:  # ciclo de mejora: ventanas exactas (+ búsqueda local iterada)
            left = None if self.time_limit is None else max(0.0, self.time_limit - st["t_build"])
            tour, info = refine(X, tour, self.window, self.kicks_per_node, left,
                                self.kick_segment, self.round_dist, self.seed)
            st.update(info)
        if len(tour) != n or len(np.unique(tour)) != n:
            raise RuntimeError("el tour construido no es una permutación válida")
        st["time"] = time.perf_counter() - t0
        st["noise_frac"] = st["noise_points"] / max(1, st["partition_points"])
        return Result(tour, tour_length(X, tour, self.round_dist), st)

    # ------------------------------------------------------------ recursión
    def _route(self, X, idx, s, t, depth, real):
        """Ordena los nodos ``idx`` de ``X``. Con ``s``/``t`` dados devuelve un camino
        ``s -> t``; con ``None`` un tour cerrado. ``real`` distingue nodos del
        problema (True) de centroides de un nivel superior (False)."""
        st = self._st
        st["max_depth"] = max(st["max_depth"], depth)
        n = len(idx)
        if n == 1:
            return [int(idx[0])]
        if n == 2 and s is not None:
            return [int(s), int(t)]
        P = X[idx]
        if n <= self.max_exact:
            return self._solve_leaf(P, idx, s, t, real)
        if np.ptp(P, axis=0).max() == 0:  # todos los puntos coinciden: cualquier orden es óptimo
            mid = [int(i) for i in idx if i != s and i != t]
            return ([] if s is None else [int(s)]) + mid + ([] if t is None else [int(t)])

        # ---- 1) partición: DBSCAN + Huff
        groups = self._partition(P, idx, real)

        # ---- 2) si entrada y salida cayeron en el mismo grupo, ese grupo se divide
        first = last = None
        if s is not None:
            where = {int(v): g for g, grp in enumerate(groups) for v in grp}
            first, last = where[int(s)], where[int(t)]
            if first == last:
                grp = groups[first]
                to_t = np.hypot(*(X[grp] - X[t]).T) < np.hypot(*(X[grp] - X[s]).T)
                to_t[grp == s] = False
                to_t[grp == t] = True
                groups[first] = grp[~to_t]
                groups.append(grp[to_t])
                last = len(groups) - 1
                if real:
                    st["endpoint_splits"] += 1

        # ---- 3) orden de visita de los grupos (TSP sobre centroides)
        k = len(groups)
        cent = np.vstack([X[g].mean(axis=0) for g in groups])
        order = self._route(cent, np.arange(k), first, last, depth + 1, False)
        G = [groups[g] for g in order]

        # ---- 4) nodos de entrada/salida: par más cercano entre grupos consecutivos
        entry = [None] * k
        exit_ = [None] * k
        if s is not None:
            entry[0], exit_[-1] = int(s), int(t)
        for a in range(k if s is None else k - 1):
            b = (a + 1) % k
            A, B = G[a], G[b]
            if len(A) > 1 and entry[a] is not None:
                A = A[A != entry[a]]
            if len(B) > 1 and exit_[b] is not None:
                B = B[B != exit_[b]]
            i, j = _closest_pair(X[A], X[B])
            exit_[a], entry[b] = int(A[i]), int(B[j])

        # ---- 5) resolver cada grupo (exacto si es pequeño; si no, recursión)
        out = []
        for g, e, x in zip(G, entry, exit_):
            out.extend(self._route(X, g, e, x, depth + 1, real))
        return out

    def _partition(self, P, idx, real):
        st = self._st
        n = len(idx)
        t0 = time.perf_counter()
        if self.partition == "dbscan_huff":
            lab, info = partition_dbscan_huff(
                P, self.min_samples, self.max_frac, self.huff_lambda, self.huff_alpha,
                self.huff_dist, self.huff_mode, self._rng, self.seed)
        elif self.partition == "som_rbf":
            lab, info = partition_som_rbf(
                P, min(self.som_units, -(-n // self.max_exact)), self.som_min_hits,
                self.rbf_width, self.seed)
        elif self.partition == "kmeans":
            lab, info = partition_kmeans(P, min(self.max_exact, -(-n // self.max_exact)), self.seed)
        else:
            raise ValueError(f"partition desconocida: {self.partition}")
        st["t_cluster"] += time.perf_counter() - t0
        if real:
            st["partitions"][info["method"]] = st["partitions"].get(info["method"], 0) + 1
            st["noise_points"] += info["noise"]
            st["partition_points"] += n
        return [idx[lab == g] for g in range(int(lab.max()) + 1)]

    # ------------------------------------------- unión por fusión de tours
    def _tour_merge(self, X, idx, depth):
        """Variante ``join="merge"``: cada clúster hoja se resuelve como tour cerrado
        óptimo y los tours hermanos se fusionan (se quita una arista de cada uno
        y se reconectan de la forma más barata)."""
        st = self._st
        st["max_depth"] = max(st["max_depth"], depth)
        n = len(idx)
        if n == 1:
            return [int(idx[0])]
        P = X[idx]
        if n <= self.max_exact:
            return self._solve_leaf(P, idx, None, None, True)
        if np.ptp(P, axis=0).max() == 0:
            return [int(i) for i in idx]
        groups = self._partition(P, idx, True)
        tours = [np.asarray(self._tour_merge(X, g, depth + 1)) for g in groups]
        t0 = time.perf_counter()
        tours.sort(key=len, reverse=True)
        cur, rest = tours[0], tours[1:]
        while rest:
            tree = cKDTree(X[cur])
            best = None
            for r, B in enumerate(rest):
                cand = _best_merge(X, cur, B, tree)
                if best is None or cand[0] < best[0]:
                    best = (*cand, r)
            _, i, j, rev, r = best
            B = rest.pop(r)
            seg = np.concatenate([B[j + 1:], B[:j + 1]])
            cur = np.concatenate([cur[:i + 1], seg[::-1] if rev else seg, cur[i + 1:]])
        st["t_merge"] = st.get("t_merge", 0.0) + time.perf_counter() - t0
        return [int(v) for v in cur]

    def _solve_leaf(self, P, idx, s, t, real):
        st = self._st
        t0 = time.perf_counter()
        D = cdist(P, P)
        if real and self.round_dist:
            D = np.floor(D + 0.5)
        pos = {int(v): i for i, v in enumerate(idx)}
        start = 0 if s is None else pos[int(s)]
        end = None if t is None else pos[int(t)]
        order, _, proven = solve_exact(D, start, end, self.dp_limit, self.milp_time_limit)
        st["t_exact"] += time.perf_counter() - t0
        if real:
            st["leaves"] += 1
            st["leaf_sizes"].append(len(idx))
            st["leaves_unproven"] += 0 if proven else 1
        return [int(idx[i]) for i in order]
