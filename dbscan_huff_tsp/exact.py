"""Solvers exactos para los subproblemas pequeños.

Dos motores, ambos con garantía de optimalidad:

* ``held_karp``  -- programación dinámica O(n^2 2^n); se usa hasta ``dp_limit`` nodos.
* ``tsp_milp``   -- programación entera (formulación DFJ con cortes de subtour
  agregados de forma perezosa) resuelta con HiGHS; se usa para clústeres mayores.

Los dos resuelven tanto el tour cerrado como el camino hamiltoniano con
extremos fijos (``start`` -> ``end``), que es lo que necesita la descomposición:
dentro de un clúster se entra por un nodo y se sale por otro.
"""
from __future__ import annotations

import functools
import time

import numpy as np
from scipy import sparse
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse.csgraph import connected_components


def _hk_layers(m: int):
    """Para cada capa (nº de nodos visitados) y cada nodo final k: máscaras que
    contienen a k y la máscara previa (sin k)."""
    masks = np.arange(1 << m, dtype=np.int32)
    pop = np.zeros(1 << m, dtype=np.int8)
    for b in range(m):
        pop += ((masks >> b) & 1).astype(np.int8)
    plan = []
    for p in range(2, m + 1):
        layer = masks[pop == p]
        for k in range(m):
            sel = layer[(layer >> k) & 1 == 1]
            plan.append((k, sel, sel ^ (1 << k)))
    return plan


@functools.lru_cache(maxsize=None)
def _hk_layers_cached(m: int):
    return _hk_layers(m)


def held_karp(D, start: int = 0, end: int | None = None):
    """Held-Karp exacto. Devuelve ``(orden, costo)``.

    ``end is None``  -> tour cerrado que empieza en ``start`` (el costo incluye el regreso).
    ``end`` dado     -> camino hamiltoniano ``start -> end``.
    """
    D = np.asarray(D, dtype=float)
    n = D.shape[0]
    fixed = {start} if end is None else {start, end}
    free = np.array([i for i in range(n) if i not in fixed], dtype=int)
    m = len(free)
    target = start if end is None else end
    if m == 0:
        if end is None:
            return [start], 0.0
        return [start, end], float(D[start, end])

    Dff = D[np.ix_(free, free)]
    dp = np.full((1 << m, m), np.inf)
    par = np.zeros((1 << m, m), dtype=np.int8)
    ar = np.arange(m)
    dp[1 << ar, ar] = D[start, free]
    plan = _hk_layers_cached(m) if m <= 14 else _hk_layers(m)
    for k, sel, prev in plan:
        cand = dp[prev] + Dff[:, k]
        j = cand.argmin(axis=1)
        dp[sel, k] = cand[np.arange(len(sel)), j]
        par[sel, k] = j

    full = (1 << m) - 1
    final = dp[full] + D[free, target]
    k = int(final.argmin())
    cost = float(final[k])
    seq = []
    mask = full
    while True:
        seq.append(k)
        pk = int(par[mask, k])
        mask ^= 1 << k
        if mask == 0:
            break
        k = pk
    seq.reverse()
    order = [start] + [int(free[i]) for i in seq]
    if end is not None:
        order.append(end)
    return order, cost


def _order_cost(D, order, closed: bool) -> float:
    o = np.asarray(order)
    c = float(D[o[:-1], o[1:]].sum())
    if closed:
        c += float(D[o[-1], o[0]])
    return c


def tsp_milp(D, start: int = 0, end: int | None = None, time_limit: float = 60.0):
    """TSP exacto por programación entera (DFJ + cortes de subtour perezosos, HiGHS).

    Devuelve ``(orden, costo, probado_optimo)`` o ``None`` si se agotó el tiempo
    sin llegar a un tour factible.
    """
    D = np.asarray(D, dtype=float)
    n = D.shape[0]
    iu, ju = np.triu_indices(n, 1)
    E = len(iu)
    c = D[iu, ju]
    eid = np.full((n, n), -1, dtype=int)
    eid[iu, ju] = np.arange(E)
    eid[ju, iu] = np.arange(E)
    A_deg = sparse.csr_matrix(
        (np.ones(2 * E), (np.concatenate([iu, ju]), np.tile(np.arange(E), 2))),
        shape=(n, E),
    )
    lb = np.zeros(E)
    ub = np.ones(E)
    if end is not None:
        # Camino start->end  <=>  tour obligado a usar la arista (start, end).
        lb[eid[start, end]] = 1.0

    rows, cols, rhs = [], [], []
    proven = True
    t0 = time.perf_counter()
    while True:
        remaining = time_limit - (time.perf_counter() - t0)
        if remaining <= 0:
            return None
        cons = [LinearConstraint(A_deg, 2, 2)]
        if rhs:
            A_cut = sparse.csr_matrix(
                (np.ones(len(cols)), (rows, cols)), shape=(len(rhs), E)
            )
            cons.append(LinearConstraint(A_cut, -np.inf, np.asarray(rhs, dtype=float)))
        res = milp(
            c,
            constraints=cons,
            integrality=np.ones(E),
            bounds=Bounds(lb, ub),
            options={"mip_rel_gap": 0.0, "time_limit": remaining},
        )
        if res.x is None:
            return None
        if res.status != 0:
            proven = False
        xe = res.x > 0.5
        g = sparse.csr_matrix((np.ones(int(xe.sum())), (iu[xe], ju[xe])), shape=(n, n))
        ncomp, lab = connected_components(g, directed=False)
        if ncomp == 1:
            break
        for comp in range(ncomp):
            S = np.flatnonzero(lab == comp)
            a, b = np.triu_indices(len(S), 1)
            e = eid[S[a], S[b]]
            rows.extend([len(rhs)] * len(e))
            cols.extend(e.tolist())
            rhs.append(len(S) - 1)

    adj = [[] for _ in range(n)]
    for a, b in zip(iu[xe].tolist(), ju[xe].tolist()):
        adj[a].append(b)
        adj[b].append(a)
    order = [start]
    prev, cur = -1, start
    for step in range(n - 1):
        nxt = [v for v in adj[cur] if v != prev]
        if step == 0 and end is not None:
            nxt = [v for v in nxt if v != end] or nxt
        prev, cur = cur, nxt[0]
        order.append(cur)
    if len(set(order)) != n or (end is not None and order[-1] != end):
        return None
    return order, _order_cost(D, order, closed=end is None), proven


def _heuristic_order(D, start: int, end: int | None):
    """Respaldo si el MILP agota su tiempo: vecino más cercano + 2-opt.
    No garantiza optimalidad (se reporta como subproblema no probado)."""
    n = D.shape[0]
    rest = [i for i in range(n) if i != start and i != end]
    order = [start]
    while rest:
        cur = order[-1]
        j = min(rest, key=lambda v: D[cur, v])
        rest.remove(j)
        order.append(j)
    if end is not None:
        order.append(end)
    closed = end is None
    best = _order_cost(D, order, closed)
    improved = True
    while improved:
        improved = False
        for i in range(1, len(order) - 1):
            for j in range(i + 1, len(order) - (0 if closed else 1)):
                cand = order[:i] + order[i : j + 1][::-1] + order[j + 1 :]
                cc = _order_cost(D, cand, closed)
                if cc < best - 1e-9:
                    order, best, improved = cand, cc, True
    return order, best


def solve_exact(D, start: int = 0, end: int | None = None, dp_limit: int = 13,
                time_limit: float = 60.0):
    """Resuelve de forma exacta el subproblema. Devuelve ``(orden, costo, probado_optimo)``."""
    D = np.asarray(D, dtype=float)
    n = D.shape[0]
    if n <= max(dp_limit, 3):
        order, cost = held_karp(D, start, end)
        return order, cost, True
    out = tsp_milp(D, start, end, time_limit=time_limit)
    if out is None:
        order, cost = _heuristic_order(D, start, end)
        return order, cost, False
    return out
