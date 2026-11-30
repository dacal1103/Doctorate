"""Ciclo de mejora: reoptimización exacta por ventanas y búsqueda local iterada.

Una *ventana* son los nodos más cercanos a un nodo centro. Se sueltan todas las
aristas del tour que tocan a esos nodos, se deja fijo el resto del tour (los
tramos que quedan fuera se contraen a una arista obligatoria entre sus
extremos) y el pequeño TSP resultante se resuelve de forma exacta con
Held-Karp. Si la reconexión óptima es más corta que la actual, se aplica.
Esto es lo que corrige las fronteras entre clústeres que deja la descomposición.

Se repite sobre todos los nodos hasta que ninguna ventana mejora (óptimo local).
Con ``kicks_per_node > 0`` se añade una búsqueda local iterada: perturbación
local (doble puente sobre un tramo corto), reoptimización de las ventanas
afectadas y aceptación solo si el tour mejora.
"""
from __future__ import annotations

import math
import time

import numpy as np
from numba import njit
from scipy.spatial import cKDTree

# Con menos de 8 nodos casi ninguna ventana cabe: cada tramo exterior ocupa 2 de ellos.
MIN_WINDOW, MAX_WINDOW = 8, 16


@njit(cache=True)
def _dist(xs, ys, a, b, rounded):
    d = math.sqrt((xs[a] - xs[b]) ** 2 + (ys[a] - ys[b]) ** 2)
    if rounded:
        return math.floor(d + 0.5)
    return d


@njit(cache=True)
def _length(xs, ys, tour, rounded):
    n = len(tour)
    s = 0.0
    for i in range(n):
        s += _dist(xs, ys, tour[i], tour[(i + 1) % n], rounded)
    return s


@njit(cache=True)
def _hk_closed(D, k, dp, par, order):
    """Held-Karp: tour cerrado óptimo sobre ``k`` nodos empezando en el 0.
    Escribe el orden en ``order`` y devuelve el costo."""
    m = k - 1
    full = (1 << m) - 1
    for mask in range(1, full + 1):
        for j in range(m):
            dp[mask, j] = np.inf
    for j in range(m):
        dp[1 << j, j] = D[0, j + 1]
    for mask in range(1, full + 1):
        for j in range(m):
            if not (mask >> j) & 1:
                continue
            cur = dp[mask, j]
            if cur == np.inf:
                continue
            for t in range(m):
                if (mask >> t) & 1:
                    continue
                c = cur + D[j + 1, t + 1]
                nm = mask | (1 << t)
                if c < dp[nm, t]:
                    dp[nm, t] = c
                    par[nm, t] = j
    best = np.inf
    bj = 0
    for j in range(m):
        c = dp[full, j] + D[j + 1, 0]
        if c < best:
            best = c
            bj = j
    mask = full
    j = bj
    idx = m
    while True:
        order[idx] = j + 1
        idx -= 1
        pj = par[mask, j]
        mask ^= 1 << j
        if mask == 0:
            break
        j = pj
    order[0] = 0
    return best


@njit(cache=True)
def _search(xs, ys, tour, pos, neigh, kmax, rounded, queue, head, count, in_q,
            dp, par, D, new_tour):
    """Reoptimiza ventanas hasta vaciar la cola. Devuelve ``(mejora total, nº de
    ventanas resueltas)``. ``tour`` y ``pos`` se modifican en el sitio."""
    n = len(tour)
    qmax = min(neigh.shape[1], kmax - 2)
    P = np.empty(kmax, np.int64)
    nodes = np.empty(kmax, np.int64)
    forced = np.zeros(kmax, np.bool_)
    run_a = np.empty(kmax, np.int64)
    run_b = np.empty(kmax, np.int64)
    order = np.empty(kmax, np.int64)
    gain = 0.0
    solved = 0
    while count > 0:
        v = queue[head]
        head = (head + 1) % n
        count -= 1
        in_q[v] = False

        # --- mayor ventana cuyo subproblema cabe en kmax nodos
        q = qmax
        k = 0
        while q >= 3:
            for i in range(q):
                P[i] = pos[neigh[v, i]]
            for i in range(1, q):  # ordenación por inserción
                x = P[i]
                j = i - 1
                while j >= 0 and P[j] > x:
                    P[j + 1] = P[j]
                    j -= 1
                P[j + 1] = x
            k = q
            for i in range(q):
                nxt = P[i + 1] if i < q - 1 else P[0] + n
                gap = nxt - P[i]
                if gap == 2:
                    k += 1
                elif gap > 2:
                    k += 2
            if k <= kmax:
                break
            q -= 1
        if q < 3 or k == q:
            continue

        # --- nodos del subproblema, en el orden actual del tour
        idx = 0
        for i in range(q):
            nodes[idx] = tour[P[i]]
            forced[idx] = False
            idx += 1
            nxt = P[i + 1] if i < q - 1 else P[0] + n
            gap = nxt - P[i]
            if gap == 2:
                nodes[idx] = tour[(P[i] + 1) % n]
                forced[idx] = False
                idx += 1
            elif gap > 2:  # tramo exterior: arista obligatoria entre sus extremos
                nodes[idx] = tour[(P[i] + 1) % n]
                forced[idx] = True
                run_a[idx] = P[i] + 1
                run_b[idx] = nxt - 1
                idx += 1
                nodes[idx] = tour[(nxt - 1) % n]
                forced[idx] = False
                idx += 1

        dmax = 0.0
        for i in range(k):
            D[i, i] = 0.0
            for j in range(i + 1, k):
                d = _dist(xs, ys, nodes[i], nodes[j], rounded)
                D[i, j] = d
                D[j, i] = d
                if d > dmax:
                    dmax = d
        old = 0.0
        for i in range(k):
            if not forced[i]:
                old += D[i, (i + 1) % k]
        big = k * dmax + 1.0
        for i in range(k):
            if forced[i]:
                D[i, i + 1] = -big
                D[i + 1, i] = -big
        _hk_closed(D, k, dp, par, order)
        solved += 1
        new = 0.0
        for t in range(k):
            d = D[order[t], order[(t + 1) % k]]
            if d >= 0.0:
                new += d
        if new >= old - 1e-10 * (1.0 + old):
            continue

        # --- reconstruir el tour expandiendo los tramos exteriores
        w = 0
        for t in range(k):
            u = order[t]
            x = order[(t + 1) % k]
            new_tour[w] = nodes[u]
            w += 1
            if x == u + 1 and forced[u]:
                for p in range(run_a[u] + 1, run_b[u]):
                    new_tour[w] = tour[p % n]
                    w += 1
            elif u == x + 1 and forced[x]:
                for p in range(run_b[x] - 1, run_a[x], -1):
                    new_tour[w] = tour[p % n]
                    w += 1
        if w != n:
            continue
        for i in range(n):
            tour[i] = new_tour[i]
            pos[new_tour[i]] = i
        gain += old - new
        for t in range(k):  # se vuelven a revisar solo los nodos cuyas aristas cambiaron
            u = order[t]
            a = order[(t - 1 + k) % k]
            b = order[(t + 1) % k]
            lo = (u - 1 + k) % k
            hi = (u + 1) % k
            if (a == lo and b == hi) or (a == hi and b == lo):
                continue
            c = nodes[u]
            if not in_q[c]:
                in_q[c] = True
                queue[(head + count) % n] = c
                count += 1
    return gain, solved


@njit(cache=True)
def _descend(xs, ys, tour, pos, neigh, kmax, rounded, queue, in_q, dp, par, D, new_tour):
    """Descenso por ventanas desde todos los nodos, hasta el óptimo local."""
    n = len(tour)
    for i in range(n):
        pos[tour[i]] = i
    solved = 0
    while True:  # se repite la pasada completa hasta que ninguna ventana mejora
        for i in range(n):
            queue[i] = tour[i]
            in_q[tour[i]] = True
        gain, sv = _search(xs, ys, tour, pos, neigh, kmax, rounded, queue, 0, n, in_q,
                           dp, par, D, new_tour)
        solved += sv
        if gain <= 0.0:
            break
    return solved


@njit(cache=True)
def _seed(seed):
    np.random.seed(seed)


@njit(cache=True)
def _kicks(xs, ys, tour, pos, neigh, kmax, rounded, queue, in_q, dp, par, D, new_tour,
           save, buf, n_kicks, seg, cur):
    """``n_kicks`` iteraciones de búsqueda local iterada. Devuelve
    ``(longitud actual, ventanas resueltas, perturbaciones aceptadas)``."""
    n = len(tour)
    L = min(seg, n - 2)
    solved = 0
    accepted = 0
    for _ in range(n_kicks):
        p0 = np.random.randint(n)
        a = 1 + np.random.randint(L - 1)
        b = 1 + np.random.randint(L - 1)
        if a == b:
            continue
        if a > b:
            a, b = b, a
        for i in range(n):
            save[i] = tour[i]
        # doble puente local: ... p0 | B1 (a nodos) | B2 (b-a nodos) | ...  ->  ... p0 | B2 | B1 | ...
        for i in range(b - a):
            buf[i] = tour[(p0 + 1 + a + i) % n]
        for i in range(a):
            buf[b - a + i] = tour[(p0 + 1 + i) % n]
        for i in range(b):
            c = buf[i]
            tour[(p0 + 1 + i) % n] = c
            pos[c] = (p0 + 1 + i) % n
        count = 0
        for off in (0, 1, b - a, b - a + 1, b, b + 1):
            c = tour[(p0 + off) % n]
            if not in_q[c]:
                in_q[c] = True
                queue[count] = c
                count += 1
        _, sv = _search(xs, ys, tour, pos, neigh, kmax, rounded, queue, 0, count, in_q,
                        dp, par, D, new_tour)
        solved += sv
        new = _length(xs, ys, tour, rounded)
        if new < cur - 1e-10 * (1.0 + cur):
            cur = new
            accepted += 1
        else:
            for i in range(n):
                tour[i] = save[i]
                pos[save[i]] = i
    return cur, solved, accepted


def refine(X, tour, window: int = 10, kicks_per_node: float = 0.0, time_limit: float | None = None,
           seg: int = 200, rounded: bool = False, seed: int = 0):
    """Mejora ``tour`` con reoptimización exacta por ventanas.

    window : nº máximo de nodos del subproblema que se resuelve exacto en cada ventana.
    kicks_per_node : perturbaciones de la búsqueda local iterada, por nodo (0 = solo
        el descenso por ventanas hasta el óptimo local).
    time_limit : alternativa a ``kicks_per_node``: perturbar hasta agotar estos segundos
        (contados desde la llamada, descenso inicial incluido).
    seg : longitud máxima (en posiciones del tour) del tramo que altera cada perturbación.

    Devuelve ``(tour, info)``.
    """
    t_start = time.perf_counter()
    X = np.asarray(X, dtype=float)
    tour = np.asarray(tour, dtype=np.int64).copy()
    n = len(tour)
    if not MIN_WINDOW <= window <= MAX_WINDOW:
        raise ValueError(f"window debe estar entre {MIN_WINDOW} y {MAX_WINDOW}")
    info = {"windows": 0, "kicks": 0, "accepted": 0}
    if n <= window:
        return tour, info
    q = min(window - 2, n)
    _, nb = cKDTree(X).query(X, k=q)
    nb = nb.reshape(n, q).astype(np.int64)
    for v in range(n):  # el propio nodo va primero (puede no serlo si hay duplicados)
        if nb[v, 0] != v:
            row = [v] + [c for c in nb[v] if c != v]
            nb[v] = row[:q]
    xs, ys = np.ascontiguousarray(X[:, 0]), np.ascontiguousarray(X[:, 1])
    pos = np.empty(n, np.int64)
    queue = np.empty(n, np.int64)
    in_q = np.zeros(n, np.bool_)
    dp = np.empty((1 << (window - 1), window - 1), np.float64)
    par = np.zeros((1 << (window - 1), window - 1), np.int64)
    D = np.empty((window, window), np.float64)
    new_tour = np.empty(n, np.int64)
    state = (xs, ys, tour, pos, nb, window, rounded, queue, in_q, dp, par, D, new_tour)
    info["windows"] = int(_descend(*state))

    L = min(seg, n - 2)
    if L >= 3 and (kicks_per_node > 0 or time_limit is not None):
        _seed(seed)
        save = np.empty(n, np.int64)
        buf = np.empty(L, np.int64)
        cur = _length(xs, ys, tour, rounded)
        remaining = int(round(kicks_per_node * n)) if time_limit is None else -1
        chunk = 50
        while remaining != 0:
            if time_limit is not None and time.perf_counter() - t_start >= time_limit:
                break
            k = chunk if remaining < 0 else min(chunk, remaining)
            cur, sv, acc = _kicks(*state, save, buf, k, seg, cur)
            info["windows"] += int(sv)
            info["kicks"] += k
            info["accepted"] += int(acc)
            if remaining > 0:
                remaining -= k
    return tour, info
