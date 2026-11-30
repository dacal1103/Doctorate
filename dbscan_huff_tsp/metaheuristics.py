"""Metaheurísticas clásicas de referencia, con límite de tiempo.

* ``simulated_annealing`` -- recocido simulado con movimientos 2-opt sobre listas
  de vecinos y enfriamiento geométrico ajustado al tiempo disponible.
* ``ant_colony``          -- MAX-MIN Ant System (Stützle y Hoos) con listas de
  candidatos y búsqueda local en cada hormiga.
* ``memetic_ga``          -- genético de estado estacionario: torneo, cruce OX,
  mutación de doble puente y búsqueda local en cada hijo.

La búsqueda local común es 2-opt + Or-opt con listas de vecinos y bits
"don't look". Todo el trabajo pesado está compilado con numba.
"""
from __future__ import annotations

import math
import time

import numpy as np
from numba import njit
from scipy.spatial import cKDTree


@njit(cache=True)
def _d(xs, ys, a, b, rounded):
    d = math.sqrt((xs[a] - xs[b]) ** 2 + (ys[a] - ys[b]) ** 2)
    if rounded:
        return math.floor(d + 0.5)
    return d


@njit(cache=True)
def _tour_len(xs, ys, tour, rounded):
    n = len(tour)
    s = 0.0
    for i in range(n):
        s += _d(xs, ys, tour[i], tour[(i + 1) % n], rounded)
    return s


@njit(cache=True)
def _set_pos(tour, pos):
    for i in range(len(tour)):
        pos[tour[i]] = i


@njit(cache=True)
def _reverse(tour, pos, i, j):
    """Invierte el segmento cíclico de posiciones i..j (o su complemento, si es más corto)."""
    n = len(tour)
    length = (j - i) % n + 1
    if 2 * length > n:
        i, j = (j + 1) % n, (i - 1 + n) % n
        length = n - length
    for _ in range(length // 2):
        a = tour[i]
        b = tour[j]
        tour[i] = b
        tour[j] = a
        pos[b] = i
        pos[a] = j
        i += 1
        if i == n:
            i = 0
        j -= 1
        if j < 0:
            j = n - 1


@njit(cache=True)
def _move_segment(tour, pos, i, L, x, rev):
    """Mueve el segmento de posiciones i..i+L-1 para que quede justo después del
    nodo que hoy está en la posición ``x`` (fuera del segmento); ``rev`` lo invierte."""
    n = len(tour)
    seg = np.empty(L, np.int64)
    for t in range(L):
        seg[t] = tour[(i + t) % n]
    if rev:
        for t in range(L // 2):
            seg[t], seg[L - 1 - t] = seg[L - 1 - t], seg[t]
    m1 = (x - (i + L - 1) + 2 * n) % n  # elementos entre el segmento y el punto de inserción, hacia delante
    m2 = n - L - m1
    if m1 <= m2:
        for t in range(m1):
            c = tour[(i + L + t) % n]
            p = (i + t) % n
            tour[p] = c
            pos[c] = p
        for t in range(L):
            p = (i + m1 + t) % n
            tour[p] = seg[t]
            pos[seg[t]] = p
    else:
        for t in range(m2):
            c = tour[(i - 1 - t + 2 * n) % n]
            p = (i + L - 1 - t + 2 * n) % n
            tour[p] = c
            pos[c] = p
        for t in range(L):
            p = (x + 1 + t) % n
            tour[p] = seg[t]
            pos[seg[t]] = p


@njit(cache=True)
def _local_search(xs, ys, tour, pos, neigh, dlb, rounded):
    """2-opt + Or-opt (segmentos de 1 a 3 nodos) hasta el óptimo local."""
    n = len(tour)
    K = neigh.shape[1]
    if n < 8:
        return
    improved = True
    while improved:
        improved = False
        for a in range(n):
            if dlb[a]:
                continue
            found = False
            # ---- 2-opt
            for direction in (1, -1):
                b = tour[(pos[a] + direction + n) % n]
                dab = _d(xs, ys, a, b, rounded)
                for kk in range(K):
                    c = neigh[a, kk]
                    dac = _d(xs, ys, a, c, rounded)
                    if dac >= dab:
                        break
                    e = tour[(pos[c] + direction + n) % n]
                    if c == b or e == a:
                        continue
                    if dac + _d(xs, ys, b, e, rounded) - dab - _d(xs, ys, c, e, rounded) < -1e-9:
                        if direction == 1:
                            _reverse(tour, pos, pos[b], pos[c])
                        else:
                            _reverse(tour, pos, pos[a], pos[e])
                        dlb[a] = False
                        dlb[b] = False
                        dlb[c] = False
                        dlb[e] = False
                        found = True
                        break
                if found:
                    break
            # ---- Or-opt: segmento que empieza en a
            if not found:
                i = pos[a]
                for L in range(1, 4):
                    s1 = a
                    s2 = tour[(i + L - 1) % n]
                    p = tour[(i - 1 + n) % n]
                    nx = tour[(i + L) % n]
                    g1 = (_d(xs, ys, p, s1, rounded) + _d(xs, ys, s2, nx, rounded)
                          - _d(xs, ys, p, nx, rounded))
                    if g1 <= 1e-9:
                        continue
                    for end in range(2 if L > 1 else 1):
                        s = s1 if end == 0 else s2   # extremo que queda junto a c
                        o = s2 if end == 0 else s1   # el otro extremo
                        for kk in range(K):
                            c = neigh[s, kk]
                            dsc = _d(xs, ys, s, c, rounded)
                            if dsc >= g1:
                                break
                            pc = pos[c]
                            if (pc - i + n) % n < L:      # c está dentro del segmento
                                continue
                            # entre c y su sucesor: c, s ... o, dn
                            dn = tour[(pc + 1) % n]
                            if c != p and (dsc + _d(xs, ys, o, dn, rounded)
                                           - _d(xs, ys, c, dn, rounded) - g1) < -1e-9:
                                _move_segment(tour, pos, i, L, pc, end == 1)
                                dlb[c] = False
                                dlb[dn] = False
                                found = True
                                break
                            # entre su predecesor y c: up, o ... s, c
                            up = tour[(pc - 1 + n) % n]
                            if c != nx and (dsc + _d(xs, ys, o, up, rounded)
                                            - _d(xs, ys, c, up, rounded) - g1) < -1e-9:
                                _move_segment(tour, pos, i, L, pos[up], end == 0)
                                dlb[c] = False
                                dlb[up] = False
                                found = True
                                break
                        if found:
                            break
                    if found:
                        dlb[p] = False
                        dlb[nx] = False
                        dlb[s1] = False
                        dlb[s2] = False
                        break
            if found:
                improved = True
            else:
                dlb[a] = True


@njit(cache=True)
def _nn_tour(xs, ys, start, tour):
    n = len(xs)
    used = np.zeros(n, np.bool_)
    cur = start
    used[cur] = True
    tour[0] = cur
    for t in range(1, n):
        best = -1
        bd = np.inf
        for j in range(n):
            if not used[j]:
                d = (xs[cur] - xs[j]) ** 2 + (ys[cur] - ys[j]) ** 2
                if d < bd:
                    bd = d
                    best = j
        cur = best
        used[cur] = True
        tour[t] = cur


@njit(cache=True)
def _seed(seed):
    np.random.seed(seed)


def _prepare(X, n_neighbors):
    X = np.asarray(X, dtype=float)
    n = len(X)
    k = min(n_neighbors + 1, n)
    _, nb = cKDTree(X).query(X, k=k)
    nb = nb.reshape(n, k)
    neigh = np.empty((n, k - 1), np.int64)
    for v in range(n):
        neigh[v] = [c for c in nb[v] if c != v][: k - 1] if nb[v, 0] != v else nb[v, 1:]
    return np.ascontiguousarray(X[:, 0]), np.ascontiguousarray(X[:, 1]), neigh


def local_search(X, tour, rounded: bool = False, n_neighbors: int = 10):
    """2-opt + Or-opt desde ``tour`` (para pruebas y como pulido)."""
    xs, ys, neigh = _prepare(X, n_neighbors)
    tour = np.asarray(tour, dtype=np.int64).copy()
    pos = np.empty(len(tour), np.int64)
    _set_pos(tour, pos)
    _local_search(xs, ys, tour, pos, neigh, np.zeros(len(tour), np.bool_), rounded)
    return tour


# --------------------------------------------------------------- recocido simulado
@njit(cache=True)
def _sa_chunk(xs, ys, tour, pos, neigh, rounded, T, n_moves):
    n = len(tour)
    K = neigh.shape[1]
    for _ in range(n_moves):
        a = np.random.randint(n)
        c = neigh[a, np.random.randint(K)]
        direction = 1 if np.random.random() < 0.5 else -1
        b = tour[(pos[a] + direction + n) % n]
        e = tour[(pos[c] + direction + n) % n]
        if c == b or e == a:
            continue
        delta = (_d(xs, ys, a, c, rounded) + _d(xs, ys, b, e, rounded)
                 - _d(xs, ys, a, b, rounded) - _d(xs, ys, c, e, rounded))
        if delta <= 0.0 or np.random.random() < math.exp(-delta / T):
            if direction == 1:
                _reverse(tour, pos, pos[b], pos[c])
            else:
                _reverse(tour, pos, pos[a], pos[e])


@njit(cache=True)
def _mean_uphill(xs, ys, tour, pos, neigh, rounded, samples):
    n = len(tour)
    K = neigh.shape[1]
    s = 0.0
    m = 0
    for _ in range(samples):
        a = np.random.randint(n)
        c = neigh[a, np.random.randint(K)]
        b = tour[(pos[a] + 1) % n]
        e = tour[(pos[c] + 1) % n]
        if c == b or e == a:
            continue
        delta = (_d(xs, ys, a, c, rounded) + _d(xs, ys, b, e, rounded)
                 - _d(xs, ys, a, b, rounded) - _d(xs, ys, c, e, rounded))
        if delta > 0:
            s += delta
            m += 1
    return s / max(1, m)


def simulated_annealing(X, time_limit: float, seed: int = 0, rounded: bool = False,
                        t0_factor: float = 0.3, t_end_ratio: float = 1e-3):
    """Recocido simulado: arranca de vecino más cercano, movimientos 2-opt entre
    vecinos, temperatura geométrica de ``T0`` a ``T0 * t_end_ratio`` repartida en
    el tiempo disponible, y descenso final con 2-opt + Or-opt."""
    xs, ys, neigh = _prepare(X, 10)
    n = len(xs)
    _seed(seed)
    tour = np.empty(n, np.int64)
    _nn_tour(xs, ys, seed % n, tour)
    pos = np.empty(n, np.int64)
    _set_pos(tour, pos)
    T0 = t0_factor * _mean_uphill(xs, ys, tour, pos, neigh, rounded, 5000) + 1e-12
    t_start = time.perf_counter()
    chunk = 20_000
    while True:
        frac = (time.perf_counter() - t_start) / time_limit
        if frac >= 1.0:
            break
        _sa_chunk(xs, ys, tour, pos, neigh, rounded, T0 * t_end_ratio ** frac, chunk)
    _local_search(xs, ys, tour, pos, neigh, np.zeros(n, np.bool_), rounded)
    return tour


# -------------------------------------------------------------- colonia de hormigas
@njit(cache=True)
def _aco_iteration(xs, ys, cand, hb, tau, neigh, rounded, m, tours, lens):
    n = len(xs)
    C = cand.shape[1]
    visited = np.zeros(n, np.bool_)
    pos = np.empty(n, np.int64)
    dlb = np.zeros(n, np.bool_)
    w = np.empty(C, np.float64)
    for ant in range(m):
        tour = tours[ant]
        visited[:] = False
        cur = np.random.randint(n)
        visited[cur] = True
        tour[0] = cur
        for t in range(1, n):
            total = 0.0
            for k in range(C):
                j = cand[cur, k]
                if visited[j]:
                    w[k] = 0.0
                else:
                    w[k] = tau[cur, j] * hb[cur, k]
                    total += w[k]
            nxt = -1
            if total > 0.0:
                r = np.random.random() * total
                acc = 0.0
                for k in range(C):
                    if w[k] > 0.0:
                        acc += w[k]
                        nxt = cand[cur, k]
                        if acc >= r:
                            break
            else:  # sin candidatos libres: el no visitado más cercano
                bd = np.inf
                for j in range(n):
                    if not visited[j]:
                        d = (xs[cur] - xs[j]) ** 2 + (ys[cur] - ys[j]) ** 2
                        if d < bd:
                            bd = d
                            nxt = j
            cur = nxt
            visited[cur] = True
            tour[t] = cur
        _set_pos(tour, pos)
        dlb[:] = False
        _local_search(xs, ys, tour, pos, neigh, dlb, rounded)
        lens[ant] = _tour_len(xs, ys, tour, rounded)


@njit(cache=True)
def _aco_update(tau, tour, length, rho, tau_min, tau_max):
    n = tau.shape[0]
    for i in range(n):
        for j in range(n):
            v = tau[i, j] * (1.0 - rho)
            tau[i, j] = v if v > tau_min else tau_min
    dep = 1.0 / max(length, 1e-12)
    for i in range(n):
        a = tour[i]
        b = tour[(i + 1) % n]
        v = tau[a, b] + dep
        if v > tau_max:
            v = tau_max
        tau[a, b] = v
        tau[b, a] = v


def ant_colony(X, time_limit: float, seed: int = 0, rounded: bool = False, n_ants: int = 25,
               beta: float = 2.0, rho: float = 0.2, n_cand: int = 20):
    """MAX-MIN Ant System con búsqueda local (parámetros de Stützle y Hoos)."""
    xs, ys, neigh = _prepare(X, 10)
    _, _, cand = _prepare(X, n_cand)
    n = len(xs)
    _seed(seed)
    t_start = time.perf_counter()
    dist = np.hypot(xs[:, None] - xs[cand], ys[:, None] - ys[cand])
    hb = (1.0 / np.maximum(dist, 1e-9)) ** beta
    best = np.empty(n, np.int64)
    _nn_tour(xs, ys, seed % n, best)
    pos = np.empty(n, np.int64)
    _set_pos(best, pos)
    _local_search(xs, ys, best, pos, neigh, np.zeros(n, np.bool_), rounded)
    best_len = _tour_len(xs, ys, best, rounded)
    tau_max = 1.0 / (rho * max(best_len, 1e-12))
    tau = np.full((n, n), tau_max)
    tours = np.empty((n_ants, n), np.int64)
    lens = np.empty(n_ants)
    it = 0
    while time.perf_counter() - t_start < time_limit:
        _aco_iteration(xs, ys, cand, hb, tau, neigh, rounded, n_ants, tours, lens)
        ib = int(lens.argmin())
        if lens[ib] < best_len:
            best_len = float(lens[ib])
            best = tours[ib].copy()
        tau_max = 1.0 / (rho * max(best_len, 1e-12))
        use_best_so_far = it % 4 == 3
        _aco_update(tau, best if use_best_so_far else tours[ib],
                    best_len if use_best_so_far else float(lens[ib]),
                    rho, tau_max / (2.0 * n), tau_max)
        it += 1
    return best


# ---------------------------------------------------------------- genético memético
@njit(cache=True)
def _ox(p1, p2, child, used):
    n = len(p1)
    i = np.random.randint(n)
    j = np.random.randint(n)
    if i > j:
        i, j = j, i
    used[:] = False
    for t in range(i, j + 1):
        child[t] = p1[t]
        used[p1[t]] = True
    w = (j + 1) % n
    for t in range(n):
        c = p2[(j + 1 + t) % n]
        if not used[c]:
            child[w] = c
            w = (w + 1) % n


@njit(cache=True)
def _double_bridge(tour, buf):
    n = len(tour)
    c = np.sort(np.random.choice(n - 1, 3, replace=False) + 1)
    w = 0
    for t in range(0, c[0]):
        buf[w] = tour[t]
        w += 1
    for t in range(c[1], c[2]):
        buf[w] = tour[t]
        w += 1
    for t in range(c[0], c[1]):
        buf[w] = tour[t]
        w += 1
    for t in range(c[2], n):
        buf[w] = tour[t]
        w += 1
    tour[:] = buf


@njit(cache=True)
def _ga_child(xs, ys, neigh, rounded, pop, lens, child, used, pos, dlb, buf, p_mut):
    P = pop.shape[0]
    a = np.random.randint(P)
    b = np.random.randint(P)
    p1 = a if lens[a] < lens[b] else b
    a = np.random.randint(P)
    b = np.random.randint(P)
    p2 = a if lens[a] < lens[b] else b
    if p1 == p2:
        p2 = (p1 + 1 + np.random.randint(P - 1)) % P
    _ox(pop[p1], pop[p2], child, used)
    if np.random.random() < p_mut:
        _double_bridge(child, buf)
    _set_pos(child, pos)
    dlb[:] = False
    _local_search(xs, ys, child, pos, neigh, dlb, rounded)
    length = _tour_len(xs, ys, child, rounded)
    worst = 0
    for i in range(P):
        if abs(lens[i] - length) < 1e-9:   # duplicado: no entra
            return
        if lens[i] > lens[worst]:
            worst = i
    if length < lens[worst]:
        pop[worst] = child
        lens[worst] = length


def memetic_ga(X, time_limit: float, seed: int = 0, rounded: bool = False, pop_size: int = 30,
               p_mut: float = 0.1):
    """Genético memético de estado estacionario (torneo binario, cruce OX, mutación
    de doble puente, búsqueda local en cada hijo, reemplazo del peor)."""
    xs, ys, neigh = _prepare(X, 10)
    n = len(xs)
    _seed(seed)
    t_start = time.perf_counter()
    rng = np.random.default_rng(seed)
    pop = np.empty((pop_size, n), np.int64)
    lens = np.empty(pop_size)
    pos = np.empty(n, np.int64)
    dlb = np.zeros(n, np.bool_)
    buf = np.empty(n, np.int64)
    for i in range(pop_size):
        if i == 0 or time.perf_counter() - t_start < 0.3 * time_limit:
            _nn_tour(xs, ys, int(rng.integers(n)), pop[i])
        else:  # sin tiempo para más arranques NN: variar uno existente
            pop[i] = pop[int(rng.integers(i))]
            _double_bridge(pop[i], buf)
        if i > 0:
            _double_bridge(pop[i], buf)
        _set_pos(pop[i], pos)
        dlb[:] = False
        _local_search(xs, ys, pop[i], pos, neigh, dlb, rounded)
        lens[i] = _tour_len(xs, ys, pop[i], rounded)
    child = np.empty(n, np.int64)
    used = np.zeros(n, np.bool_)
    while time.perf_counter() - t_start < time_limit:
        for _ in range(4):
            _ga_child(xs, ys, neigh, rounded, pop, lens, child, used, pos, dlb, buf, p_mut)
    return pop[int(lens.argmin())].copy()
