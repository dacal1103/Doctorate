import itertools

import numpy as np
import pytest
from scipy.spatial.distance import cdist

from dbscan_huff_tsp.exact import held_karp, solve_exact, tsp_milp


def brute_force(D, start, end):
    n = len(D)
    rest = [i for i in range(n) if i != start and i != end]
    best = np.inf
    for perm in itertools.permutations(rest):
        order = [start, *perm] + ([] if end is None else [end])
        c = sum(D[a, b] for a, b in zip(order, order[1:]))
        if end is None:
            c += D[order[-1], start]
        best = min(best, c)
    return best


def cost_of(D, order, closed):
    c = sum(D[a, b] for a, b in zip(order, order[1:]))
    return c + (D[order[-1], order[0]] if closed else 0.0)


@pytest.mark.parametrize("n", [1, 2, 3, 4, 6, 8, 9])
@pytest.mark.parametrize("closed", [True, False])
def test_held_karp_matches_brute_force(n, closed):
    if not closed and n < 2:
        pytest.skip("un camino necesita 2 nodos")
    rng = np.random.default_rng(n * 7 + closed)
    for _ in range(5):
        X = rng.random((n, 2))
        D = cdist(X, X)
        start, end = (0, None) if closed else tuple(rng.choice(n, 2, replace=False).tolist())
        order, cost = held_karp(D, start, end)
        assert sorted(order) == list(range(n))
        assert order[0] == start and (closed or order[-1] == end)
        assert cost == pytest.approx(cost_of(D, order, closed))
        assert cost == pytest.approx(brute_force(D, start, end))


@pytest.mark.parametrize("n", [5, 9, 13, 15])
@pytest.mark.parametrize("closed", [True, False])
def test_milp_matches_held_karp(n, closed):
    rng = np.random.default_rng(100 + n + closed)
    for _ in range(3):
        X = rng.random((n, 2)) * 100
        D = cdist(X, X)
        start, end = (0, None) if closed else tuple(rng.choice(n, 2, replace=False).tolist())
        _, ref = held_karp(D, start, end)
        order, cost, proven = tsp_milp(D, start, end)
        assert proven
        assert sorted(order) == list(range(n))
        assert order[0] == start and (closed or order[-1] == end)
        assert cost == pytest.approx(ref, rel=1e-7)


def test_solve_exact_switches_to_milp_above_dp_limit():
    rng = np.random.default_rng(3)
    X = rng.random((12, 2))
    D = cdist(X, X)
    _, a, pa = solve_exact(D, 2, 7, dp_limit=13)
    _, b, pb = solve_exact(D, 2, 7, dp_limit=5)
    assert pa and pb
    assert a == pytest.approx(b, rel=1e-7)
