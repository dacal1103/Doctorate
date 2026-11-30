import numpy as np
import pytest
from scipy.spatial.distance import cdist

from dbscan_huff_tsp import DBSCANHuffTSP, tour_length
from dbscan_huff_tsp.baselines import nearest_neighbor
from dbscan_huff_tsp.exact import held_karp
from dbscan_huff_tsp.metaheuristics import (ant_colony, local_search, memetic_ga,
                                            simulated_annealing)
from dbscan_huff_tsp.refine import _hk_closed, refine


def test_numba_held_karp_matches_reference():
    rng = np.random.default_rng(0)
    for k in (3, 5, 8, 11):
        D = cdist(*(2 * [rng.random((k, 2))]))
        dp = np.empty((1 << (k - 1), k - 1))
        par = np.zeros((1 << (k - 1), k - 1), np.int64)
        order = np.empty(k, np.int64)
        cost = _hk_closed(D, k, dp, par, order)
        assert sorted(order.tolist()) == list(range(k)) and order[0] == 0
        assert cost == pytest.approx(held_karp(D)[1])


@pytest.mark.parametrize("rounded", [False, True])
@pytest.mark.parametrize("window", [8, 10, 12])
def test_window_descent_is_valid_and_never_worsens(window, rounded):
    rng = np.random.default_rng(window)
    for n in (13, 60, 300):
        X = np.round(rng.random((n, 2)) * 1000)
        t0 = nearest_neighbor(X) if n == 300 else rng.permutation(n)
        t1, info = refine(X, t0, window, rounded=rounded)
        assert sorted(t1.tolist()) == list(range(n))
        assert tour_length(X, t1, rounded) <= tour_length(X, t0, rounded) + 1e-9
        assert info["windows"] > 0 or n < 300
        t2, _ = refine(X, t1, window, rounded=rounded)  # ya es óptimo local: no cambia
        assert tour_length(X, t2, rounded) == pytest.approx(tour_length(X, t1, rounded))


def test_window_descent_handles_duplicates_and_small_inputs():
    rng = np.random.default_rng(1)
    X = np.repeat(rng.random((30, 2)), 3, axis=0)
    t, _ = refine(X, np.arange(90), 10)
    assert sorted(t.tolist()) == list(range(90))
    small = rng.random((8, 2))
    t, info = refine(small, np.arange(8), 10)
    assert t.tolist() == list(range(8)) and info["windows"] == 0


def test_window_descent_beats_two_opt_style_defects():
    """Un cruce entre dos tramos lejanos en el tour pero vecinos en el plano se corrige."""
    X = np.array([(i, 0.0) for i in range(10)] + [(i, 1.0) for i in range(9, -1, -1)])
    good = np.arange(20)
    bad = np.r_[good[:3], good[3:17][::-1], good[17:]]        # movimiento 2-opt malo
    fixed, _ = refine(X, bad, 10)
    assert tour_length(X, fixed) == pytest.approx(tour_length(X, good))


def test_iterated_search_improves_on_descent_and_is_reproducible():
    X = np.random.default_rng(2).random((250, 2))
    t0 = nearest_neighbor(X)
    d, _ = refine(X, t0, 10)
    a, info = refine(X, t0, 10, kicks_per_node=2.0, seed=5)
    b, _ = refine(X, t0, 10, kicks_per_node=2.0, seed=5)
    assert np.array_equal(a, b)
    assert info["kicks"] == 500 and info["accepted"] > 0
    assert tour_length(X, a) < tour_length(X, d)


def test_solver_runs_the_improvement_loop():
    X = np.random.default_rng(3).random((200, 2))
    base = DBSCANHuffTSP(partition="som_rbf").solve(X)
    imp = DBSCANHuffTSP(partition="som_rbf", window=10).solve(X)
    ils = DBSCANHuffTSP(partition="som_rbf", window=10, time_limit=1.0).solve(X)
    assert sorted(imp.tour.tolist()) == list(range(200))
    assert ils.length <= imp.length < base.length
    assert ils.stats["kicks"] > 0 and ils.stats["time"] < 3.0


def test_reference_metaheuristics_return_good_valid_tours():
    X = np.random.default_rng(4).random((150, 2))
    nn = tour_length(X, nearest_neighbor(X))
    ls = local_search(X, nearest_neighbor(X))
    assert sorted(ls.tolist()) == list(range(150)) and tour_length(X, ls) <= nn
    for algo in (simulated_annealing, ant_colony, memetic_ga):
        t = algo(X, 0.5, seed=1)
        assert sorted(t.tolist()) == list(range(150))
        assert tour_length(X, t) < 0.9 * nn
