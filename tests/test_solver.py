import numpy as np
import pytest
from scipy.spatial.distance import cdist

from dbscan_huff_tsp import DBSCANHuffTSP, tour_length
from dbscan_huff_tsp.baselines import nearest_neighbor, two_opt
from dbscan_huff_tsp.clustering import (huff_assign, partition_dbscan_huff, partition_som_rbf,
                                        rbf_assign, train_som)
from dbscan_huff_tsp.exact import held_karp


def blobs(rng, n, k, spread=0.03):
    centers = rng.random((k, 2))
    return centers[rng.integers(k, size=n)] + rng.normal(scale=spread, size=(n, 2))


def instances():
    rng = np.random.default_rng(0)
    return {
        "uniforme": rng.random((300, 2)),
        "clusters": blobs(rng, 400, 8),
        "linea": np.column_stack([np.arange(60.0), np.zeros(60)]),
        "rejilla": np.array([(i, j) for i in range(12) for j in range(12)], dtype=float),
        "duplicados": np.repeat(rng.random((40, 2)), 3, axis=0),
        "identicos": np.ones((50, 2)),
    }


@pytest.mark.parametrize("name", list(instances()))
@pytest.mark.parametrize("partition", ["dbscan_huff", "som_rbf", "kmeans"])
@pytest.mark.parametrize("join", ["merge", "path"])
def test_tour_is_valid_permutation(name, partition, join):
    X = instances()[name]
    res = DBSCANHuffTSP(max_exact=8, partition=partition, join=join).solve(X)
    assert sorted(res.tour.tolist()) == list(range(len(X)))
    assert res.length == pytest.approx(tour_length(X, res.tour))
    assert res.stats["leaves_unproven"] == 0
    assert all(s <= 8 for s in res.stats["leaf_sizes"])


@pytest.mark.parametrize("join", ["merge", "path"])
def test_small_instance_is_solved_to_optimality(join):
    X = np.random.default_rng(1).random((11, 2))
    res = DBSCANHuffTSP(max_exact=12, join=join).solve(X)
    _, opt = held_karp(cdist(X, X))
    assert res.length == pytest.approx(opt)


@pytest.mark.parametrize("max_exact", [5, 12, 20])
@pytest.mark.parametrize("join", ["merge", "path"])
def test_separated_clusters_within_reach_of_reference(max_exact, join):
    """En datos con clústeres bien separados el método no debe alejarse mucho de 2-opt."""
    rng = np.random.default_rng(2)
    X = blobs(rng, 300, 6, spread=0.01)
    res = DBSCANHuffTSP(max_exact=max_exact, join=join).solve(X)
    ref = tour_length(X, two_opt(X, nearest_neighbor(X)))
    assert res.length < 1.5 * ref


def test_deterministic_and_stochastic_modes():
    X = np.random.default_rng(4).random((250, 2))
    a = DBSCANHuffTSP(seed=1).solve(X).tour
    b = DBSCANHuffTSP(seed=1).solve(X).tour
    assert np.array_equal(a, b)
    lens = {round(DBSCANHuffTSP(huff_mode="sample", seed=s).solve(X).length, 6) for s in range(6)}
    assert len(lens) > 1


def test_huff_prefers_big_or_close_cluster():
    # Clúster 0: 50 puntos en x=0; clúster 1: 5 puntos en x=10. Punto de ruido en x=6.
    X = np.vstack([np.zeros((50, 2)), np.tile([10.0, 0.0], (5, 1)), [[6.0, 0.0]]])
    lab = np.array([0] * 50 + [1] * 5 + [-1])
    # lam=2: 50/36 > 5/16  -> gana el grande aunque esté más lejos.
    assert huff_assign(X, lab, lam=2.0)[-1] == 0
    # lam grande: domina la distancia -> gana el cercano.
    assert huff_assign(X, lab, lam=6.0)[-1] == 1
    assert huff_assign(X, lab, lam=np.inf)[-1] == 1


def test_partition_recovers_separated_blobs():
    rng = np.random.default_rng(5)
    centers = np.array([[0, 0], [10, 0], [0, 10], [10, 10]], dtype=float)
    X = np.vstack([c + rng.normal(scale=0.3, size=(50, 2)) for c in centers])
    lab, info = partition_dbscan_huff(X)
    assert info["method"] == "dbscan" and info["k"] == 4
    assert all(len(set(lab[i * 50:(i + 1) * 50])) == 1 for i in range(4))


def test_two_opt_never_worsens():
    X = np.random.default_rng(6).random((200, 2))
    t0 = nearest_neighbor(X)
    t1 = two_opt(X, t0)
    assert sorted(t1.tolist()) == list(range(200))
    assert tour_length(X, t1) <= tour_length(X, t0) + 1e-9


def test_merge_of_two_tours_is_the_cheapest_edge_exchange():
    """La fusión debe coincidir con la búsqueda exhaustiva sobre pares de aristas."""
    from scipy.spatial import cKDTree

    from dbscan_huff_tsp.solver import _best_merge

    rng = np.random.default_rng(7)
    for _ in range(20):
        nA, nB = rng.integers(1, 8), rng.integers(1, 8)
        X = rng.random((nA + nB, 2))
        A, B = np.arange(nA), np.arange(nA, nA + nB)
        base = tour_length(X, A) + tour_length(X, B)
        cost, i, j, rev = _best_merge(X, A, B, cKDTree(X[A]))
        seg = np.concatenate([B[j + 1:], B[:j + 1]])
        merged = np.concatenate([A[:i + 1], seg[::-1] if rev else seg, A[i + 1:]])
        assert sorted(merged.tolist()) == list(range(nA + nB))
        assert tour_length(X, merged) == pytest.approx(base + cost)
        best = min(
            tour_length(X, np.concatenate([A[:a + 1], s[::d], A[a + 1:]]))
            for a in range(nA) for b in range(nB) for d in (1, -1)
            for s in [np.concatenate([B[b + 1:], B[:b + 1]])])
        assert tour_length(X, merged) == pytest.approx(best)


def test_som_is_deterministic_and_finds_separated_blobs():
    rng = np.random.default_rng(8)
    centers = np.array([[0, 0], [10, 0], [0, 10], [10, 10]], dtype=float)
    X = np.vstack([c + rng.normal(scale=0.3, size=(50, 2)) for c in centers])
    W1, b1 = train_som(X, 4)
    W2, b2 = train_som(X, 4)
    assert np.array_equal(W1, W2) and np.array_equal(b1, b2)
    lab, info = partition_som_rbf(X, 4)
    assert info["method"] == "som" and info["k"] == 4
    assert all(len(set(lab[i * 50:(i + 1) * 50])) == 1 for i in range(4))


def test_som_dissolves_small_neurons_and_reassigns_their_points():
    rng = np.random.default_rng(9)
    X = np.vstack([rng.normal(scale=0.2, size=(60, 2)),
                   [8.0, 0.0] + rng.normal(scale=0.2, size=(60, 2)),
                   rng.uniform(-2, 10, size=(12, 2))])
    lab0, info0 = partition_som_rbf(X, 9, min_hits=0.0)
    lab1, info1 = partition_som_rbf(X, 9, min_hits=1.0)
    assert info0["noise"] == 0
    assert info1["noise"] > 0 and info1["k"] < info0["k"]
    assert lab1.min() == 0 and sorted(set(lab1)) == list(range(info1["k"]))


def test_rbf_width_changes_which_concentration_is_closest():
    # Concentración compacta en x=0 y extensa en x=10; punto suelto en x=3.
    tight = np.column_stack([np.linspace(-0.1, 0.1, 20), np.zeros(20)])
    wide = np.column_stack([np.linspace(7, 13, 20), np.zeros(20)])
    X = np.vstack([tight, wide, [[3.0, 0.0]]])
    lab = np.array([0] * 20 + [1] * 20 + [-1])
    assert rbf_assign(X, lab, "common")[-1] == 0   # el centro más cercano
    assert rbf_assign(X, lab, "cluster")[-1] == 1  # la extensa "alcanza" más lejos
