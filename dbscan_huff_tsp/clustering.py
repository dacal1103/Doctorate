"""Partición de un conjunto de nodos: DBSCAN + asignación de ruido con el modelo de Huff."""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist
from sklearn.cluster import DBSCAN, KMeans
from sklearn.neighbors import NearestNeighbors

# Cuantiles de la k-distancia que se prueban como eps, de mayor a menor.
EPS_QUANTILES = np.round(np.arange(1.0, 0.049, -0.05), 2)


def huff_assign(X, labels, lam: float = 2.0, alpha: float = 1.0,
                dist: str = "centroid", mode: str = "argmax", rng=None):
    """Asigna los puntos de ruido (etiqueta -1) a un clúster con el modelo de Huff.

    Probabilidad de que el punto i vaya al clúster j::

        P_ij = (A_j^alpha / d_ij^lam) / sum_k (A_k^alpha / d_ik^lam)

    con ``A_j`` = tamaño del clúster (su "atractivo") y ``d_ij`` la distancia del
    punto al clúster (``dist="centroid"``: al centroide; ``"nearest"``: al
    miembro más cercano). ``mode="argmax"`` asigna al clúster más probable
    (determinista); ``mode="sample"`` sortea según P_ij (estocástico).
    ``lam=inf`` equivale a asignar al clúster más cercano.
    """
    labels = labels.copy()
    noise = np.flatnonzero(labels == -1)
    k = int(labels.max()) + 1
    if len(noise) == 0 or k == 0:
        return labels
    sizes = np.bincount(labels[labels >= 0], minlength=k).astype(float)
    if dist == "centroid":
        cent = np.vstack([X[labels == j].mean(axis=0) for j in range(k)])
        d = cdist(X[noise], cent)
    elif dist == "nearest":
        d = np.empty((len(noise), k))
        for j in range(k):
            d[:, j] = cKDTree(X[labels == j]).query(X[noise])[0]
    else:
        raise ValueError(f"dist desconocida: {dist}")

    if np.isinf(lam):
        labels[noise] = d.argmin(axis=1)
        return labels
    score = alpha * np.log(sizes)[None, :] - lam * np.log(np.maximum(d, 1e-12))
    if mode == "argmax":
        choice = score.argmax(axis=1)
    elif mode == "sample":
        rng = rng or np.random.default_rng()
        p = np.exp(score - score.max(axis=1, keepdims=True))
        p /= p.sum(axis=1, keepdims=True)
        cum = np.cumsum(p, axis=1)
        choice = (rng.random(len(noise))[:, None] > cum).sum(axis=1).clip(max=k - 1)
    else:
        raise ValueError(f"mode desconocido: {mode}")
    labels[noise] = choice
    return labels


def _kdist(X, min_samples: int):
    """Distancia al vecino que convierte a cada punto en 'core' (cuenta al propio punto,
    igual que el ``min_samples`` de scikit-learn)."""
    k = min(min_samples, len(X))
    d, _ = NearestNeighbors(n_neighbors=k).fit(X).kneighbors(X)
    return d[:, -1]


def _bisect(X, seed: int):
    """Respaldo cuando DBSCAN no logra partir el conjunto: k-means con k=2."""
    lab = KMeans(n_clusters=2, n_init=3, random_state=seed).fit(X).labels_
    if lab.min() == lab.max():  # puntos (casi) idénticos: partir por la mitad
        lab = (np.arange(len(X)) >= len(X) // 2).astype(int)
        return lab, "mitad"
    return lab, "kmeans"


def partition_dbscan_huff(X, min_samples: int = 4, max_frac: float = 0.75,
                          lam: float = 2.0, alpha: float = 1.0,
                          huff_dist: str = "centroid", huff_mode: str = "argmax",
                          rng=None, seed: int = 0, eps_rule: str = "largest",
                          min_cluster_frac: float = 0.0):
    """Parte ``X`` en >= 2 grupos con DBSCAN + Huff.

    ``eps`` se elige de forma adaptativa: se recorren cuantiles de la k-distancia
    de mayor a menor y se toma el primer (mayor) eps cuya partición, ya con el
    ruido asignado por Huff, tiene al menos 2 clústeres y ninguno con más de
    ``max_frac`` de los puntos. Si con ``min_samples`` no existe, se relaja
    ``min_samples`` hasta 2; como último recurso se bisecta con k-means.

    Devuelve ``(labels, info)`` con ``labels`` en ``0..k-1`` para todos los puntos.
    """
    n = len(X)
    for ms in range(min(min_samples, n), 1, -1):
        kd = _kdist(X, ms)
        last = None
        best = None
        for eps in np.quantile(kd, EPS_QUANTILES):
            if eps <= 0 or eps == last:
                continue
            last = eps
            raw = DBSCAN(eps=eps, min_samples=ms).fit(X).labels_
            if min_cluster_frac > 0 and raw.max() >= 1:
                # clústeres "satélite" demasiado pequeños se tratan como ruido
                sizes = np.bincount(raw[raw >= 0])
                small = sizes < min_cluster_frac * n
                if small.any() and (~small).any():
                    remap = np.full(len(sizes), -1)
                    remap[~small] = np.arange(int((~small).sum()))
                    raw = np.where(raw >= 0, remap[np.maximum(raw, 0)], -1)
            k = int(raw.max()) + 1
            if k < 2:
                continue
            n_noise = int((raw == -1).sum())
            lab = huff_assign(X, raw, lam, alpha, huff_dist, huff_mode, rng) if n_noise else raw
            if np.bincount(lab, minlength=k).max() <= max_frac * n:
                cand = (lab, {"method": "dbscan", "eps": float(eps), "min_samples": ms,
                              "k": k, "noise": n_noise})
                if eps_rule == "largest":
                    return cand
                if best is None or k > best[1]["k"]:
                    best = cand
        if best is not None:
            return best
    lab, method = _bisect(X, seed)
    return lab, {"method": method, "eps": None, "min_samples": None, "k": 2, "noise": 0}


def partition_kmeans(X, k: int, seed: int = 0):
    """Partición de referencia (ablación): k-means puro, sin DBSCAN ni Huff."""
    k = max(2, min(k, len(X)))
    lab = KMeans(n_clusters=k, n_init=3, random_state=seed).fit(X).labels_
    uniq, lab = np.unique(lab, return_inverse=True)
    if len(uniq) < 2:
        lab = (np.arange(len(X)) >= len(X) // 2).astype(int)
    return lab, {"method": "kmeans", "eps": None, "min_samples": None,
                 "k": int(lab.max()) + 1, "noise": 0}
