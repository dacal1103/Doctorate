"""Particiones de un conjunto de nodos.

* DBSCAN + asignación del ruido con el modelo de Huff.
* SOM (mapa autoorganizado) + asignación por cercanía con una función radial (RBF).
* k-means (referencia).
"""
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
                          rng=None, seed: int = 0):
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
        for eps in np.quantile(kd, EPS_QUANTILES):
            if eps <= 0 or eps == last:
                continue
            last = eps
            raw = DBSCAN(eps=eps, min_samples=ms).fit(X).labels_
            k = int(raw.max()) + 1
            if k < 2:
                continue
            n_noise = int((raw == -1).sum())
            lab = huff_assign(X, raw, lam, alpha, huff_dist, huff_mode, rng) if n_noise else raw
            if np.bincount(lab, minlength=k).max() <= max_frac * n:
                return lab, {"method": "dbscan", "eps": float(eps), "min_samples": ms,
                             "k": k, "noise": n_noise}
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


def train_som(X, n_units: int, epochs: int = 30):
    """SOM por lotes (batch) con rejilla rectangular. Determinista.

    La forma de la rejilla sigue la razón entre las dos direcciones principales de
    los datos y los pesos se inicializan sobre ese plano (inicialización PCA). La
    vecindad entre neuronas es gaussiana y su radio decrece de media rejilla a 0.5.

    Devuelve ``(pesos, bmu)``: posición de cada neurona y neurona ganadora de cada punto.
    """
    n = len(X)
    mu = X.mean(axis=0)
    _, S, Vt = np.linalg.svd(X - mu, full_matrices=False)
    std = S / np.sqrt(n)
    ratio = std[1] / std[0] if std[0] > 0 else 0.0
    gy = max(1, int(round(np.sqrt(n_units * ratio))))
    gx = int(np.ceil(n_units / gy))
    grid = np.array([(a, b) for a in range(gx) for b in range(gy)], dtype=float)

    def span(m):
        return np.linspace(-1.5, 1.5, m) if m > 1 else np.zeros(1)

    W = mu + np.array([u * std[0] * Vt[0] + v * std[1] * Vt[1]
                       for u in span(gx) for v in span(gy)])
    G2 = cdist(grid, grid, "sqeuclidean")
    s0, s1 = max(max(gx, gy) / 2.0, 1.0), 0.5
    for t in range(epochs):
        sigma = s0 * (s1 / s0) ** (t / max(1, epochs - 1))
        bmu = cdist(X, W).argmin(axis=1)
        H = np.exp(-G2 / (2.0 * sigma ** 2))
        counts = np.bincount(bmu, minlength=len(W)).astype(float)
        sums = np.zeros_like(W)
        np.add.at(sums, bmu, X)
        W = (H @ sums) / (H @ counts)[:, None]
    return W, cdist(X, W).argmin(axis=1)


def rbf_assign(X, labels, width: str = "cluster"):
    """Asigna los puntos sin concentración (etiqueta -1) por cercanía radial.

    Cercanía del punto i a la concentración j: ``phi_ij = exp(-d_ij^2 / (2 sigma_j^2))``
    con ``d_ij`` la distancia a su centro. ``width="cluster"``: ``sigma_j`` es el radio
    (RMS) de la propia concentración, así que una concentración extensa "alcanza" más
    lejos que una compacta. ``width="common"``: mismo ``sigma`` para todas, que equivale
    a asignar al centro más cercano.
    """
    labels = labels.copy()
    orphans = np.flatnonzero(labels == -1)
    k = int(labels.max()) + 1
    if len(orphans) == 0 or k == 0:
        return labels
    cent = np.vstack([X[labels == j].mean(axis=0) for j in range(k)])
    d2 = cdist(X[orphans], cent, "sqeuclidean")
    if width == "cluster":
        sig = np.array([np.sqrt(((X[labels == j] - cent[j]) ** 2).sum(axis=1).mean())
                        for j in range(k)])
        floor = 0.1 * np.median(sig[sig > 0]) if (sig > 0).any() else 1.0
        log_phi = -d2 / (2.0 * np.maximum(sig, floor) ** 2)
    elif width == "common":
        log_phi = -d2
    else:
        raise ValueError(f"width desconocido: {width}")
    labels[orphans] = log_phi.argmax(axis=1)
    return labels


def partition_som_rbf(X, n_units: int, min_hits: float = 0.5, rbf_width: str = "cluster",
                      seed: int = 0):
    """Parte ``X`` con un SOM + asignación radial.

    1. Se entrena un SOM de ``n_units`` neuronas; cada neurona agrupa los puntos que gana.
    2. Son "concentraciones" las neuronas con al menos ``min_hits`` veces el número medio
       de puntos por neurona; las demás se disuelven.
    3. Los puntos de las neuronas disueltas se asignan a la concentración con mayor
       cercanía radial (``rbf_assign``).
    """
    n = len(X)
    W, bmu = train_som(X, max(2, n_units))
    hits = np.bincount(bmu, minlength=len(W))
    if (hits > 0).sum() < 2:
        lab, method = _bisect(X, seed)
        return lab, {"method": method, "eps": None, "min_samples": None, "k": 2, "noise": 0}
    keep = hits >= max(1.0, min_hits * n / len(W))
    if keep.sum() < 2:
        keep = np.zeros(len(W), dtype=bool)
        keep[np.argsort(-hits, kind="stable")[:2]] = True
    remap = np.full(len(W), -1)
    remap[keep] = np.arange(int(keep.sum()))
    raw = remap[bmu]
    n_orphans = int((raw == -1).sum())
    lab = rbf_assign(X, raw, rbf_width) if n_orphans else raw
    return lab, {"method": "som", "eps": None, "min_samples": None,
                 "k": int(keep.sum()), "noise": n_orphans}
