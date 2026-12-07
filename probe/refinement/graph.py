from __future__ import annotations

import math

import numpy as np
from scipy.sparse import csr_matrix, diags
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import normalize


def default_knn_k(n_candidates: int) -> int:
    if n_candidates <= 1:
        return 1
    k = int(round(3.0 * math.log2(n_candidates)))
    return min(n_candidates - 1, max(1, k))


def _knn_search(embeddings: np.ndarray, k_query: int) -> tuple[np.ndarray, np.ndarray]:
    try:
        import faiss

        x = np.ascontiguousarray(embeddings, dtype=np.float32)
        index = faiss.IndexFlatL2(x.shape[1])
        index.add(x)
        sq_dists, indices = index.search(x, k_query)
        distances = np.sqrt(np.maximum(sq_dists.astype(np.float64), 0.0))
        return distances, indices.astype(np.int64)
    except Exception:
        nn = NearestNeighbors(n_neighbors=k_query, metric="euclidean", n_jobs=-1)
        nn.fit(embeddings)
        distances, indices = nn.kneighbors(embeddings)
        return distances.astype(np.float64), indices.astype(np.int64)


def build_symmetric_knn_graph(
    embeddings: np.ndarray,
    k: int | None = None,
) -> csr_matrix:
    x = np.asarray(embeddings, dtype=np.float64)
    n = int(x.shape[0])
    k_eff = min(default_knn_k(n) if k is None else int(k), n - 1)
    if k_eff <= 0:
        return csr_matrix((n, n), dtype=np.float64)

    unit = normalize(x, norm="l2")
    distances, indices = _knn_search(unit, k_eff + 1)

    not_self = indices != np.arange(n, dtype=np.int64)[:, None]
    pos = np.argsort(~not_self, axis=1, kind="stable")[:, :k_eff]
    nbr_idx = np.take_along_axis(indices, pos, axis=1)
    nbr_dist = np.take_along_axis(distances, pos, axis=1)

    med = float(np.median(nbr_dist[:, -1]))
    sigma = med if med > 1e-10 else 1.0

    rows = np.repeat(np.arange(n, dtype=np.int64), k_eff)
    cols = np.ascontiguousarray(nbr_idx, dtype=np.int64).ravel()
    d2 = np.square(np.ascontiguousarray(nbr_dist, dtype=np.float64).ravel())
    weights = np.exp(-d2 / (2.0 * sigma * sigma))

    w = csr_matrix((weights, (rows, cols)), shape=(n, n))
    w = w.maximum(w.T)
    return w.tocsr() if not isinstance(w, csr_matrix) else w


def row_normalize(w: csr_matrix) -> csr_matrix:
    deg = np.asarray(w.sum(axis=1), dtype=np.float64).reshape(-1)
    d_inv = np.divide(1.0, deg, out=np.zeros_like(deg), where=deg > 0.0)
    return (diags(d_inv, format="csr") @ w).tocsr()
