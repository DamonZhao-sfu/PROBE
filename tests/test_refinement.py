from __future__ import annotations

import numpy as np
from scipy.sparse import csr_matrix
from sklearn.linear_model import LogisticRegression

from probe.config import RefinementConfig
from probe.refinement.graph import build_symmetric_knn_graph, default_knn_k
from probe.refinement.propagate import refine_scores


def test_default_knn_k_formula():
    assert default_knn_k(266) == round(3.0 * np.log2(266))
    assert default_knn_k(10400) == round(3.0 * np.log2(10400))
    assert default_knn_k(525625) == round(3.0 * np.log2(525625))
    assert default_knn_k(4) == 3


def test_symmetric_knn_graph_matches_definition():
    e = np.array([[10.0, 0.0], [2.0, 1.0], [1.0, 2.0], [-1.0, 1.0]])
    unit = e / np.linalg.norm(e, axis=1, keepdims=True)
    dist = np.linalg.norm(unit[:, None, :] - unit[None, :, :], axis=2)
    np.fill_diagonal(dist, np.inf)
    nbr = np.argmin(dist, axis=1)
    sigma = float(np.median(dist[np.arange(4), nbr]))
    w = np.zeros((4, 4))
    w[np.arange(4), nbr] = np.exp(-(dist[np.arange(4), nbr] ** 2) / (2.0 * sigma * sigma))
    expected = np.maximum(w, w.T)

    graph = build_symmetric_knn_graph(e, k=1)
    np.testing.assert_allclose(graph.toarray(), expected, atol=1e-6)


def test_duplicate_embeddings_have_no_self_edges():
    graph = build_symmetric_knn_graph(np.ones((6, 2)), k=3)
    assert not np.any(graph.diagonal())
    assert np.all(graph.getnnz(axis=1) >= 3)


def test_algorithm_3_exact_phases():
    emb = np.random.default_rng(7).normal(size=(8, 3))
    w = np.ones((8, 8)) - np.eye(8)
    idx = np.array([0, 2, 5, 7], dtype=np.int64)
    y = np.array([0, 1, 0, 1], dtype=np.int32)

    lr = LogisticRegression(C=1.0, class_weight="balanced", max_iter=1000)
    lr.fit(emb[idx], y)
    z = lr.predict_proba(emb)[:, 1]
    p = w / w.sum(axis=1, keepdims=True)

    delta = np.zeros(8)
    delta[idx] = y - z[idx]
    for _ in range(4):
        delta = 0.8 * (p @ delta)
        delta[idx] = y - z[idx]
    f0 = np.clip(z + delta, 0.0, 1.0)
    f0[idx] = y

    f = f0.copy()
    for _ in range(6):
        f = 0.2 * f0 + 0.8 * (p @ f)
        f[idx] = y

    res = refine_scores(
        emb,
        csr_matrix(w),
        idx,
        y,
        RefinementConfig(beta=0.8, gamma=0.8, t1=4, t2=6, theta_ref=0.5),
    )
    np.testing.assert_allclose(res.corrected_scores, f0, atol=1e-12)
    np.testing.assert_allclose(res.refined_scores, f, atol=1e-12)
    np.testing.assert_array_equal(res.refined_labels, f >= 0.5)
