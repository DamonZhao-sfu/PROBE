from __future__ import annotations

import numpy as np
import pytest

from probe.baselines.bargain_refined import run_bargain_on_scores
from probe.baselines.systems import (
    run_bargain_baseline,
    run_csv_baseline,
    run_lotus_baseline,
    run_no_proxy_baseline,
    run_scaledoc_baseline,
    run_uqe_baseline,
)
from probe.config import CalibrationConfig, ProbeConfig, SamplingConfig
from probe.data.synthetic import build_smoke_workloads
from probe.engine.pipeline import execute_probe
from probe.experiments.common import (
    binary_f1,
    bootstrap_summary,
    expected_calibration_error,
    paired_stratified_bootstrap,
)
from probe.oracle.client import OracleSession


def test_preparation_budget_split_and_single_class_fallback():
    cfg = CalibrationConfig(kappa_l=0.6)
    for b in range(25):
        bl, ba = cfg.split_budget(b)
        assert bl == int(0.6 * b)
        assert bl + ba == b

    w = build_smoke_workloads("main", seed=0)[0]
    n = w.features.shape[0]
    all_zero = np.zeros(n, dtype=np.int32)
    oracle = OracleSession(
        n,
        preparation_limit=int(0.1 * n),
        label_fn=lambda ids: [int(all_zero[i]) for i in ids],
    )
    res = execute_probe(
        features=w.features,
        scores=w.ce_scores,
        oracle=oracle,
        config=ProbeConfig(budget_pct=10.0),
    )
    assert res.whole_query_fallback is True
    assert res.delegation_rate == 1.0
    assert not np.any(res.predictions)


def test_end_to_end_probe_and_baselines():
    w = build_smoke_workloads("main", seed=1)[0]
    n = w.features.shape[0]

    def make_oracle(prep: int | None = None) -> OracleSession:
        return OracleSession(
            n,
            preparation_limit=prep,
            label_fn=lambda ids: [int(w.llm_labels[i]) for i in ids],
        )

    cfg = ProbeConfig(
        budget_pct=10.0,
        sampling=SamplingConfig(seed=0),
        calibration=CalibrationConfig(alpha=0.5, seed=0),
    )
    probe_res = execute_probe(
        features=w.features,
        scores=w.ce_scores,
        oracle=make_oracle(cfg.preparation_budget(n)),
        config=cfg,
    )
    assert probe_res.predictions.shape == (n,)
    assert 0.0 <= probe_res.delegation_rate <= 1.0
    assert binary_f1(w.ground_truth, probe_res.predictions) > 0.5

    no_res = run_no_proxy_baseline(n, make_oracle())
    assert no_res.delegation_rate == 1.0

    for res in (
        run_uqe_baseline(w.bi_features, make_oracle(), budget_pct=10.0, seed=0),
        run_csv_baseline(w.bi_features, make_oracle(), budget_pct=10.0, seed=0),
        run_bargain_baseline(w.bi_scores, make_oracle(), target=0.9, delta=0.1, seed=0),
        run_lotus_baseline(
            operator=w.operator,
            oracle=make_oracle(),
            target=0.9,
            join_similarity=w.bi_scores if w.operator == "join" else None,
            filter_probs=w.filter_probs if w.operator == "filter" else None,
            seed=0,
        ),
        run_scaledoc_baseline(
            w.bi_features, w.bi_query, make_oracle(), target=0.9, seed=0
        ),
    ):
        assert res.predictions.shape == (n,)
        assert 0.0 <= res.delegation_rate <= 1.0

    if probe_res.refined_scores is not None:
        for mode in ("A", "P"):
            mask, meta = run_bargain_on_scores(
                probe_res.refined_scores, make_oracle(), mode=mode, target=0.9, seed=0
            )
            assert mask.shape == (n,) and meta["mode"] == mode


def test_bootstrap_and_ece():
    y = np.array([1, 1, 1, 0, 0, 0, 0, 0, 0, 0], dtype=bool)
    preds = {
        "PROBE": np.tile(y, (5, 1)),
        "UQE": np.zeros((5, 10), dtype=bool),
    }
    draws = paired_stratified_bootstrap(y, preds, n_boot=200, seed=0)
    summary = bootstrap_summary(draws, focus="PROBE")
    assert summary["UQE"]["significant"] is True
    assert expected_calibration_error(y, y.astype(float)) == pytest.approx(0.0)


def test_spark_semantic_filter_and_join():
    pyspark = pytest.importorskip("pyspark")
    from pyspark.sql import SparkSession

    from probe.engine.spark_ops import get_last_result, register_semantic_operators

    register_semantic_operators()
    spark = (
        SparkSession.builder.master("local[1]")
        .appName("probe-unit-test")
        .config("spark.ui.enabled", "false")
        .config("spark.driver.host", "127.0.0.1")
        .config("spark.sql.shuffle.partitions", "1")
        .config("spark.sql.execution.arrow.pyspark.enabled", "true")
        .getOrCreate()
    )
    try:
        df = spark.range(20).selectExpr(
            "id", "CASE WHEN id < 4 THEN 'match' ELSE 'other' END AS text"
        )
        truth = np.array([1 if i < 4 else 0 for i in range(20)], dtype=np.int32)
        feats = np.stack([truth.astype(float), 1.0 - truth.astype(float)], axis=1)
        scores = np.where(truth == 1, 3.0, -3.0)
        oracle = OracleSession(
            20, preparation_limit=6, label_fn=lambda ids: [int(truth[i]) for i in ids]
        )
        out = df.sem_filter(
            "Matches? {text}",
            config=ProbeConfig(budget_pct=30.0),
            oracle_session=oracle,
            precomputed_repr=(scores, feats),
        )
        assert out.count() == 4
        assert get_last_result() is not None

        left = spark.range(4).selectExpr("id AS lid", "CAST(id AS STRING) AS ltxt")
        right = spark.range(5).selectExpr("id AS rid", "CAST(id AS STRING) AS rtxt")
        j_truth = np.array([1 if i == j else 0 for i in range(4) for j in range(5)], dtype=np.int32)
        j_feats = np.stack([j_truth.astype(float), 1.0 - j_truth.astype(float)], axis=1)
        j_scores = np.where(j_truth == 1, 3.0, -3.0)
        j_oracle = OracleSession(
            20, preparation_limit=6, label_fn=lambda ids: [int(j_truth[i]) for i in ids]
        )
        j_out = left.sem_join(
            right,
            "Same? {ltxt} {rtxt}",
            config=ProbeConfig(budget_pct=30.0),
            oracle_session=j_oracle,
            precomputed_repr=(j_scores, j_feats),
        )
        assert j_out.count() == 4
    finally:
        spark.stop()
