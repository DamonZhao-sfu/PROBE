from __future__ import annotations

import time
from typing import Any

import numpy as np
import pandas as pd

from probe.config import ProbeConfig
from probe.engine.pipeline import ProbeExecutionResult, execute_probe
from probe.oracle.client import (
    FILTER_SYSTEM_PROMPT,
    JOIN_SYSTEM_PROMPT,
    OpenAIOracleRequest,
    OracleSession,
)
from probe.representations.bi_encoder import encode_bi_encoder
from probe.representations.cross_encoder import (
    DEFAULT_CE_MODEL,
    SUPPORTED_CE_MODELS,
    CrossEncoderConfig,
    encode_cross_encoder,
)
from probe.representations.features import (
    build_pair_message,
    build_row_message,
    exclude_reflexive_pairs,
    extract_columns,
    extract_image_columns,
    project_pca_features,
    row_contents,
)

_LAST_RESULT: ProbeExecutionResult | None = None


def get_last_result() -> ProbeExecutionResult | None:
    return _LAST_RESULT


def _to_native(val: Any) -> Any:
    if pd.isna(val):
        return None
    if hasattr(val, "item"):
        return val.item()
    return val


def _pandas_to_spark(spark, pdf: pd.DataFrame, schema=None):
    if len(pdf) == 0:
        from pyspark.sql import DataFrame as SparkDF
        from pyspark.sql.types import StructType

        s = schema or StructType()
        jschema = spark._jsparkSession.parseDataType(s.json())
        empty = spark._jvm.java.util.ArrayList()
        return SparkDF(spark._jsparkSession.createDataFrame(empty, jschema), spark)
    if not hasattr(pd.DataFrame, "iteritems"):
        pd.DataFrame.iteritems = pd.DataFrame.items
    return spark.createDataFrame(pdf.map(_to_native), schema=schema)


def _encode_inputs(
    left_contents: list[dict] | None,
    right_contents: list[dict],
    predicate: str,
    representation_model: str,
    device: str,
    pca_dim: int,
) -> tuple[np.ndarray, np.ndarray, float]:
    t0 = time.perf_counter()
    if representation_model in SUPPORTED_CE_MODELS:
        left = (
            [{"text": predicate, "image": None} for _ in right_contents]
            if left_contents is None
            else left_contents
        )
        scores, hidden = encode_cross_encoder(
            left,
            right_contents,
            predicate,
            CrossEncoderConfig(model=representation_model, device=device),
        )
        features = project_pca_features(hidden, dim=pca_dim)
    else:
        scores, features, _ = encode_bi_encoder(
            left_contents, right_contents, predicate, representation_model, device=device
        )
    return scores, features, time.perf_counter() - t0


def sem_filter_impl(
    self,
    prompt: str,
    *,
    model: str = "google/gemma-4-26B-A4B-it",
    url: str = "http://127.0.0.1:8000/v1/chat/completions",
    representation_model: str = DEFAULT_CE_MODEL,
    device: str = "cuda",
    config: ProbeConfig | None = None,
    no_proxy: bool = False,
    concurrency: int = 128,
    oracle_session: OracleSession | None = None,
    precomputed_repr: tuple[np.ndarray, np.ndarray] | None = None,
):
    global _LAST_RESULT
    spark = self.sparkSession
    pdf = self.toPandas()
    n = len(pdf)
    if n == 0:
        return self

    cfg = config or ProbeConfig()
    columns = extract_columns(prompt) or pdf.columns.tolist()
    image_cols = extract_image_columns(prompt)
    records = pdf.to_dict("records")
    messages = [build_row_message(r, prompt, columns, image_cols) for r in records]

    if oracle_session is not None:
        session = oracle_session
    else:
        prep_limit = None if no_proxy else cfg.preparation_budget(n)
        session = OracleSession(
            n,
            preparation_limit=prep_limit,
            request_factory=lambda: OpenAIOracleRequest(
                dict(enumerate(messages)),
                model=model,
                base_url=url,
                system_prompt=FILTER_SYSTEM_PROMPT,
            ),
            concurrency=concurrency,
            system_prompt=FILTER_SYSTEM_PROMPT,
        )

    if no_proxy:
        labels = session.label_ids(list(range(n)), stage="fallback")
        mask = labels == 1
        _LAST_RESULT = ProbeExecutionResult(
            predictions=mask,
            refined_scores=None,
            calibrated_probabilities=None,
            labeled_indices=np.arange(n, dtype=np.int64),
            calib_indices=np.zeros(0, dtype=np.int64),
            routed_indices=np.zeros(0, dtype=np.int64),
            delegation_rate=1.0,
            whole_query_fallback=False,
            stage_seconds={"llm_calling": session.llm_seconds},
            diagnostics={"mode": "no_proxy"},
        )
        return _pandas_to_spark(spark, pdf[mask].reset_index(drop=True), schema=self.schema)

    if precomputed_repr is not None:
        scores, features = precomputed_repr
        emb_s = 0.0
    else:
        contents = row_contents(records, columns, image_cols)
        scores, features, emb_s = _encode_inputs(
            None, contents, prompt, representation_model, device, cfg.refinement.pca_dim
        )

    res = execute_probe(
        features=features,
        scores=scores,
        oracle=session,
        config=cfg,
        embedding_seconds=emb_s,
    )
    _LAST_RESULT = res
    return _pandas_to_spark(
        spark, pdf[res.predictions].reset_index(drop=True), schema=self.schema
    )


def _assemble_join_df(
    spark,
    left_pdf: pd.DataFrame,
    right_pdf: pd.DataFrame,
    left_records: list[dict],
    right_records: list[dict],
    matched_pairs: list[tuple[int, int]],
):
    left_cols = list(left_pdf.columns)
    right_cols = list(right_pdf.columns)
    overlap = set(left_cols) & set(right_cols)
    if not matched_pairs:
        from pyspark.sql.types import StringType, StructField, StructType

        fields = [
            StructField(f"left_{c}" if c in overlap else c, StringType(), True)
            for c in left_cols
        ] + [
            StructField(f"right_{c}" if c in overlap else c, StringType(), True)
            for c in right_cols
        ]
        return _pandas_to_spark(spark, pd.DataFrame(), schema=StructType(fields))

    rows = [
        {
            **{
                (f"left_{c}" if c in overlap else c): v
                for c, v in left_records[i].items()
            },
            **{
                (f"right_{c}" if c in overlap else c): v
                for c, v in right_records[j].items()
            },
        }
        for i, j in matched_pairs
    ]
    return _pandas_to_spark(spark, pd.DataFrame(rows))


def sem_join_impl(
    self,
    right,
    prompt: str,
    *,
    model: str = "google/gemma-4-26B-A4B-it",
    url: str = "http://127.0.0.1:8000/v1/chat/completions",
    representation_model: str = DEFAULT_CE_MODEL,
    device: str = "cuda",
    config: ProbeConfig | None = None,
    exclude_self_pairs: bool = False,
    self_pair_id_columns: tuple[str, str] | None = None,
    no_proxy: bool = False,
    concurrency: int = 128,
    oracle_session: OracleSession | None = None,
    precomputed_repr: tuple[np.ndarray, np.ndarray] | None = None,
):
    global _LAST_RESULT
    spark = self.sparkSession
    left_pdf = self.toPandas()
    right_pdf = right.toPandas()
    n_left, n_right = len(left_pdf), len(right_pdf)
    if n_left == 0 or n_right == 0:
        return _assemble_join_df(spark, left_pdf, right_pdf, [], [], [])

    cfg = config or ProbeConfig()
    all_cols = extract_columns(prompt)
    left_cols = [c for c in all_cols if c in left_pdf.columns] or left_pdf.columns.tolist()
    right_cols = [c for c in all_cols if c in right_pdf.columns] or right_pdf.columns.tolist()
    image_cols = extract_image_columns(prompt)
    left_records = left_pdf.to_dict("records")
    right_records = right_pdf.to_dict("records")

    pairs = [(i, j) for i in range(n_left) for j in range(n_right)]
    if exclude_self_pairs:
        pairs = exclude_reflexive_pairs(
            pairs, left_records, right_records, self_pair_id_columns
        )
    n = len(pairs)
    messages = [
        build_pair_message(
            left_records[i], right_records[j], prompt, left_cols, right_cols, image_cols
        )
        for i, j in pairs
    ]

    if oracle_session is not None:
        session = oracle_session
    else:
        prep_limit = None if no_proxy else cfg.preparation_budget(n)
        session = OracleSession(
            n,
            preparation_limit=prep_limit,
            request_factory=lambda: OpenAIOracleRequest(
                dict(enumerate(messages)),
                model=model,
                base_url=url,
                system_prompt=JOIN_SYSTEM_PROMPT,
            ),
            concurrency=concurrency,
            system_prompt=JOIN_SYSTEM_PROMPT,
        )

    if no_proxy:
        labels = session.label_ids(list(range(n)), stage="fallback")
        mask = labels == 1
        matched = [p for p, keep in zip(pairs, mask.tolist()) if keep]
        _LAST_RESULT = ProbeExecutionResult(
            predictions=mask,
            refined_scores=None,
            calibrated_probabilities=None,
            labeled_indices=np.arange(n, dtype=np.int64),
            calib_indices=np.zeros(0, dtype=np.int64),
            routed_indices=np.zeros(0, dtype=np.int64),
            delegation_rate=1.0,
            whole_query_fallback=False,
            stage_seconds={"llm_calling": session.llm_seconds},
            diagnostics={"mode": "no_proxy"},
        )
        return _assemble_join_df(
            spark, left_pdf, right_pdf, left_records, right_records, matched
        )

    if precomputed_repr is not None:
        scores, features = precomputed_repr
        emb_s = 0.0
    else:
        left_c = row_contents(left_records, left_cols, image_cols)
        right_c = row_contents(right_records, right_cols, image_cols)
        pair_left = [left_c[i] for i, _ in pairs]
        pair_right = [right_c[j] for _, j in pairs]
        scores, features, emb_s = _encode_inputs(
            pair_left,
            pair_right,
            prompt,
            representation_model,
            device,
            cfg.refinement.pca_dim,
        )

    res = execute_probe(
        features=features,
        scores=scores,
        oracle=session,
        config=cfg,
        embedding_seconds=emb_s,
    )
    _LAST_RESULT = res
    matched = [p for p, keep in zip(pairs, res.predictions.tolist()) if keep]
    return _assemble_join_df(
        spark, left_pdf, right_pdf, left_records, right_records, matched
    )


def register_semantic_operators() -> None:
    from pyspark.sql import DataFrame

    DataFrame.sem_filter = sem_filter_impl
    DataFrame.sem_join = sem_join_impl
