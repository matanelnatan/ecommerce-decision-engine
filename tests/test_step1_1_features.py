"""Step 1.1 verification: point-in-time feature causality, schema contract, and null checks."""

from __future__ import annotations

import json
import os
from pathlib import Path

import duckdb
import pyarrow.parquet as pq
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
CATEGORY = os.getenv("AMAZON_CATEGORY", "Appliances")

BASE_PARQUET = PROCESSED_DIR / f"{CATEGORY}_dataset_base.parquet"
FEATURES_PARQUET = PROCESSED_DIR / f"{CATEGORY}_features.parquet"
SCHEMA_JSON = PROCESSED_DIR / f"{CATEGORY}_feature_schema.json"


@pytest.fixture(scope="module")
def feature_schema() -> dict:
    assert SCHEMA_JSON.exists(), (
        f"Schema contract not found at {SCHEMA_JSON}. "
        f"Run: python -m src.phase1.build_features --category {CATEGORY}"
    )
    return json.loads(SCHEMA_JSON.read_text(encoding="utf-8"))


def test_features_parquet_and_schema_exist(feature_schema: dict) -> None:
    assert FEATURES_PARQUET.exists() and FEATURES_PARQUET.stat().st_size > 0
    schema = pq.read_schema(FEATURES_PARQUET)
    col_names = set(schema.names)

    for col in feature_schema["feature_columns"]:
        assert col in col_names, f"Missing declared feature column: {col}"

    # Anti-leakage contract: post-purchase fields must never appear in feature_columns
    declared = set(feature_schema["feature_columns"])
    forbidden = set(feature_schema["excluded_post_purchase_columns"])
    assert declared.isdisjoint(forbidden), f"Leakage columns in feature list: {declared & forbidden}"


def test_row_conservation_and_no_nans() -> None:
    base_sql = BASE_PARQUET.as_posix().replace("'", "''")
    feat_sql = FEATURES_PARQUET.as_posix().replace("'", "''")

    con = duckdb.connect(":memory:")
    try:
        base_cnt = con.execute(f"SELECT COUNT(*) FROM read_parquet('{base_sql}')").fetchone()[0]
        feat_cnt = con.execute(f"SELECT COUNT(*) FROM read_parquet('{feat_sql}')").fetchone()[0]
        assert feat_cnt == base_cnt, "Feature build must conserve exact row count"

        checks = con.execute(
            f"""
            SELECT
                SUM(CASE WHEN prod_prior_neg_rate IS NULL OR isnan(prod_prior_neg_rate) THEN 1 ELSE 0 END) AS bad_neg,
                SUM(CASE WHEN prod_90d_neg_rate IS NULL OR isnan(prod_90d_neg_rate) THEN 1 ELSE 0 END) AS bad_90d,
                SUM(CASE WHEN cat_90d_neg_rate IS NULL OR isnan(cat_90d_neg_rate) THEN 1 ELSE 0 END) AS bad_cat,
                SUM(CASE WHEN price_usd_filled IS NULL OR price_usd_filled <= 0 THEN 1 ELSE 0 END) AS bad_price,
                SUM(CASE WHEN is_cold_start_product = 1 AND (prod_90d_reviews <> 0 OR prod_365d_reviews <> 0) THEN 1 ELSE 0 END) AS bad_cold
            FROM read_parquet('{feat_sql}')
            """
        ).fetchone()
    finally:
        con.close()

    assert checks == (0, 0, 0, 0, 0), f"Invariant violation in features: {checks}"


def test_predictive_signal_sanity_on_train() -> None:
    feat_sql = FEATURES_PARQUET.as_posix().replace("'", "''")
    con = duckdb.connect(":memory:")
    try:
        # Products with high historical defect rate (>0.30) must show higher actual future target_negative
        # than products with low historical defect rate (<0.10)
        rows = dict(
            con.execute(
                f"""
                SELECT
                    CASE
                        WHEN prod_prior_neg_rate < 0.10 THEN 'low_risk'
                        WHEN prod_prior_neg_rate > 0.30 THEN 'high_risk'
                        ELSE 'mid'
                    END AS bucket,
                    AVG(target_negative) AS actual_neg_rate
                FROM read_parquet('{feat_sql}')
                WHERE split = 'train' AND prior_product_reviews >= 5
                GROUP BY 1
                """
            ).fetchall()
        )
    finally:
        con.close()

    print(f"\n[Step 1.1 Signal Sanity - Train] {rows}")
    assert rows["high_risk"] > rows["low_risk"] + 0.10, (
        "Point-in-time historical defect rate must strongly separate future defect outcomes"
    )