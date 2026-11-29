"""Step 0.4 verification: strict temporal isolation, zero leakage, and lineage artifacts."""

from __future__ import annotations

import json
import os
from pathlib import Path

import duckdb
import pyarrow.parquet as pq
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
LINEAGE_DIR = PROJECT_ROOT / "artifacts" / "lineage"
CATEGORY = os.getenv("AMAZON_CATEGORY", "Appliances")

BASE_PARQUET = PROCESSED_DIR / f"{CATEGORY}_dataset_base.parquet"
REVIEWS_PARQUET = PROCESSED_DIR / f"{CATEGORY}_reviews.parquet"


def test_base_dataset_and_lineage_exist() -> None:
    assert BASE_PARQUET.exists() and BASE_PARQUET.stat().st_size > 0
    assert (LINEAGE_DIR / "step0_3_parquet.json").exists()
    assert (LINEAGE_DIR / "step0_4_temporal_split.json").exists()
    mermaid_file = LINEAGE_DIR / "pipeline_lineage.md"
    assert mermaid_file.exists()
    content = mermaid_file.read_text(encoding="utf-8")
    assert "```mermaid" in content
    assert "STEP0_3_PARQUET --> STEP0_4_TEMPORAL_SPLIT" in content


def test_no_static_snapshot_leakage_in_base_dataset() -> None:
    schema = pq.read_schema(BASE_PARQUET)
    cols = set(schema.names)
    # Static full-dataset rating aggregates must NOT enter the modeling base table
    assert "meta_average_rating" not in cols
    assert "meta_rating_number" not in cols
    assert "average_rating" not in cols
    assert "rating_number" not in cols


def test_strict_chronological_split_boundaries() -> None:
    base_sql = BASE_PARQUET.as_posix().replace("'", "''")
    rev_sql = REVIEWS_PARQUET.as_posix().replace("'", "''")

    con = duckdb.connect(":memory:")
    try:
        orig_count = con.execute(f"SELECT COUNT(*) FROM read_parquet('{rev_sql}')").fetchone()[0]
        base_count = con.execute(f"SELECT COUNT(*) FROM read_parquet('{base_sql}')").fetchone()[0]
        assert base_count == orig_count, "Row count must be conserved exactly across split assignment"

        bounds = dict(
            con.execute(
                f"""
                SELECT
                    split,
                    STRUCT_PACK(min_ts := MIN(review_ts), max_ts := MAX(review_ts))
                FROM read_parquet('{base_sql}')
                GROUP BY split
                """
            ).fetchall()
        )
    finally:
        con.close()

    assert set(bounds.keys()) == {"warmup", "train", "val", "test"}
    assert bounds["warmup"]["max_ts"] < bounds["train"]["min_ts"]
    assert bounds["train"]["max_ts"] < bounds["val"]["min_ts"]
    assert bounds["val"]["max_ts"] < bounds["test"]["min_ts"]


def test_prior_product_reviews_strictly_past() -> None:
    base_sql = BASE_PARQUET.as_posix().replace("'", "''")
    con = duckdb.connect(":memory:")
    try:
        # First ever review timestamp for each product must have prior_product_reviews == 0
        # and is_cold_start_product == True
        violations = con.execute(
            f"""
            WITH first_ts AS (
                SELECT parent_asin, MIN(review_ts) AS min_ts
                FROM read_parquet('{base_sql}')
                GROUP BY parent_asin
            )
            SELECT COUNT(*)
            FROM read_parquet('{base_sql}') b
            INNER JOIN first_ts f
                ON b.parent_asin = f.parent_asin
               AND b.review_ts = f.min_ts
            WHERE b.prior_product_reviews <> 0
               OR b.is_cold_start_product IS NOT TRUE
            """
        ).fetchone()[0]

        # Monotonicity check: prior_product_reviews can never decrease over time for a product
        non_monotonic = con.execute(
            f"""
            SELECT COUNT(*)
            FROM (
                SELECT
                    prior_product_reviews,
                    LAG(prior_product_reviews) OVER (
                        PARTITION BY parent_asin ORDER BY review_ts ASC
                    ) AS prev_prior
                FROM read_parquet('{base_sql}')
            )
            WHERE prev_prior IS NOT NULL AND prior_product_reviews < prev_prior
            """
        ).fetchone()[0]
    finally:
        con.close()

    assert violations == 0, "First-timestamp reviews must have prior_product_reviews == 0"
    assert non_monotonic == 0, "prior_product_reviews must be monotonically non-decreasing"