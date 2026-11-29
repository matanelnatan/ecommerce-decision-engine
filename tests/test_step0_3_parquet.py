"""Step 0.3 verification: Parquet artifacts, schema integrity, temporal sorting, and anti-leakage checks."""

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

REVIEWS_PARQUET = PROCESSED_DIR / f"{CATEGORY}_reviews.parquet"
META_PARQUET = PROCESSED_DIR / f"meta_{CATEGORY}.parquet"
PROFILE_PATH = PROCESSED_DIR / f"{CATEGORY}_profile.json"


@pytest.fixture(scope="module")
def profile() -> dict:
    assert PROFILE_PATH.exists(), (
        f"Profile not found at {PROFILE_PATH}. "
        f"Run: python -m src.phase0.build_parquet --category {CATEGORY}"
    )
    return json.loads(PROFILE_PATH.read_text(encoding="utf-8"))


def test_parquet_artifacts_exist(profile: dict) -> None:
    assert REVIEWS_PARQUET.exists() and REVIEWS_PARQUET.stat().st_size > 0
    assert META_PARQUET.exists() and META_PARQUET.stat().st_size > 0
    assert profile["category"] == CATEGORY
    assert profile["reviews"]["clean_rows"] > 1_000_000
    assert profile["meta"]["clean_products"] > 50_000


def test_reviews_parquet_schema_and_invariants() -> None:
    schema = pq.read_schema(REVIEWS_PARQUET)
    expected_cols = {
        "asin",
        "parent_asin",
        "user_id",
        "rating",
        "review_ts",
        "review_date",
        "review_year",
        "verified_purchase",
        "helpful_vote",
        "title",
        "text",
        "title_char_len",
        "text_char_len",
    }
    assert expected_cols.issubset(set(schema.names))

    rev_sql = REVIEWS_PARQUET.as_posix().replace("'", "''")
    con = duckdb.connect(":memory:")
    try:
        checks = con.execute(
            f"""
            SELECT
                COUNT(*) AS total_rows,
                SUM(CASE WHEN parent_asin IS NULL OR parent_asin = '' THEN 1 ELSE 0 END) AS bad_asin,
                SUM(CASE WHEN user_id IS NULL OR user_id = '' THEN 1 ELSE 0 END) AS bad_user,
                SUM(CASE WHEN rating < 1.0 OR rating > 5.0 OR rating IS NULL THEN 1 ELSE 0 END) AS bad_rating,
                SUM(CASE WHEN review_ts IS NULL THEN 1 ELSE 0 END) AS bad_ts,
                SUM(CASE WHEN prev_ts IS NOT NULL AND review_ts < prev_ts THEN 1 ELSE 0 END) AS out_of_order
            FROM (
                SELECT
                    parent_asin,
                    user_id,
                    rating,
                    review_ts,
                    LAG(review_ts) OVER () AS prev_ts
                FROM read_parquet('{rev_sql}')
            )
            """
        ).fetchone()
    finally:
        con.close()

    total_rows, bad_asin, bad_user, bad_rating, bad_ts, out_of_order = checks
    assert total_rows > 1_000_000
    assert bad_asin == 0
    assert bad_user == 0
    assert bad_rating == 0
    assert bad_ts == 0
    assert out_of_order == 0, "Reviews Parquet must be physically sorted by review_ts ascending"


def test_meta_parquet_schema_uniqueness_and_anti_leakage() -> None:
    schema = pq.read_schema(META_PARQUET)
    col_names = set(schema.names)

    # Anti-leakage: snapshot rating aggregates must carry explicit meta_ prefix
    assert "meta_average_rating" in col_names
    assert "meta_rating_number" in col_names
    assert "average_rating" not in col_names
    assert "rating_number" not in col_names

    meta_sql = META_PARQUET.as_posix().replace("'", "''")
    con = duckdb.connect(":memory:")
    try:
        checks = con.execute(
            f"""
            SELECT
                COUNT(*) AS total_rows,
                COUNT(DISTINCT parent_asin) AS unique_asins,
                SUM(CASE WHEN price_usd IS NOT NULL AND (price_usd <= 0 OR price_usd >= 100000) THEN 1 ELSE 0 END) AS bad_prices
            FROM read_parquet('{meta_sql}')
            """
        ).fetchone()
    finally:
        con.close()

    total_rows, unique_asins, bad_prices = checks
    assert total_rows == unique_asins, "meta Parquet must have unique parent_asin primary key"
    assert bad_prices == 0


def test_join_coverage_threshold(profile: dict) -> None:
    join_rate = profile["join_coverage"]["review_join_rate"]
    price_rate = profile["join_coverage"]["review_with_price_rate"]
    print(
        f"\n[Step 0.3 Profile - {CATEGORY}] "
        f"reviews={profile['reviews']['clean_rows']:,} | "
        f"join_rate={join_rate*100:.3f}% | "
        f"reviews_with_price={price_rate*100:.1f}% | "
        f"median_price=${profile['meta']['price_median_usd']}"
    )
    assert join_rate >= 0.99, f"Expected >= 99% review-to-meta join rate, got {join_rate:.4f}"