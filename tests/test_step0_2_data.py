"""Step 0.2 verification: raw data integrity, schema compliance, and DuckDB readability."""

from __future__ import annotations

import gzip
import hashlib
import json
import os
from pathlib import Path

import duckdb
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
CATEGORY = os.getenv("AMAZON_CATEGORY", "Appliances")
MANIFEST_PATH = RAW_DATA_DIR / f"{CATEGORY}_manifest.json"


def _sha256(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


@pytest.fixture(scope="module")
def manifest() -> dict:
    assert MANIFEST_PATH.exists(), (
        f"Manifest not found at {MANIFEST_PATH}. "
        f"Run: python -m src.phase0.download_data --category {CATEGORY}"
    )
    return json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))


def test_manifest_structure(manifest: dict) -> None:
    assert manifest["category"] == CATEGORY
    assert "updated_at_utc" in manifest
    assert set(manifest["files"].keys()) == {"reviews", "meta"}
    for kind, entry in manifest["files"].items():
        assert entry["size_bytes"] > 0, f"{kind} size_bytes must be positive"
        assert len(entry["sha256"]) == 64, f"{kind} sha256 must be 64 hex chars"


def test_raw_files_exist_and_match_checksum(manifest: dict) -> None:
    for kind, entry in manifest["files"].items():
        file_path = RAW_DATA_DIR / entry["filename"]
        assert file_path.exists(), f"Missing {kind} file: {file_path}"
        assert file_path.stat().st_size == entry["size_bytes"], (
            f"Size mismatch for {file_path.name}"
        )
        assert _sha256(file_path) == entry["sha256"], (
            f"SHA-256 mismatch for {file_path.name}"
        )


def test_reviews_sample_schema_and_ranges(manifest: dict) -> None:
    reviews_path = RAW_DATA_DIR / manifest["files"]["reviews"]["filename"]
    required = {
        "rating",
        "title",
        "text",
        "asin",
        "parent_asin",
        "user_id",
        "timestamp",
        "verified_purchase",
        "helpful_vote",
    }

    checked = 0
    with gzip.open(reviews_path, "rt", encoding="utf-8") as fh:
        for line in fh:
            rec = json.loads(line)
            assert required.issubset(rec.keys())
            assert 1.0 <= float(rec["rating"]) <= 5.0
            assert int(rec["timestamp"]) > 0
            assert isinstance(rec["parent_asin"], str) and len(rec["parent_asin"]) > 0
            assert isinstance(rec["user_id"], str) and len(rec["user_id"]) > 0
            assert isinstance(rec["verified_purchase"], bool)
            checked += 1
            if checked >= 1000:
                break

    assert checked == 1000


def test_meta_sample_schema_and_values(manifest: dict) -> None:
    meta_path = RAW_DATA_DIR / manifest["files"]["meta"]["filename"]
    required = {
        "main_category",
        "title",
        "average_rating",
        "rating_number",
        "parent_asin",
        "price",
        "store",
        "categories",
        "details",
    }

    checked = 0
    with gzip.open(meta_path, "rt", encoding="utf-8") as fh:
        for line in fh:
            rec = json.loads(line)
            assert required.issubset(rec.keys())
            assert isinstance(rec["parent_asin"], str) and len(rec["parent_asin"]) > 0
            assert isinstance(rec["categories"], list)
            assert isinstance(rec["details"], dict)
            checked += 1
            if checked >= 1000:
                break

    assert checked == 1000


def test_duckdb_reads_raw_jsonl_gz(manifest: dict) -> None:
    reviews_sql = (RAW_DATA_DIR / manifest["files"]["reviews"]["filename"]).as_posix().replace("'", "''")
    meta_sql = (RAW_DATA_DIR / manifest["files"]["meta"]["filename"]).as_posix().replace("'", "''")

    con = duckdb.connect(":memory:")
    try:
        review_stats = con.execute(
            f"""
            SELECT
                COUNT(*) AS total_reviews,
                COUNT(DISTINCT parent_asin) AS unique_products,
                COUNT(DISTINCT user_id) AS unique_users,
                ROUND(AVG(rating), 3) AS avg_rating
            FROM read_json(
                '{reviews_sql}',
                format = 'newline_delimited',
                auto_detect = false,
                columns = {{
                    parent_asin: 'VARCHAR',
                    user_id: 'VARCHAR',
                    rating: 'DOUBLE',
                    timestamp: 'BIGINT',
                    verified_purchase: 'BOOLEAN'
                }}
            )
            """
        ).fetchone()

        meta_stats = con.execute(
            f"""
            SELECT
                COUNT(*) AS total_meta_rows,
                COUNT(DISTINCT parent_asin) AS unique_meta_products,
                COUNT(price) AS non_null_prices
            FROM read_json(
                '{meta_sql}',
                format = 'newline_delimited',
                auto_detect = false,
                columns = {{
                    parent_asin: 'VARCHAR',
                    title: 'VARCHAR',
                    main_category: 'VARCHAR',
                    average_rating: 'DOUBLE',
                    rating_number: 'BIGINT',
                    price: 'VARCHAR'
                }}
            )
            """
        ).fetchone()
    finally:
        con.close()

    total_reviews, unique_products, unique_users, avg_rating = review_stats
    total_meta, unique_meta_products, non_null_prices = meta_stats

    print(
        f"\n[DuckDB Summary - {CATEGORY}] "
        f"reviews={total_reviews:,} | unique_products={unique_products:,} | "
        f"unique_users={unique_users:,} | avg_rating={avg_rating}"
    )
    print(
        f"[DuckDB Summary - meta_{CATEGORY}] "
        f"rows={total_meta:,} | unique_meta_products={unique_meta_products:,} | "
        f"non_null_prices={non_null_prices:,}"
    )

    assert total_reviews > 100_000
    assert total_meta > 10_000
    assert 1.0 <= avg_rating <= 5.0