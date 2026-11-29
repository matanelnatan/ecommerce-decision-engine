"""Step 0.3: Clean raw Amazon Reviews 2023 JSONL.GZ files, convert to Parquet, and profile."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import duckdb

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DATA_DIR = PROJECT_ROOT / "data" / "processed"
DEFAULT_CATEGORY = "Appliances"


def _sql_path(path: Path) -> str:
    """Escape a filesystem path for safe embedding inside single-quoted DuckDB SQL."""
    return path.as_posix().replace("'", "''")


def build_reviews_parquet(
    con: duckdb.DuckDBPyConnection,
    raw_reviews_path: Path,
    out_reviews_path: Path,
) -> dict[str, Any]:
    """Clean, deduplicate, sort chronologically, and write reviews to ZSTD Parquet."""
    raw_sql = _sql_path(raw_reviews_path)
    tmp_path = out_reviews_path.with_name(out_reviews_path.name + ".tmp")
    tmp_sql = _sql_path(tmp_path)

    if tmp_path.exists():
        tmp_path.unlink()

    con.execute(
        f"""
        CREATE OR REPLACE TEMP VIEW raw_reviews_view AS
        SELECT
            TRIM(asin) AS asin,
            TRIM(parent_asin) AS parent_asin,
            TRIM(user_id) AS user_id,
            CAST(rating AS DOUBLE) AS rating,
            COALESCE(TRIM(title), '') AS title,
            COALESCE(TRIM(text), '') AS text,
            CAST(timestamp AS BIGINT) AS timestamp_raw,
            COALESCE(verified_purchase, FALSE)::BOOLEAN AS verified_purchase,
            GREATEST(COALESCE(helpful_vote, 0), 0)::INTEGER AS helpful_vote
        FROM read_json(
            '{raw_sql}',
            format = 'newline_delimited',
            auto_detect = false,
            columns = {{
                asin: 'VARCHAR',
                parent_asin: 'VARCHAR',
                user_id: 'VARCHAR',
                rating: 'DOUBLE',
                title: 'VARCHAR',
                text: 'VARCHAR',
                timestamp: 'BIGINT',
                verified_purchase: 'BOOLEAN',
                helpful_vote: 'BIGINT'
            }}
        )
        """
    )

    raw_count = con.execute("SELECT COUNT(*) FROM raw_reviews_view").fetchone()[0]

    con.execute(
        """
        CREATE OR REPLACE TEMP VIEW cleaned_reviews_view AS
        WITH filtered AS (
            SELECT
                asin,
                parent_asin,
                user_id,
                rating,
                title,
                text,
                CASE
                    WHEN timestamp_raw > 100000000000 THEN CAST(epoch_ms(timestamp_raw) AS TIMESTAMP)
                    ELSE CAST(to_timestamp(timestamp_raw) AS TIMESTAMP)
                END AS review_ts,
                verified_purchase,
                helpful_vote,
                LENGTH(title)::INTEGER AS title_char_len,
                LENGTH(text)::INTEGER AS text_char_len
            FROM raw_reviews_view
            WHERE parent_asin IS NOT NULL AND parent_asin <> ''
              AND user_id IS NOT NULL AND user_id <> ''
              AND rating BETWEEN 1.0 AND 5.0
              AND timestamp_raw IS NOT NULL AND timestamp_raw > 0
        ),
        deduped AS (
            SELECT
                *,
                ROW_NUMBER() OVER (
                    PARTITION BY user_id, parent_asin, COALESCE(asin, ''), review_ts, rating, title, text
                    ORDER BY helpful_vote DESC
                ) AS rn
            FROM filtered
        )
        SELECT
            asin,
            parent_asin,
            user_id,
            rating,
            review_ts,
            CAST(review_ts AS DATE) AS review_date,
            EXTRACT(YEAR FROM review_ts)::INTEGER AS review_year,
            verified_purchase,
            helpful_vote,
            title,
            text,
            title_char_len,
            text_char_len
        FROM deduped
        WHERE rn = 1
        ORDER BY review_ts ASC, parent_asin ASC, user_id ASC
        """
    )

    con.execute(
        f"""
        COPY (SELECT * FROM cleaned_reviews_view)
        TO '{tmp_sql}'
        (FORMAT PARQUET, COMPRESSION ZSTD, ROW_GROUP_SIZE 100000)
        """
    )
    tmp_path.replace(out_reviews_path)

    out_sql = _sql_path(out_reviews_path)
    stats_row = con.execute(
        f"""
        SELECT
            COUNT(*) AS clean_rows,
            COUNT(DISTINCT parent_asin) AS unique_products,
            COUNT(DISTINCT user_id) AS unique_users,
            ROUND(AVG(rating), 4) AS avg_rating,
            ROUND(AVG(CASE WHEN verified_purchase THEN 1.0 ELSE 0.0 END), 4) AS verified_rate,
            ROUND(AVG(CASE WHEN text_char_len = 0 THEN 1.0 ELSE 0.0 END), 4) AS empty_text_rate,
            MIN(review_ts)::VARCHAR AS min_review_ts,
            MAX(review_ts)::VARCHAR AS max_review_ts
        FROM read_parquet('{out_sql}')
        """
    ).fetchone()

    rating_dist_rows = con.execute(
        f"""
        SELECT rating, COUNT(*) AS cnt
        FROM read_parquet('{out_sql}')
        GROUP BY rating
        ORDER BY rating
        """
    ).fetchall()

    yearly_rows = con.execute(
        f"""
        SELECT review_year, COUNT(*) AS cnt
        FROM read_parquet('{out_sql}')
        GROUP BY review_year
        ORDER BY review_year
        """
    ).fetchall()

    return {
        "raw_rows": int(raw_count),
        "clean_rows": int(stats_row[0]),
        "dropped_or_deduped_rows": int(raw_count - stats_row[0]),
        "unique_products": int(stats_row[1]),
        "unique_users": int(stats_row[2]),
        "avg_rating": float(stats_row[3]),
        "verified_purchase_rate": float(stats_row[4]),
        "empty_text_rate": float(stats_row[5]),
        "min_review_ts": stats_row[6],
        "max_review_ts": stats_row[7],
        "rating_distribution": {str(r): int(c) for r, c in rating_dist_rows},
        "yearly_counts": {str(y): int(c) for y, c in yearly_rows},
        "raw_size_mb": round(raw_reviews_path.stat().st_size / (1024 * 1024), 2),
        "parquet_size_mb": round(out_reviews_path.stat().st_size / (1024 * 1024), 2),
    }


def build_meta_parquet(
    con: duckdb.DuckDBPyConnection,
    raw_meta_path: Path,
    out_meta_path: Path,
) -> dict[str, Any]:
    """Clean, parse prices, normalize categories, and write metadata to ZSTD Parquet."""
    raw_sql = _sql_path(raw_meta_path)
    tmp_path = out_meta_path.with_name(out_meta_path.name + ".tmp")
    tmp_sql = _sql_path(tmp_path)

    if tmp_path.exists():
        tmp_path.unlink()

    con.execute(
        f"""
        CREATE OR REPLACE TEMP VIEW raw_meta_view AS
        SELECT
            TRIM(parent_asin) AS parent_asin,
            COALESCE(TRIM(main_category), '') AS main_category,
            COALESCE(TRIM(title), '') AS title,
            CAST(average_rating AS DOUBLE) AS meta_average_rating,
            CAST(rating_number AS BIGINT) AS meta_rating_number,
            TRIM(price) AS price_raw,
            COALESCE(TRIM(store), '') AS store,
            COALESCE(categories, []::VARCHAR[]) AS categories,
            COALESCE(features, []::VARCHAR[]) AS features,
            COALESCE(description, []::VARCHAR[]) AS description,
            COALESCE(CAST(details AS VARCHAR), '{{}}') AS details_json
        FROM read_json(
            '{raw_sql}',
            format = 'newline_delimited',
            auto_detect = false,
            columns = {{
                parent_asin: 'VARCHAR',
                main_category: 'VARCHAR',
                title: 'VARCHAR',
                average_rating: 'DOUBLE',
                rating_number: 'BIGINT',
                price: 'VARCHAR',
                store: 'VARCHAR',
                categories: 'VARCHAR[]',
                features: 'VARCHAR[]',
                description: 'VARCHAR[]',
                details: 'JSON'
            }}
        )
        """
    )

    raw_count = con.execute("SELECT COUNT(*) FROM raw_meta_view").fetchone()[0]

    con.execute(
        """
        CREATE OR REPLACE TEMP VIEW cleaned_meta_view AS
        WITH parsed AS (
            SELECT
                parent_asin,
                main_category,
                title,
                meta_average_rating,
                meta_rating_number,
                price_raw,
                TRY_CAST(
                    NULLIF(
                        regexp_extract(REPLACE(COALESCE(price_raw, ''), ',', ''), '([0-9]+(?:\\.[0-9]+)?)', 1),
                        ''
                    ) AS DOUBLE
                ) AS parsed_price,
                COALESCE(price_raw LIKE '%-%', FALSE) AS is_price_range,
                store,
                categories,
                COALESCE(list_last(categories), '') AS category_leaf,
                len(categories)::INTEGER AS category_depth,
                array_to_string(categories, ' > ') AS category_path,
                array_to_string(features, ' | ') AS features_text,
                array_to_string(description, ' ') AS description_text,
                details_json,
                ROW_NUMBER() OVER (
                    PARTITION BY parent_asin
                    ORDER BY meta_rating_number DESC NULLS LAST
                ) AS rn
            FROM raw_meta_view
            WHERE parent_asin IS NOT NULL AND parent_asin <> ''
        )
        SELECT
            parent_asin,
            main_category,
            title,
            store,
            CASE
                WHEN parsed_price IS NOT NULL AND parsed_price > 0 AND parsed_price < 100000
                THEN parsed_price
                ELSE NULL
            END AS price_usd,
            (parsed_price IS NOT NULL AND parsed_price > 0 AND parsed_price < 100000) AS has_valid_price,
            is_price_range,
            price_raw,
            meta_average_rating,
            meta_rating_number,
            category_leaf,
            category_depth,
            category_path,
            categories,
            features_text,
            description_text,
            details_json
        FROM parsed
        WHERE rn = 1
        ORDER BY parent_asin ASC
        """
    )

    con.execute(
        f"""
        COPY (SELECT * FROM cleaned_meta_view)
        TO '{tmp_sql}'
        (FORMAT PARQUET, COMPRESSION ZSTD, ROW_GROUP_SIZE 50000)
        """
    )
    tmp_path.replace(out_meta_path)

    out_sql = _sql_path(out_meta_path)
    meta_stats = con.execute(
        f"""
        SELECT
            COUNT(*) AS clean_products,
            COUNT(price_usd) AS valid_price_count,
            ROUND(AVG(CASE WHEN has_valid_price THEN 1.0 ELSE 0.0 END), 4) AS price_coverage_rate,
            ROUND(QUANTILE_CONT(price_usd, 0.10), 2) AS price_p10,
            ROUND(QUANTILE_CONT(price_usd, 0.50), 2) AS price_p50,
            ROUND(QUANTILE_CONT(price_usd, 0.90), 2) AS price_p90,
            ROUND(AVG(CASE WHEN store <> '' THEN 1.0 ELSE 0.0 END), 4) AS store_coverage_rate
        FROM read_parquet('{out_sql}')
        """
    ).fetchone()

    return {
        "raw_rows": int(raw_count),
        "clean_products": int(meta_stats[0]),
        "valid_price_count": int(meta_stats[1]),
        "price_coverage_rate": float(meta_stats[2]),
        "price_p10_usd": float(meta_stats[3]) if meta_stats[3] is not None else None,
        "price_median_usd": float(meta_stats[4]) if meta_stats[4] is not None else None,
        "price_p90_usd": float(meta_stats[5]) if meta_stats[5] is not None else None,
        "store_coverage_rate": float(meta_stats[6]),
        "raw_size_mb": round(raw_meta_path.stat().st_size / (1024 * 1024), 2),
        "parquet_size_mb": round(out_meta_path.stat().st_size / (1024 * 1024), 2),
    }


def compute_join_coverage(
    con: duckdb.DuckDBPyConnection,
    reviews_parquet: Path,
    meta_parquet: Path,
) -> dict[str, Any]:
    """Measure referential coverage between cleaned reviews and cleaned metadata."""
    rev_sql = _sql_path(reviews_parquet)
    meta_sql = _sql_path(meta_parquet)

    row = con.execute(
        f"""
        SELECT
            COUNT(*) AS total_reviews,
            SUM(CASE WHEN m.parent_asin IS NOT NULL THEN 1 ELSE 0 END) AS matched_reviews,
            ROUND(AVG(CASE WHEN m.parent_asin IS NOT NULL THEN 1.0 ELSE 0.0 END), 5) AS review_join_rate,
            ROUND(AVG(CASE WHEN m.price_usd IS NOT NULL THEN 1.0 ELSE 0.0 END), 5) AS review_with_price_rate
        FROM read_parquet('{rev_sql}') r
        LEFT JOIN read_parquet('{meta_sql}') m
            ON r.parent_asin = m.parent_asin
        """
    ).fetchone()

    return {
        "total_reviews": int(row[0]),
        "matched_reviews": int(row[1]),
        "review_join_rate": float(row[2]),
        "review_with_price_rate": float(row[3]),
    }


def run_pipeline(
    category: str = DEFAULT_CATEGORY,
    raw_dir: Path = RAW_DATA_DIR,
    processed_dir: Path = PROCESSED_DATA_DIR,
) -> dict[str, Any]:
    """Execute end-to-end Step 0.3 Parquet conversion and profiling for a category."""
    raw_reviews = raw_dir / f"{category}.jsonl.gz"
    raw_meta = raw_dir / f"meta_{category}.jsonl.gz"

    if not raw_reviews.exists() or not raw_meta.exists():
        raise FileNotFoundError(
            f"Missing raw files in {raw_dir}. Run Step 0.2 downloader first."
        )

    processed_dir.mkdir(parents=True, exist_ok=True)
    out_reviews = processed_dir / f"{category}_reviews.parquet"
    out_meta = processed_dir / f"meta_{category}.parquet"
    out_profile = processed_dir / f"{category}_profile.json"

    con = duckdb.connect(":memory:")
    try:
        print(f"[INFO] Building {out_reviews.name} from {raw_reviews.name}...")
        reviews_profile = build_reviews_parquet(con, raw_reviews, out_reviews)

        print(f"[INFO] Building {out_meta.name} from {raw_meta.name}...")
        meta_profile = build_meta_parquet(con, raw_meta, out_meta)

        join_profile = compute_join_coverage(con, out_reviews, out_meta)
    finally:
        con.close()

    profile = {
        "category": category,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "artifacts": {
            "reviews_parquet": out_reviews.name,
            "meta_parquet": out_meta.name,
        },
        "reviews": reviews_profile,
        "meta": meta_profile,
        "join_coverage": join_profile,
    }

    out_profile.write_text(
        json.dumps(profile, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print(
        f"[OK] Reviews Parquet: {reviews_profile['clean_rows']:,} rows | "
        f"{reviews_profile['raw_size_mb']} MB -> {reviews_profile['parquet_size_mb']} MB | "
        f"range={reviews_profile['min_review_ts'][:10]}..{reviews_profile['max_review_ts'][:10]}"
    )
    print(
        f"[OK] Meta Parquet:    {meta_profile['clean_products']:,} products | "
        f"valid_price={meta_profile['valid_price_count']:,} ({meta_profile['price_coverage_rate']*100:.1f}%) | "
        f"median_price=${meta_profile['price_median_usd']}"
    )
    print(
        f"[OK] Join Coverage:   {join_profile['review_join_rate']*100:.3f}% reviews matched | "
        f"{join_profile['review_with_price_rate']*100:.1f}% reviews have valid product price"
    )
    print(f"[OK] Profile saved to {out_profile}")
    return profile


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert raw Amazon Reviews 2023 JSONL.GZ files to Parquet and profile."
    )
    parser.add_argument(
        "--category",
        default=DEFAULT_CATEGORY,
        help=f"Category name (default: {DEFAULT_CATEGORY})",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    run_pipeline(category=args.category)
    return 0


if __name__ == "__main__":
    sys.exit(main())