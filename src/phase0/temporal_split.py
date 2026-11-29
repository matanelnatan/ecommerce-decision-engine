"""Step 0.4: Leakage-free temporal split, target definition, and lineage tracking."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import duckdb

from src.common.lineage import record_step_lineage

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DATA_DIR = PROJECT_ROOT / "data" / "processed"
DEFAULT_CATEGORY = "Appliances"

# Strict half-open chronological boundaries: [start, end)
WARMUP_END = "2015-01-01 00:00:00"
TRAIN_END = "2022-01-01 00:00:00"
VAL_END = "2023-01-01 00:00:00"


def _sql_path(path: Path) -> str:
    return path.as_posix().replace("'", "''")


def sync_step0_3_lineage(profile_path: Path) -> None:
    """Backfill Step 0.3 lineage artifact from existing profile JSON if present."""
    if not profile_path.exists():
        return
    prof = json.loads(profile_path.read_text(encoding="utf-8"))
    rev = prof["reviews"]
    meta = prof["meta"]
    join_cov = prof["join_coverage"]

    record_step_lineage(
        step_id="step0_3_parquet",
        step_name="Clean & Convert Raw JSONL.GZ to ZSTD Parquet",
        inputs={
            "raw_reviews_rows": rev["raw_rows"],
            "raw_meta_rows": meta["raw_rows"],
        },
        outputs={
            "reviews_parquet": prof["artifacts"]["reviews_parquet"],
            "meta_parquet": prof["artifacts"]["meta_parquet"],
        },
        metrics={
            "clean_rows": rev["clean_rows"],
            "dropped_rows": rev["dropped_or_deduped_rows"],
            "unique_products": rev["unique_products"],
            "unique_users": rev["unique_users"],
            "join_rate": join_cov["review_join_rate"],
            "reviews_with_price_rate": join_cov["review_with_price_rate"],
        },
    )


def build_temporal_dataset(
    category: str = DEFAULT_CATEGORY,
    processed_dir: Path = PROCESSED_DATA_DIR,
    warmup_end: str = WARMUP_END,
    train_end: str = TRAIN_END,
    val_end: str = VAL_END,
) -> dict[str, Any]:
    """Assign temporal splits, leakage-safe cold-start flags, and target variables."""
    reviews_path = processed_dir / f"{category}_reviews.parquet"
    meta_path = processed_dir / f"meta_{category}.parquet"
    profile_path = processed_dir / f"{category}_profile.json"
    out_base_path = processed_dir / f"{category}_dataset_base.parquet"

    if not reviews_path.exists() or not meta_path.exists():
        raise FileNotFoundError(
            f"Missing Parquet inputs in {processed_dir}. Run Step 0.3 first."
        )

    sync_step0_3_lineage(profile_path)

    rev_sql = _sql_path(reviews_path)
    meta_sql = _sql_path(meta_path)
    tmp_path = out_base_path.with_name(out_base_path.name + ".tmp")
    tmp_sql = _sql_path(tmp_path)

    if tmp_path.exists():
        tmp_path.unlink()

    con = duckdb.connect(":memory:")
    try:
        # Compute strictly past product review count (timestamp < current review_ts)
        # Grouping by (parent_asin, review_ts) first guarantees zero same-timestamp leakage.
        con.execute(
            f"""
            CREATE OR REPLACE TEMP VIEW product_ts_history AS
            WITH ts_counts AS (
                SELECT
                    parent_asin,
                    review_ts,
                    COUNT(*)::INTEGER AS same_ts_reviews
                FROM read_parquet('{rev_sql}')
                GROUP BY parent_asin, review_ts
            )
            SELECT
                parent_asin,
                review_ts,
                COALESCE(
                    SUM(same_ts_reviews) OVER (
                        PARTITION BY parent_asin
                        ORDER BY review_ts ASC
                        ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING
                    ),
                    0
                )::INTEGER AS prior_product_reviews
            FROM ts_counts
            """
        )

        con.execute(
            f"""
            CREATE OR REPLACE TEMP VIEW dataset_base_view AS
            SELECT
                r.asin,
                r.parent_asin,
                r.user_id,
                r.review_ts,
                r.review_date,
                r.review_year,
                CASE
                    WHEN r.review_ts < TIMESTAMP '{warmup_end}' THEN 'warmup'
                    WHEN r.review_ts < TIMESTAMP '{train_end}' THEN 'train'
                    WHEN r.review_ts < TIMESTAMP '{val_end}' THEN 'val'
                    ELSE 'test'
                END AS split,
                r.rating,
                CASE WHEN r.rating <= 2.0 THEN 1 ELSE 0 END::INTEGER AS target_negative,
                CASE WHEN r.rating >= 4.0 THEN 1 ELSE 0 END::INTEGER AS target_positive,
                r.verified_purchase,
                r.helpful_vote,
                r.title,
                r.text,
                r.title_char_len,
                r.text_char_len,
                h.prior_product_reviews,
                (h.prior_product_reviews = 0) AS is_cold_start_product,
                m.main_category,
                m.category_leaf,
                m.category_path,
                m.store,
                m.price_usd,
                m.has_valid_price
            FROM read_parquet('{rev_sql}') r
            INNER JOIN product_ts_history h
                ON r.parent_asin = h.parent_asin
               AND r.review_ts = h.review_ts
            LEFT JOIN read_parquet('{meta_sql}') m
                ON r.parent_asin = m.parent_asin
            ORDER BY r.review_ts ASC, r.parent_asin ASC, r.user_id ASC
            """
        )

        con.execute(
            f"""
            COPY (SELECT * FROM dataset_base_view)
            TO '{tmp_sql}'
            (FORMAT PARQUET, COMPRESSION ZSTD, ROW_GROUP_SIZE 100000)
            """
        )
        tmp_path.replace(out_base_path)

        base_sql = _sql_path(out_base_path)
        split_rows = con.execute(
            f"""
            SELECT
                split,
                COUNT(*) AS n_rows,
                COUNT(DISTINCT parent_asin) AS n_products,
                COUNT(DISTINCT user_id) AS n_users,
                MIN(review_ts)::VARCHAR AS min_ts,
                MAX(review_ts)::VARCHAR AS max_ts,
                ROUND(AVG(target_negative) * 100, 2) AS neg_pct,
                ROUND(AVG(target_positive) * 100, 2) AS pos_pct,
                ROUND(AVG(CASE WHEN is_cold_start_product THEN 1.0 ELSE 0.0 END) * 100, 2) AS cold_start_pct,
                ROUND(AVG(CASE WHEN has_valid_price THEN 1.0 ELSE 0.0 END) * 100, 2) AS priced_pct
            FROM read_parquet('{base_sql}')
            GROUP BY split
            ORDER BY MIN(review_ts) ASC
            """
        ).fetchall()
    finally:
        con.close()

    splits_summary: dict[str, dict[str, Any]] = {}
    total_rows = 0
    for row in split_rows:
        split_name = row[0]
        n_rows = int(row[1])
        total_rows += n_rows
        splits_summary[split_name] = {
            "rows": n_rows,
            "unique_products": int(row[2]),
            "unique_users": int(row[3]),
            "min_ts": row[4],
            "max_ts": row[5],
            "negative_rate_pct": float(row[6]),
            "positive_rate_pct": float(row[7]),
            "cold_start_product_pct": float(row[8]),
            "priced_review_pct": float(row[9]),
        }

    overall_neg_pct = round(
        sum(s["rows"] * s["negative_rate_pct"] for s in splits_summary.values())
        / total_rows,
        2,
    )

    metrics = {
        "total_rows": total_rows,
        "warmup_rows": splits_summary["warmup"]["rows"],
        "train_rows": splits_summary["train"]["rows"],
        "val_rows": splits_summary["val"]["rows"],
        "test_rows": splits_summary["test"]["rows"],
        "negative_rate_pct": overall_neg_pct,
        "splits": splits_summary,
    }

    lineage_path = record_step_lineage(
        step_id="step0_4_temporal_split",
        step_name="Temporal Split & Target Materialization",
        inputs={
            "reviews_parquet": reviews_path.name,
            "meta_parquet": meta_path.name,
            "boundaries": {
                "warmup_end": warmup_end,
                "train_end": train_end,
                "val_end": val_end,
            },
        },
        outputs={
            "dataset_base_parquet": out_base_path.name,
        },
        metrics=metrics,
    )

    for s_name, s_data in splits_summary.items():
        print(
            f"[SPLIT: {s_name:<6}] rows={s_data['rows']:>9,} | "
            f"range={s_data['min_ts'][:10]}..{s_data['max_ts'][:10]} | "
            f"neg={s_data['negative_rate_pct']:>5.2f}% | "
            f"cold_start={s_data['cold_start_product_pct']:>5.2f}% | "
            f"priced={s_data['priced_review_pct']:>5.2f}%"
        )
    print(f"[OK] Base dataset written to {out_base_path}")
    print(f"[OK] Lineage & Mermaid diagram updated at {lineage_path.parent}")
    return metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create leakage-free temporal splits and target columns."
    )
    parser.add_argument(
        "--category",
        default=DEFAULT_CATEGORY,
        help=f"Category name (default: {DEFAULT_CATEGORY})",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    build_temporal_dataset(category=args.category)
    return 0


if __name__ == "__main__":
    sys.exit(main())