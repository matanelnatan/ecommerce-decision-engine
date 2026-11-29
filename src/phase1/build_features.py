"""Step 1.1: Leakage-free Point-in-Time feature engineering via DuckDB."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import duckdb

from src.common.lineage import record_step_lineage

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DATA_DIR = PROJECT_ROOT / "data" / "processed"
DEFAULT_CATEGORY = "Appliances"

# Bayesian smoothing priors derived from historical baseline
PRIOR_NEG_RATE = 0.15
PRIOR_POS_RATE = 0.80
PRIOR_AVG_RATING = 4.20
PRIOR_DEFECT_KW_RATE = 0.12

PROD_ALLTIME_WEIGHT = 5.0
PROD_WINDOW_WEIGHT = 3.0
STORE_WEIGHT = 10.0
CAT_WEIGHT = 20.0

FEATURE_COLUMNS: list[str] = [
    # Product lifetime & activity
    "prior_product_reviews",
    "is_cold_start_product",
    "days_since_first_review",
    "days_since_prev_review",
    # Product all-time smoothed quality signals (strictly t_prev < t)
    "prod_prior_neg_rate",
    "prod_prior_pos_rate",
    "prod_prior_avg_rating",
    "prod_prior_verified_rate",
    "prod_prior_helpful_mean",
    "prod_prior_text_len_mean",
    "prod_prior_defect_kw_rate",
    # Product rolling 90d & 365d signals
    "prod_90d_reviews",
    "prod_90d_neg_rate",
    "prod_90d_avg_rating",
    "prod_90d_defect_kw_rate",
    "prod_365d_reviews",
    "prod_365d_neg_rate",
    # Product trend & velocity drift
    "prod_neg_rate_drift_90d",
    "prod_velocity_ratio_90d",
    # Store / Brand reputation (strictly t_prev < t)
    "store_prior_reviews",
    "store_prior_neg_rate",
    "store_90d_neg_rate",
    # Category macro drift & relative standing (strictly t_prev < t)
    "cat_90d_reviews",
    "cat_90d_neg_rate",
    "prod_vs_cat_neg_diff",
    # Catalog & price-relative signals
    "price_usd",
    "price_usd_filled",
    "log_price_usd",
    "has_valid_price",
    "price_ratio_to_cat_median",
    "category_depth",
    "meta_title_len",
    "meta_features_len",
    "meta_desc_len",
    # Interaction / context at decision time
    "verified_purchase",
    "review_month",
    "review_dayofweek",
]

POST_PURCHASE_EXCLUDED_COLUMNS: list[str] = [
    "rating",
    "target_negative",
    "target_positive",
    "title",
    "text",
    "title_char_len",
    "text_char_len",
    "helpful_vote",
    "meta_average_rating",
    "meta_rating_number",
]


def _sql_path(path: Path) -> str:
    return path.as_posix().replace("'", "''")


def build_point_in_time_features(
    category: str = DEFAULT_CATEGORY,
    processed_dir: Path = PROCESSED_DATA_DIR,
) -> dict[str, Any]:
    """Compute strictly causal point-in-time features and write Parquet + feature schema."""
    base_path = processed_dir / f"{category}_dataset_base.parquet"
    meta_path = processed_dir / f"meta_{category}.parquet"
    out_features_path = processed_dir / f"{category}_features.parquet"
    out_schema_path = processed_dir / f"{category}_feature_schema.json"

    if not base_path.exists() or not meta_path.exists():
        raise FileNotFoundError(
            f"Missing base or meta Parquet in {processed_dir}. Run Step 0.4 first."
        )

    base_sql = _sql_path(base_path)
    meta_sql = _sql_path(meta_path)
    tmp_path = out_features_path.with_name(out_features_path.name + ".tmp")
    tmp_sql = _sql_path(tmp_path)

    if tmp_path.exists():
        tmp_path.unlink()

    con = duckdb.connect(":memory:")
    try:
        # 1. Enrich base rows with lightweight prior-review defect keyword flag
        con.execute(
            f"""
            CREATE OR REPLACE TEMP VIEW base_enriched AS
            SELECT
                b.*,
                CASE
                    WHEN regexp_matches(
                        LOWER(COALESCE(b.title, '') || ' ' || COALESCE(b.text, '')),
                        '\\b(broke|broken|defect|defective|leak|leaking|leaked|refund|return|returned|stopped working|dead|burn|burning|loud|noisy|waste of money|useless|garbage|junk)\\b'
                    ) THEN 1 ELSE 0
                END AS has_defect_kw
            FROM read_parquet('{base_sql}') b
            """
        )

        # 2. Product-level strictly past aggregations grouped by (parent_asin, review_ts)
        con.execute(
            f"""
            CREATE OR REPLACE TEMP VIEW prod_ts_features AS
            WITH prod_ts AS (
                SELECT
                    parent_asin,
                    review_ts,
                    COUNT(*)::DOUBLE AS n_ts,
                    SUM(rating)::DOUBLE AS sum_rating_ts,
                    SUM(target_negative)::DOUBLE AS sum_neg_ts,
                    SUM(target_positive)::DOUBLE AS sum_pos_ts,
                    SUM(CASE WHEN verified_purchase THEN 1.0 ELSE 0.0 END) AS sum_ver_ts,
                    SUM(helpful_vote)::DOUBLE AS sum_help_ts,
                    SUM(text_char_len)::DOUBLE AS sum_tlen_ts,
                    SUM(has_defect_kw)::DOUBLE AS sum_kw_ts
                FROM base_enriched
                GROUP BY parent_asin, review_ts
            ),
            win AS (
                SELECT
                    parent_asin,
                    review_ts,
                    COALESCE(SUM(n_ts) OVER w_all, 0.0) AS prior_n,
                    COALESCE(SUM(sum_rating_ts) OVER w_all, 0.0) AS prior_sum_rating,
                    COALESCE(SUM(sum_neg_ts) OVER w_all, 0.0) AS prior_sum_neg,
                    COALESCE(SUM(sum_pos_ts) OVER w_all, 0.0) AS prior_sum_pos,
                    COALESCE(SUM(sum_ver_ts) OVER w_all, 0.0) AS prior_sum_ver,
                    COALESCE(SUM(sum_help_ts) OVER w_all, 0.0) AS prior_sum_help,
                    COALESCE(SUM(sum_tlen_ts) OVER w_all, 0.0) AS prior_sum_tlen,
                    COALESCE(SUM(sum_kw_ts) OVER w_all, 0.0) AS prior_sum_kw,
                    FIRST_VALUE(review_ts) OVER w_all AS first_prev_ts,
                    LAG(review_ts) OVER (PARTITION BY parent_asin ORDER BY review_ts ASC) AS prev_ts,
                    COALESCE(SUM(n_ts) OVER w_90d, 0.0) AS n_90d,
                    COALESCE(SUM(sum_neg_ts) OVER w_90d, 0.0) AS neg_90d,
                    COALESCE(SUM(sum_rating_ts) OVER w_90d, 0.0) AS rating_90d,
                    COALESCE(SUM(sum_kw_ts) OVER w_90d, 0.0) AS kw_90d,
                    COALESCE(SUM(n_ts) OVER w_365d, 0.0) AS n_365d,
                    COALESCE(SUM(sum_neg_ts) OVER w_365d, 0.0) AS neg_365d
                FROM prod_ts
                WINDOW
                    w_all AS (
                        PARTITION BY parent_asin
                        ORDER BY review_ts ASC
                        ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING
                    ),
                    w_90d AS (
                        PARTITION BY parent_asin
                        ORDER BY review_ts ASC
                        RANGE BETWEEN INTERVAL '90 days' PRECEDING AND CURRENT ROW EXCLUDE CURRENT ROW
                    ),
                    w_365d AS (
                        PARTITION BY parent_asin
                        ORDER BY review_ts ASC
                        RANGE BETWEEN INTERVAL '365 days' PRECEDING AND CURRENT ROW EXCLUDE CURRENT ROW
                    )
            )
            SELECT
                parent_asin,
                review_ts,
                prior_n::INTEGER AS prior_product_reviews,
                COALESCE(EXTRACT(EPOCH FROM (review_ts - first_prev_ts)) / 86400.0, 0.0)::DOUBLE AS days_since_first_review,
                COALESCE(EXTRACT(EPOCH FROM (review_ts - prev_ts)) / 86400.0, -1.0)::DOUBLE AS days_since_prev_review,
                ((prior_sum_neg + {PROD_ALLTIME_WEIGHT} * {PRIOR_NEG_RATE}) / (prior_n + {PROD_ALLTIME_WEIGHT}))::DOUBLE AS prod_prior_neg_rate,
                ((prior_sum_pos + {PROD_ALLTIME_WEIGHT} * {PRIOR_POS_RATE}) / (prior_n + {PROD_ALLTIME_WEIGHT}))::DOUBLE AS prod_prior_pos_rate,
                ((prior_sum_rating + {PROD_ALLTIME_WEIGHT} * {PRIOR_AVG_RATING}) / (prior_n + {PROD_ALLTIME_WEIGHT}))::DOUBLE AS prod_prior_avg_rating,
                ((prior_sum_ver + {PROD_ALLTIME_WEIGHT} * 0.95) / (prior_n + {PROD_ALLTIME_WEIGHT}))::DOUBLE AS prod_prior_verified_rate,
                ((prior_sum_help + {PROD_ALLTIME_WEIGHT} * 0.5) / (prior_n + {PROD_ALLTIME_WEIGHT}))::DOUBLE AS prod_prior_helpful_mean,
                ((prior_sum_tlen + {PROD_ALLTIME_WEIGHT} * 180.0) / (prior_n + {PROD_ALLTIME_WEIGHT}))::DOUBLE AS prod_prior_text_len_mean,
                ((prior_sum_kw + {PROD_ALLTIME_WEIGHT} * {PRIOR_DEFECT_KW_RATE}) / (prior_n + {PROD_ALLTIME_WEIGHT}))::DOUBLE AS prod_prior_defect_kw_rate,
                n_90d::INTEGER AS prod_90d_reviews,
                ((neg_90d + {PROD_WINDOW_WEIGHT} * {PRIOR_NEG_RATE}) / (n_90d + {PROD_WINDOW_WEIGHT}))::DOUBLE AS prod_90d_neg_rate,
                ((rating_90d + {PROD_WINDOW_WEIGHT} * {PRIOR_AVG_RATING}) / (n_90d + {PROD_WINDOW_WEIGHT}))::DOUBLE AS prod_90d_avg_rating,
                ((kw_90d + {PROD_WINDOW_WEIGHT} * {PRIOR_DEFECT_KW_RATE}) / (n_90d + {PROD_WINDOW_WEIGHT}))::DOUBLE AS prod_90d_defect_kw_rate,
                n_365d::INTEGER AS prod_365d_reviews,
                ((neg_365d + {PROD_WINDOW_WEIGHT} * {PRIOR_NEG_RATE}) / (n_365d + {PROD_WINDOW_WEIGHT}))::DOUBLE AS prod_365d_neg_rate,
                (
                    ((neg_90d + {PROD_WINDOW_WEIGHT} * {PRIOR_NEG_RATE}) / (n_90d + {PROD_WINDOW_WEIGHT}))
                    - ((prior_sum_neg + {PROD_ALLTIME_WEIGHT} * {PRIOR_NEG_RATE}) / (prior_n + {PROD_ALLTIME_WEIGHT}))
                )::DOUBLE AS prod_neg_rate_drift_90d,
                (n_90d / GREATEST(prior_n, 1.0))::DOUBLE AS prod_velocity_ratio_90d
            FROM win
            """
        )

        # 3. Store / Brand strictly past aggregations grouped by (store, review_ts)
        con.execute(
            f"""
            CREATE OR REPLACE TEMP VIEW store_ts_features AS
            WITH store_ts AS (
                SELECT
                    COALESCE(store, '') AS store_key,
                    review_ts,
                    COUNT(*)::DOUBLE AS n_ts,
                    SUM(target_negative)::DOUBLE AS neg_ts
                FROM base_enriched
                GROUP BY COALESCE(store, ''), review_ts
            ),
            win AS (
                SELECT
                    store_key,
                    review_ts,
                    COALESCE(SUM(n_ts) OVER w_all, 0.0) AS prior_n,
                    COALESCE(SUM(neg_ts) OVER w_all, 0.0) AS prior_neg,
                    COALESCE(SUM(n_ts) OVER w_90d, 0.0) AS n_90d,
                    COALESCE(SUM(neg_ts) OVER w_90d, 0.0) AS neg_90d
                FROM store_ts
                WINDOW
                    w_all AS (
                        PARTITION BY store_key
                        ORDER BY review_ts ASC
                        ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING
                    ),
                    w_90d AS (
                        PARTITION BY store_key
                        ORDER BY review_ts ASC
                        RANGE BETWEEN INTERVAL '90 days' PRECEDING AND CURRENT ROW EXCLUDE CURRENT ROW
                    )
            )
            SELECT
                store_key,
                review_ts,
                CASE WHEN store_key = '' THEN 0 ELSE prior_n::INTEGER END AS store_prior_reviews,
                CASE
                    WHEN store_key = '' THEN {PRIOR_NEG_RATE}::DOUBLE
                    ELSE ((prior_neg + {STORE_WEIGHT} * {PRIOR_NEG_RATE}) / (prior_n + {STORE_WEIGHT}))::DOUBLE
                END AS store_prior_neg_rate,
                CASE
                    WHEN store_key = '' THEN {PRIOR_NEG_RATE}::DOUBLE
                    ELSE ((neg_90d + {STORE_WEIGHT} * {PRIOR_NEG_RATE}) / (n_90d + {STORE_WEIGHT}))::DOUBLE
                END AS store_90d_neg_rate
            FROM win
            """
        )

        # 4. Category macro 90d rolling trend grouped by (category_leaf, review_ts)
        con.execute(
            f"""
            CREATE OR REPLACE TEMP VIEW cat_ts_features AS
            WITH cat_ts AS (
                SELECT
                    COALESCE(category_leaf, '') AS cat_key,
                    review_ts,
                    COUNT(*)::DOUBLE AS n_ts,
                    SUM(target_negative)::DOUBLE AS neg_ts
                FROM base_enriched
                GROUP BY COALESCE(category_leaf, ''), review_ts
            ),
            win AS (
                SELECT
                    cat_key,
                    review_ts,
                    COALESCE(SUM(n_ts) OVER w_90d, 0.0) AS n_90d,
                    COALESCE(SUM(neg_ts) OVER w_90d, 0.0) AS neg_90d
                FROM cat_ts
                WINDOW
                    w_90d AS (
                        PARTITION BY cat_key
                        ORDER BY review_ts ASC
                        RANGE BETWEEN INTERVAL '90 days' PRECEDING AND CURRENT ROW EXCLUDE CURRENT ROW
                    )
            )
            SELECT
                cat_key,
                review_ts,
                n_90d::INTEGER AS cat_90d_reviews,
                ((neg_90d + {CAT_WEIGHT} * {PRIOR_NEG_RATE}) / (n_90d + {CAT_WEIGHT}))::DOUBLE AS cat_90d_neg_rate
            FROM win
            """
        )

        # 5. Catalog metadata & category median prices
        con.execute(
            f"""
            CREATE OR REPLACE TEMP VIEW meta_enriched AS
            WITH cat_prices AS (
                SELECT
                    COALESCE(category_leaf, '') AS cat_key,
                    QUANTILE_CONT(price_usd, 0.50) AS cat_median_price
                FROM read_parquet('{meta_sql}')
                WHERE has_valid_price
                GROUP BY COALESCE(category_leaf, '')
            ),
            global_price AS (
                SELECT QUANTILE_CONT(price_usd, 0.50) AS global_median_price
                FROM read_parquet('{meta_sql}')
                WHERE has_valid_price
            )
            SELECT
                m.parent_asin,
                m.category_depth,
                LENGTH(COALESCE(m.title, ''))::INTEGER AS meta_title_len,
                LENGTH(COALESCE(m.features_text, ''))::INTEGER AS meta_features_len,
                LENGTH(COALESCE(m.description_text, ''))::INTEGER AS meta_desc_len,
                COALESCE(cp.cat_median_price, gp.global_median_price, 26.99)::DOUBLE AS cat_median_price
            FROM read_parquet('{meta_sql}') m
            CROSS JOIN global_price gp
            LEFT JOIN cat_prices cp
                ON COALESCE(m.category_leaf, '') = cp.cat_key
            """
        )

        # 6. Join all point-in-time features cleanly and write Parquet
        con.execute(
            f"""
            CREATE OR REPLACE TEMP VIEW final_features_view AS
            SELECT
                -- Identifiers & Split
                b.asin,
                b.parent_asin,
                b.user_id,
                b.review_ts,
                b.review_date,
                b.split,
                b.category_leaf,
                b.store,
                -- Ground-truth Targets (strictly separated from X)
                b.rating,
                b.target_negative,
                b.target_positive,
                -- Point-in-Time Features (X)
                p.prior_product_reviews,
                b.is_cold_start_product::INTEGER AS is_cold_start_product,
                p.days_since_first_review,
                p.days_since_prev_review,
                p.prod_prior_neg_rate,
                p.prod_prior_pos_rate,
                p.prod_prior_avg_rating,
                p.prod_prior_verified_rate,
                p.prod_prior_helpful_mean,
                p.prod_prior_text_len_mean,
                p.prod_prior_defect_kw_rate,
                p.prod_90d_reviews,
                p.prod_90d_neg_rate,
                p.prod_90d_avg_rating,
                p.prod_90d_defect_kw_rate,
                p.prod_365d_reviews,
                p.prod_365d_neg_rate,
                p.prod_neg_rate_drift_90d,
                p.prod_velocity_ratio_90d,
                s.store_prior_reviews,
                s.store_prior_neg_rate,
                s.store_90d_neg_rate,
                c.cat_90d_reviews,
                c.cat_90d_neg_rate,
                (p.prod_prior_neg_rate - c.cat_90d_neg_rate)::DOUBLE AS prod_vs_cat_neg_diff,
                b.price_usd,
                COALESCE(b.price_usd, me.cat_median_price)::DOUBLE AS price_usd_filled,
                LN(COALESCE(b.price_usd, me.cat_median_price))::DOUBLE AS log_price_usd,
                b.has_valid_price::INTEGER AS has_valid_price,
                (COALESCE(b.price_usd, me.cat_median_price) / me.cat_median_price)::DOUBLE AS price_ratio_to_cat_median,
                me.category_depth,
                me.meta_title_len,
                me.meta_features_len,
                me.meta_desc_len,
                b.verified_purchase::INTEGER AS verified_purchase,
                EXTRACT(MONTH FROM b.review_ts)::INTEGER AS review_month,
                EXTRACT(DOW FROM b.review_ts)::INTEGER AS review_dayofweek
            FROM base_enriched b
            INNER JOIN prod_ts_features p
                ON b.parent_asin = p.parent_asin
               AND b.review_ts = p.review_ts
            INNER JOIN store_ts_features s
                ON COALESCE(b.store, '') = s.store_key
               AND b.review_ts = s.review_ts
            INNER JOIN cat_ts_features c
                ON COALESCE(b.category_leaf, '') = c.cat_key
               AND b.review_ts = c.review_ts
            INNER JOIN meta_enriched me
                ON b.parent_asin = me.parent_asin
            ORDER BY b.review_ts ASC, b.parent_asin ASC, b.user_id ASC
            """
        )

        con.execute(
            f"""
            COPY (SELECT * FROM final_features_view)
            TO '{tmp_sql}'
            (FORMAT PARQUET, COMPRESSION ZSTD, ROW_GROUP_SIZE 100000)
            """
        )
        tmp_path.replace(out_features_path)

        feat_sql = _sql_path(out_features_path)
        summary = con.execute(
            f"""
            SELECT
                COUNT(*) AS total_rows,
                ROUND(AVG(prod_90d_reviews), 2) AS avg_90d_reviews,
                ROUND(AVG(prod_prior_neg_rate) * 100, 2) AS avg_prior_neg_pct,
                ROUND(AVG(cat_90d_neg_rate) * 100, 2) AS avg_cat_90d_neg_pct
            FROM read_parquet('{feat_sql}')
            WHERE split IN ('train', 'val', 'test')
            """
        ).fetchone()
    finally:
        con.close()

    schema_contract = {
        "category": category,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "feature_count": len(FEATURE_COLUMNS),
        "feature_columns": FEATURE_COLUMNS,
        "target_columns": ["target_negative", "target_positive", "rating"],
        "excluded_post_purchase_columns": POST_PURCHASE_EXCLUDED_COLUMNS,
    }
    out_schema_path.write_text(
        json.dumps(schema_contract, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    metrics = {
        "total_rows": int(summary[0]),
        "feature_count": len(FEATURE_COLUMNS),
        "avg_prod_90d_reviews": float(summary[1]),
        "avg_prod_prior_neg_pct": float(summary[2]),
        "avg_cat_90d_neg_pct": float(summary[3]),
        "parquet_size_mb": round(out_features_path.stat().st_size / (1024 * 1024), 2),
    }

    record_step_lineage(
        step_id="step1_1_features",
        step_name="Point-in-Time Causal Feature Engineering",
        inputs={
            "dataset_base_parquet": base_path.name,
            "meta_parquet": meta_path.name,
        },
        outputs={
            "features_parquet": out_features_path.name,
            "feature_schema_json": out_schema_path.name,
        },
        metrics=metrics,
    )

    print(
        f"[OK] Features Parquet: {out_features_path.name} ({metrics['parquet_size_mb']} MB) | "
        f"{metrics['feature_count']} causal features | "
        f"avg_90d_prod_reviews={metrics['avg_prod_90d_reviews']}"
    )
    print(f"[OK] Feature schema contract saved to {out_schema_path}")
    return metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build leakage-free point-in-time features."
    )
    parser.add_argument(
        "--category",
        default=DEFAULT_CATEGORY,
        help=f"Category name (default: {DEFAULT_CATEGORY})",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    build_point_in_time_features(category=args.category)
    return 0


if __name__ == "__main__":
    sys.exit(main())