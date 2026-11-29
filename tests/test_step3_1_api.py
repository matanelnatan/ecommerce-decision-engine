"""Step 3.1 verification: Zero training-serving skew, FastAPI endpoints, QA capacity & simulation parity."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from src.phase3.api import create_app
from src.phase3.scoring_service import DecisionService

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DATA_DIR = PROJECT_ROOT / "data" / "processed"
CATEGORY = os.getenv("AMAZON_CATEGORY", "Appliances")


def test_zero_training_serving_skew() -> None:
    """Live DecisionService probabilities must match offline 2023 blind-test predictions."""
    svc = DecisionService(category=CATEGORY)
    feat = pd.read_parquet(PROCESSED_DATA_DIR / f"{CATEGORY}_features.parquet")
    test_f = feat[feat["split"] == "test"].reset_index(drop=True).iloc[:500]
    dec = pd.read_parquet(PROCESSED_DATA_DIR / f"{CATEGORY}_test_decisions.parquet").iloc[:500]

    live_probs = svc.predict_from_features(test_f)
    offline_probs = dec["pred_risk_prob"].to_numpy(dtype=np.float64)
    max_diff = float(np.max(np.abs(live_probs - offline_probs)))
    assert max_diff < 1e-5, f"Training-serving skew detected! max_abs_diff={max_diff}"


def test_fastapi_health_catalog_and_single_decision() -> None:
    app = create_app(category=CATEGORY)
    with TestClient(app) as client:
        r_health = client.get("/health")
        assert r_health.status_code == 200
        h = r_health.json()
        assert h["status"] == "ok"
        assert h["catalog_products"] > 1_000
        assert h["test_orders_loaded"] > 100_000

        r_samples = client.get("/v1/catalog/sample")
        assert r_samples.status_code == 200
        samples = r_samples.json()["samples"]
        assert len(samples) >= 3

        # 1. Warm-start catalog lookup
        asin = samples[0]["parent_asin"]
        r_warm = client.post("/v1/decide", json={"order": {"parent_asin": asin}})
        assert r_warm.status_code == 200
        d_warm = r_warm.json()
        assert d_warm["action"] in {"APPROVE", "MITIGATE", "BLOCK"}
        assert d_warm["product_context"]["lookup_status"] == "catalog_match"
        assert 0.0 <= d_warm["pred_risk_prob"] <= 1.0

        # 2. Cold-start unknown item with explicit price
        r_cold = client.post(
            "/v1/decide",
            json={"order": {"parent_asin": "B00UNKNOWN999", "price_usd": 350.0, "store": "Galanz"}},
        )
        assert r_cold.status_code == 200
        d_cold = r_cold.json()
        assert d_cold["product_context"]["lookup_status"] == "cold_start"
        assert d_cold["product_context"]["effective_price_usd"] == 350.0
        assert d_cold["qa_cost_usd"] == 9.5  # $2.50 + 2% * $350


def test_fastapi_batch_enforces_qa_capacity_and_simulation_parity() -> None:
    app = create_app(category=CATEGORY)
    with TestClient(app) as client:
        # 20 high-ticket moderate-risk orders with strict 10% QA cap -> max 2 MITIGATE
        orders = [
            {
                "price_usd": 300.0 + i * 25.0,
                "feature_overrides": {
                    "prior_product_reviews": 50.0,
                    "is_cold_start_product": 0.0,
                    "prod_prior_neg_rate": 0.28,
                    "prod_90d_neg_rate": 0.30,
                },
            }
            for i in range(20)
        ]
        r_batch = client.post(
            "/v1/decide/batch",
            json={"orders": orders, "policy": {"max_mitigate_rate": 0.10}},
        )
        assert r_batch.status_code == 200
        b = r_batch.json()
        assert b["summary"]["total_orders"] == 20
        assert b["summary"]["mitigate_count"] <= 2

        # Full 2023 blind backtest simulation via API
        r_sim = client.post("/v1/simulate", json={"policy": {}, "include_frontier": True})
        assert r_sim.status_code == 200
        sim = r_sim.json()
        assert sim["summary"]["orders_evaluated"] == 123_208
        assert sim["summary"]["ev3_lift_usd"] > 600_000
        assert len(sim["qa_capacity_frontier"]) >= 5

        # Brand governance endpoint
        r_gov = client.get("/v1/governance/brands")
        assert r_gov.status_code == 200
        gov = r_gov.json()
        assert len(gov["brand_governance"]["high_defect_rate_brands"]) >= 3