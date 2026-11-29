"""Step 3.3: Contract, validation, fail-fast, and API edge-case tests."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from src.phase2.operational_constraints import OperationalPolicyConfig
from src.phase3.api import BatchDecisionRequest, OrderInput, PolicyParams, create_app
from src.phase3.scoring_service import DecisionService


# --- Portable Unit Tests (no data or network required) ---

def test_policy_defaults_single_source_of_truth():
    assert asdict(PolicyParams().to_config()) == asdict(OperationalPolicyConfig())
    dash_src = Path("src/phase3/dashboard.py").read_text(encoding="utf-8")
    assert "defaults = OperationalPolicyConfig()" in dash_src


def test_pydantic_input_validation_guards():
    with pytest.raises(ValidationError):
        PolicyParams(margin_rate=0.01)
    with pytest.raises(ValidationError):
        PolicyParams(max_mitigate_rate=1.5)
    with pytest.raises(ValidationError):
        OrderInput(price_usd=-10.0)
    with pytest.raises(ValidationError):
        OrderInput(order_month=13)
    with pytest.raises(ValidationError):
        BatchDecisionRequest(orders=[])


def test_predict_from_features_fails_fast_on_invalid_objects():
    X = pd.DataFrame({"f1": [1.0, 2.0], "f2": [0.5, 0.2]})

    bad_model = object.__new__(DecisionService)
    bad_model.feature_columns = ["f1", "f2"]
    bad_model.gbm_model = object()
    bad_model.best_iteration = None
    bad_model.calibrator = None
    with pytest.raises(TypeError, match="Unsupported gbm_model"):
        bad_model.predict_from_features(X)

    class _DummyModel:
        def predict(self, arr, **kwargs):
            return np.full(len(arr), 0.25)

    bad_cal = object.__new__(DecisionService)
    bad_cal.feature_columns = ["f1", "f2"]
    bad_cal.gbm_model = _DummyModel()
    bad_cal.best_iteration = None
    bad_cal.calibrator = object()
    with pytest.raises(TypeError, match="Unsupported calibrator"):
        bad_cal.predict_from_features(X)


# --- End-to-End API Edge-Case Tests (require trained model & artifacts) ---

@pytest.mark.data
def test_api_cold_start_and_mitigation_toggle():
    with TestClient(create_app()) as client:
        r = client.post(
            "/v1/decide",
            json={
                "order": {"price_usd": 49.99, "store": "NonExistentBrandXYZ", "verified_purchase": True},
                "allow_mitigate": False,
            },
        )
        assert r.status_code == 200, r.text
        body = r.json()
        assert 0.0 <= body["pred_risk_prob"] <= 1.0
        assert body["action"] in {"APPROVE", "BLOCK"}
        assert set(body["expected_values_usd"].keys()) == {"approve", "mitigate", "block"}
        assert body["product_context"]["effective_price_usd"] == pytest.approx(49.99)
        assert body["policy_used"] == asdict(OperationalPolicyConfig())


@pytest.mark.data
def test_api_validation_errors_and_governance_endpoint():
    with TestClient(create_app()) as client:
        assert client.post("/v1/decide", json={"order": {"price_usd": -5.0}}).status_code == 422
        assert client.get("/v1/catalog/sample?limit=0").status_code == 422
        assert client.get("/v1/catalog/sample?limit=500").status_code == 422

        sim = client.post("/v1/simulate", json={"include_frontier": False})
        assert sim.status_code == 200, sim.text
        assert "summary" in sim.json()

        gov = client.get("/v1/governance/brands")
        assert gov.status_code == 200, gov.text
        gov_body = gov.json()
        assert "brand_governance" in gov_body
        assert "cold_start_vs_warm_start_audit" in gov_body
