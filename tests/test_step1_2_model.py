"""Step 1.2 verification: model artifact integrity, calibration quality, and baseline lift."""

from __future__ import annotations

import json
import os
from pathlib import Path

import joblib
import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = PROJECT_ROOT / "artifacts" / "models"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
CATEGORY = os.getenv("AMAZON_CATEGORY", "Appliances")

BUNDLE_PATH = MODELS_DIR / f"{CATEGORY}_risk_model_bundle.joblib"
METRICS_PATH = MODELS_DIR / f"{CATEGORY}_risk_metrics.json"
SCHEMA_PATH = PROCESSED_DIR / f"{CATEGORY}_feature_schema.json"


@pytest.fixture(scope="module")
def metrics_report() -> dict:
    assert METRICS_PATH.exists(), (
        f"Metrics report not found at {METRICS_PATH}. "
        f"Run: python -m src.phase1.train_risk_model --category {CATEGORY}"
    )
    return json.loads(METRICS_PATH.read_text(encoding="utf-8"))


def test_model_bundle_and_feature_contract() -> None:
    assert BUNDLE_PATH.exists() and BUNDLE_PATH.stat().st_size > 0
    bundle = joblib.load(BUNDLE_PATH)
    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))

    assert bundle["feature_columns"] == schema["feature_columns"]
    assert bundle["best_iteration"] >= 100

    # Smoke test inference on synthetic row
    sample = np.zeros((2, len(bundle["feature_columns"])), dtype=np.float32)
    raw_p = bundle["gbm_model"].predict_proba(sample)[:, 1]
    cal_p = bundle["calibrator"].predict_proba(raw_p)
    assert cal_p.shape == (2,)
    assert np.all((cal_p > 0.0) & (cal_p < 1.0))


def test_calibrated_lgbm_beats_baselines_on_blind_test(metrics_report: dict) -> None:
    test_bench = metrics_report["benchmark"]["test_2023_blind"]
    heur = test_bench["heuristic_prior"]
    lr = test_bench["logistic_regression"]
    raw_gbm = test_bench["lightgbm_raw"]
    cal_gbm = test_bench["lightgbm_calibrated"]

    # Ranking lift over both baselines
    assert cal_gbm["roc_auc"] > heur["roc_auc"] + 0.02
    assert cal_gbm["roc_auc"] > lr["roc_auc"] + 0.005
    assert cal_gbm["pr_auc"] > heur["pr_auc"] + 0.02

    # Calibration improves probability accuracy (Brier / LogLoss / ECE) vs uncalibrated LightGBM
    assert cal_gbm["log_loss"] < raw_gbm["log_loss"]
    assert cal_gbm["brier_score"] < raw_gbm["brier_score"]
    assert cal_gbm["ece"] < 0.03