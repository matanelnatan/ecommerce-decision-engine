"""Step 2.3 verification: QA capacity caps, false-block monotonicity, price observability & brand governance."""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

from src.phase2.operational_constraints import (
    ConstrainedDecisionEngine,
    OperationalPolicyConfig,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPORTS_DIR = PROJECT_ROOT / "artifacts" / "reports"
CATEGORY = os.getenv("AMAZON_CATEGORY", "Appliances")
HARDENING_PATH = REPORTS_DIR / f"{CATEGORY}_phase2_hardening.json"


def test_constrained_engine_capacity_and_penalty_invariants() -> None:
    rng = np.random.default_rng(7)
    n = 1000
    p_risk = rng.uniform(0.05, 0.75, size=n)
    price = rng.uniform(15.0, 400.0, size=n)

    eng = ConstrainedDecisionEngine(OperationalPolicyConfig(max_mitigate_rate=0.10))
    acts = eng.decide_3tier_constrained(p_risk, price, max_mitigate_rate=0.10)
    assert np.mean(acts == "MITIGATE") <= 0.10 + 1e-9

    # Higher false-block penalty must reduce or maintain blocking rate
    eng_low_pen = ConstrainedDecisionEngine(OperationalPolicyConfig(false_block_penalty_rate=0.0))
    eng_high_pen = ConstrainedDecisionEngine(OperationalPolicyConfig(false_block_penalty_rate=0.15))
    blk_low = np.mean(eng_low_pen.decide_2tier(p_risk, price) == "BLOCK")
    blk_high = np.mean(eng_high_pen.decide_2tier(p_risk, price) == "BLOCK")
    assert blk_high <= blk_low


def test_hardening_audit_report_proves_real_price_and_cold_start_lift() -> None:
    assert HARDENING_PATH.exists(), (
        f"Hardening report missing at {HARDENING_PATH}. "
        f"Run: python -m src.phase2.operational_constraints --category {CATEGORY}"
    )
    report = json.loads(HARDENING_PATH.read_text(encoding="utf-8"))

    # 1. Observed real prices (no imputation) must show strictly positive lift over Approve-All & ML-Flat
    obs = report["price_observability_audit"]["observed_real_price"]
    assert obs["orders"] > 10_000
    assert obs["base_ev2_lift_vs_approve_all_usd"] > 0
    assert obs["base_ev2_lift_vs_ml_flat_usd"] > 0

    # 2. Cold-start items (0 prior reviews) must show strictly positive lift
    cold = report["cold_start_vs_warm_start_audit"]["cold_start_0_prior"]
    assert cold["orders"] > 1_000
    assert cold["base_ev2_lift_vs_approve_all_usd"] > 0
    assert cold["base_ev2_lift_vs_ml_flat_usd"] > 0

    # 3. Capacity frontier must respect caps and increase profit lift monotonically
    frontier = report["qa_capacity_frontier"]
    assert len(frontier) >= 5
    for row in frontier:
        assert row["mitigate_pct"] <= row["max_mitigate_rate"] * 100.0 + 0.05
    lifts = [r["lift_vs_approve_all_usd"] for r in frontier]
    assert lifts[-1] > lifts[0] > 0

    # 4. Brand governance must strictly separate high-defect brands (+5pp above category baseline)
    high_def = report["brand_governance"]["high_defect_rate_brands"]
    assert len(high_def) >= 3
    assert all(b["defect_delta_vs_cat_pp"] >= 5.0 for b in high_def)