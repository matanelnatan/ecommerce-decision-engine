"""Step 2.1 verification: EV math invariants, price-sensitivity, and 2023 backtest lift."""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pytest

from src.phase2.decision_engine import RiskDecisionEngine, UnitEconomics

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
REPORTS_DIR = PROJECT_ROOT / "artifacts" / "reports"
CATEGORY = os.getenv("AMAZON_CATEGORY", "Appliances")

DECISIONS_PATH = PROCESSED_DIR / f"{CATEGORY}_test_decisions.parquet"
REPORT_PATH = REPORTS_DIR / f"{CATEGORY}_phase2_backtest.json"


def test_ev_engine_price_aware_invariants() -> None:
    engine = RiskDecisionEngine(UnitEconomics())

    # Low-ticket item ($15) breaks even at lower risk than high-ticket item ($200) due to $8 fixed return cost
    be_low = float(engine.econ.break_even_risk(15.0))
    be_high = float(engine.econ.break_even_risk(200.0))
    assert be_low < be_high

    # At risk=0.25, $15 item should be BLOCKED while $200 item should be APPROVED/MITIGATED
    res_low = engine.score_single_order(risk_prob=0.25, price=15.0)
    res_high = engine.score_single_order(risk_prob=0.25, price=200.0)
    assert res_low["recommended_action_2tier"] == "BLOCK"
    assert res_high["recommended_action_2tier"] == "APPROVE"
    assert res_high["recommended_action_3tier"] == "MITIGATE"

    # Zero-risk order is always APPROVED; 100%-risk order is always BLOCKED
    assert engine.score_single_order(0.0, 50.0)["recommended_action_3tier"] == "APPROVE"
    assert engine.score_single_order(1.0, 50.0)["recommended_action_3tier"] == "BLOCK"


def test_backtest_report_shows_clear_economic_lift() -> None:
    assert DECISIONS_PATH.exists() and DECISIONS_PATH.stat().st_size > 0
    assert REPORT_PATH.exists(), (
        f"Backtest report missing at {REPORT_PATH}. "
        f"Run: python -m src.phase2.decision_engine --category {CATEGORY}"
    )

    report = json.loads(REPORT_PATH.read_text(encoding="utf-8"))
    by_name = {p["policy"]: p for p in report["policy_comparison_2023"]}

    p_all = by_name["approve_all"]["total_net_profit_usd"]
    p_heur = by_name["heuristic_block"]["total_net_profit_usd"]
    p_flat = by_name["ml_flat_threshold"]["total_net_profit_usd"]
    p_ev2 = by_name["ev_optimal_2tier"]["total_net_profit_usd"]
    p_ev3 = by_name["ev_optimal_3tier"]["total_net_profit_usd"]

    # EV-optimal policies must beat Approve-All, Heuristic, and flat ML threshold
    assert p_ev2 > p_all
    assert p_ev2 > p_heur
    assert p_ev2 > p_flat
    assert p_ev3 > p_ev2

    # Defect rate on fulfilled orders must drop meaningfully compared to Approve-All
    assert (
        by_name["ev_optimal_2tier"]["fulfilled_defect_rate_pct"]
        < by_name["approve_all"]["fulfilled_defect_rate_pct"] - 2.0
    )