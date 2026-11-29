"""Step 2.2 verification: stress-test robustness, statistically significant CI, and slice coverage."""

from __future__ import annotations

import json
import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPORTS_DIR = PROJECT_ROOT / "artifacts" / "reports"
CATEGORY = os.getenv("AMAZON_CATEGORY", "Appliances")
DIAG_PATH = REPORTS_DIR / f"{CATEGORY}_phase2_diagnostics.json"


def test_diagnostics_report_robustness_and_significance() -> None:
    assert DIAG_PATH.exists(), (
        f"Diagnostics report missing at {DIAG_PATH}. "
        f"Run: python -m src.phase2.sensitivity_and_slices --category {CATEGORY}"
    )

    report = json.loads(DIAG_PATH.read_text(encoding="utf-8"))

    # 1. Bootstrap 95% CIs must be strictly positive (statistically significant lift)
    ci_ev2 = report["bootstrap_95_ci"]["ev2_lift_vs_approve_all"]
    ci_ev3 = report["bootstrap_95_ci"]["ev3_lift_vs_approve_all"]
    ci_vs_flat = report["bootstrap_95_ci"]["ev2_lift_vs_ml_flat"]
    assert ci_ev2["ci_95_low_usd"] > 0
    assert ci_ev3["ci_95_low_usd"] > ci_ev2["ci_95_low_usd"]
    assert ci_vs_flat["ci_95_low_usd"] > 0

    # 2. EV policies must beat Approve-All across 100% of tested economic stress scenarios
    summary = report["sensitivity_summary"]
    assert summary["scenarios_tested"] >= 10
    assert summary["ev2_positive_lift_rate"] == 1.0
    assert summary["ev3_positive_lift_rate"] == 1.0

    # 3. All 4 price tiers and multiple months of 2023 must be populated
    tiers = report["price_tier_breakdown"]
    assert len(tiers) == 4
    assert sum(t["orders"] for t in tiers) > 100_000

    months = report["monthly_drift_2023"]
    assert len(months) >= 6
    # Calibration stays well-aligned across months (mean absolute gap < 2.5 percentage points)
    mean_abs_gap = sum(abs(m["calibration_gap_pp"]) for m in months) / len(months)
    assert mean_abs_gap < 2.5