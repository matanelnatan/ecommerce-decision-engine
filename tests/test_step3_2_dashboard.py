"""Step 3.2 verification: Executive Dashboard chart builders and data loaders."""

from __future__ import annotations

import os

from src.phase2.operational_constraints import OperationalPolicyConfig
from src.phase3.dashboard import (
    build_frontier_figure,
    build_price_tier_action_figure,
    build_single_order_ev_figure,
    load_static_reports,
)
from src.phase3.scoring_service import DecisionService

CATEGORY = os.getenv("AMAZON_CATEGORY", "Appliances")


def test_dashboard_figures_and_reports_build_cleanly() -> None:
    svc = DecisionService(category=CATEGORY)
    cfg = OperationalPolicyConfig()
    sim = svc.simulate_policy(policy_cfg=cfg, include_frontier=True)

    fig_frontier = build_frontier_figure(sim["qa_capacity_frontier"], active_cap_pct=10.0)
    assert len(fig_frontier.data) == 2

    fig_tiers = build_price_tier_action_figure(sim["price_tier_breakdown"])
    assert len(fig_tiers.data) == 3

    decision = svc.decide_single(
        order={"price_usd": 250.0, "store": "Galanz"},
        policy_cfg=cfg,
    )
    fig_single = build_single_order_ev_figure(decision)
    assert len(fig_single.data) == 1

    reports = load_static_reports(category=CATEGORY)
    assert "benchmark" in reports["risk_metrics"]
    assert "bootstrap_95_ci" in reports["diagnostics"]

def test_dashboard_imports_without_pythonpath():
    import os
    import subprocess
    import sys
    from pathlib import Path

    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    code = (
        "import importlib.util; "
        "spec = importlib.util.spec_from_file_location('dash', 'dashboard.py'); "
        "mod = importlib.util.module_from_spec(spec); "
        "spec.loader.exec_module(mod)"
    )
    res = subprocess.run(
        [sys.executable, "-c", code],
        cwd=Path("src/phase3"),
        env=env,
        capture_output=True,
        text=True,
    )
    assert res.returncode == 0, res.stderr
