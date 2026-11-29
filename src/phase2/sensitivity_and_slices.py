"""Step 2.2: Economic Sensitivity Stress-Tests, Bootstrap CIs, Price Slices & Store Watchlist."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.common.lineage import record_step_lineage
from src.phase2.decision_engine import RiskDecisionEngine, UnitEconomics

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DATA_DIR = PROJECT_ROOT / "data" / "processed"
REPORTS_DIR = PROJECT_ROOT / "artifacts" / "reports"
DEFAULT_CATEGORY = "Appliances"


def compute_bootstrap_ci(
    diff_array: np.ndarray,
    n_boot: int = 500,
    seed: int = 42,
) -> dict[str, float]:
    """Compute 95% bootstrap confidence interval for total profit lift ($)."""
    rng = np.random.default_rng(seed)
    n = len(diff_array)
    totals = np.empty(n_boot, dtype=np.float64)
    for i in range(n_boot):
        idx = rng.integers(0, n, size=n)
        totals[i] = float(np.sum(diff_array[idx]))
    point_est = float(np.sum(diff_array))
    ci_low, ci_high = np.percentile(totals, [2.5, 97.5])
    return {
        "point_estimate_usd": round(point_est, 2),
        "ci_95_low_usd": round(float(ci_low), 2),
        "ci_95_high_usd": round(float(ci_high), 2),
    }


def run_sensitivity_grid(
    p_risk: np.ndarray,
    y_true: np.ndarray,
    price: np.ndarray,
) -> list[dict[str, Any]]:
    """Stress-test EV policies across realistic shifts in unit economics."""
    scenarios: list[tuple[str, UnitEconomics]] = [
        ("base_case", UnitEconomics()),
        ("low_margin_20pct", UnitEconomics(margin_rate=0.20)),
        ("high_margin_40pct", UnitEconomics(margin_rate=0.40)),
        ("low_fixed_return_4usd", UnitEconomics(fixed_return_cost=4.0)),
        ("high_fixed_return_12usd", UnitEconomics(fixed_return_cost=12.0)),
        ("mild_return_loss_35pct", UnitEconomics(return_loss_rate=0.35)),
        ("severe_return_loss_70pct", UnitEconomics(return_loss_rate=0.70)),
        ("weak_mitigation_15pct", UnitEconomics(mitigation_effectiveness=0.15)),
        ("strong_mitigation_50pct", UnitEconomics(mitigation_effectiveness=0.50)),
        ("expensive_qa_5usd", UnitEconomics(mitigation_cost=5.0)),
        (
            "worst_case_stress",
            UnitEconomics(
                margin_rate=0.22,
                return_loss_rate=0.65,
                fixed_return_cost=10.0,
                mitigation_cost=4.0,
                mitigation_effectiveness=0.20,
            ),
        ),
        (
            "favorable_ops_stress",
            UnitEconomics(
                margin_rate=0.38,
                return_loss_rate=0.40,
                fixed_return_cost=5.0,
                mitigation_cost=1.5,
                mitigation_effectiveness=0.45,
            ),
        ),
    ]

    rows: list[dict[str, Any]] = []
    for name, econ in scenarios:
        eng = RiskDecisionEngine(econ=econ)
        acts_all = np.full(len(y_true), "APPROVE", dtype=object)
        acts_2 = eng.decide_2tier(p_risk, price)
        acts_3 = eng.decide_3tier(p_risk, price)

        prof_all = float(np.sum(eng.realized_profit(acts_all, y_true, price)))
        prof_2 = float(np.sum(eng.realized_profit(acts_2, y_true, price)))
        prof_3 = float(np.sum(eng.realized_profit(acts_3, y_true, price)))

        rows.append(
            {
                "scenario": name,
                "params": asdict(econ),
                "approve_all_profit_usd": round(prof_all, 2),
                "ev2_profit_usd": round(prof_2, 2),
                "ev2_lift_usd": round(prof_2 - prof_all, 2),
                "ev3_profit_usd": round(prof_3, 2),
                "ev3_lift_usd": round(prof_3 - prof_all, 2),
                "ev2_block_rate_pct": round(float(np.mean(acts_2 == "BLOCK") * 100.0), 2),
                "ev3_mitigate_rate_pct": round(float(np.mean(acts_3 == "MITIGATE") * 100.0), 2),
                "ev3_block_rate_pct": round(float(np.mean(acts_3 == "BLOCK") * 100.0), 2),
            }
        )
    return rows


def build_price_tier_breakdown(df: pd.DataFrame) -> list[dict[str, Any]]:
    """Aggregate 2023 performance across actionable order price tiers."""
    bins = [-0.01, 20.0, 50.0, 150.0, np.inf]
    labels = ["<$20", "$20-$50", "$50-$150", "$150+"]
    tier_series = pd.cut(df["price_usd_filled"], bins=bins, labels=labels)

    results: list[dict[str, Any]] = []
    for label in labels:
        sub = df[tier_series == label]
        if sub.empty:
            continue
        p_all = float(sub["profit_approve_all"].sum())
        p_ev2 = float(sub["profit_ev2"].sum())
        p_ev3 = float(sub["profit_ev3"].sum())
        results.append(
            {
                "price_tier": label,
                "orders": int(len(sub)),
                "gmv_usd": round(float(sub["price_usd_filled"].sum()), 2),
                "actual_defect_rate_pct": round(float(sub["target_negative"].mean() * 100.0), 2),
                "mean_pred_risk_pct": round(float(sub["pred_risk_prob"].mean() * 100.0), 2),
                "approve_all_profit_usd": round(p_all, 2),
                "ev2_profit_usd": round(p_ev2, 2),
                "ev2_lift_usd": round(p_ev2 - p_all, 2),
                "ev3_profit_usd": round(p_ev3, 2),
                "ev3_lift_usd": round(p_ev3 - p_all, 2),
                "ev3_approve_pct": round(float((sub["action_3tier"] == "APPROVE").mean() * 100.0), 1),
                "ev3_mitigate_pct": round(float((sub["action_3tier"] == "MITIGATE").mean() * 100.0), 1),
                "ev3_block_pct": round(float((sub["action_3tier"] == "BLOCK").mean() * 100.0), 1),
            }
        )
    return results


def build_monthly_drift_report(df: pd.DataFrame) -> list[dict[str, Any]]:
    """Track monthly calibration stability and profit lift across 2023."""
    months = pd.to_datetime(df["review_ts"]).dt.strftime("%Y-%m")
    rows: list[dict[str, Any]] = []
    for m, sub in df.groupby(months, sort=True):
        if len(sub) < 50:
            continue
        p_all = float(sub["profit_approve_all"].sum())
        p_ev2 = float(sub["profit_ev2"].sum())
        p_ev3 = float(sub["profit_ev3"].sum())
        actual_rate = float(sub["target_negative"].mean())
        pred_rate = float(sub["pred_risk_prob"].mean())
        rows.append(
            {
                "month": str(m),
                "orders": int(len(sub)),
                "actual_defect_rate_pct": round(actual_rate * 100.0, 2),
                "mean_pred_risk_pct": round(pred_rate * 100.0, 2),
                "calibration_gap_pp": round((pred_rate - actual_rate) * 100.0, 2),
                "approve_all_profit_usd": round(p_all, 2),
                "ev2_lift_usd": round(p_ev2 - p_all, 2),
                "ev3_lift_usd": round(p_ev3 - p_all, 2),
            }
        )
    return rows


def build_store_watchlist(
    df: pd.DataFrame, min_orders: int = 100, top_n: int = 15
) -> list[dict[str, Any]]:
    """Identify highest-risk stores/vendors by EV loss prevented (actionable for Category Ops)."""
    if "store" not in df.columns:
        return []

    stores = df["store"].fillna("Unknown Store").astype(str)
    rows: list[dict[str, Any]] = []
    for store_name, sub in df.groupby(stores):
        if len(sub) < min_orders or store_name in {"Unknown Store", "None", ""}:
            continue
        p_all = float(sub["profit_approve_all"].sum())
        p_ev2 = float(sub["profit_ev2"].sum())
        p_ev3 = float(sub["profit_ev3"].sum())
        rows.append(
            {
                "store": store_name,
                "orders": int(len(sub)),
                "gmv_usd": round(float(sub["price_usd_filled"].sum()), 2),
                "actual_defect_rate_pct": round(float(sub["target_negative"].mean() * 100.0), 2),
                "mean_pred_risk_pct": round(float(sub["pred_risk_prob"].mean() * 100.0), 2),
                "ev2_block_rate_pct": round(float((sub["action_2tier"] == "BLOCK").mean() * 100.0), 1),
                "approve_all_profit_usd": round(p_all, 2),
                "ev2_lift_usd": round(p_ev2 - p_all, 2),
                "ev3_lift_usd": round(p_ev3 - p_all, 2),
            }
        )

    rows.sort(key=lambda r: r["ev2_lift_usd"], reverse=True)
    return rows[:top_n]


def run_diagnostics(
    category: str = DEFAULT_CATEGORY,
    processed_dir: Path = PROCESSED_DATA_DIR,
    reports_dir: Path = REPORTS_DIR,
) -> dict[str, Any]:
    """Generate full Step 2.2 business diagnostics & sensitivity report."""
    decisions_path = processed_dir / f"{category}_test_decisions.parquet"
    if not decisions_path.exists():
        raise FileNotFoundError(
            f"Missing {decisions_path}. Run Step 2.1 (decision_engine) first."
        )

    print(f"[INFO] Loading 2023 scored decisions from {decisions_path.name}...")
    df = pd.read_parquet(decisions_path)

    p_risk = df["pred_risk_prob"].to_numpy(dtype=np.float64)
    y_true = df["target_negative"].to_numpy(dtype=np.int32)
    price = df["price_usd_filled"].to_numpy(dtype=np.float64)

    print("[INFO] Computing 95% bootstrap confidence intervals (500 resamples)...")
    lift_ev2_ci = compute_bootstrap_ci(
        (df["profit_ev2"] - df["profit_approve_all"]).to_numpy(dtype=np.float64)
    )
    lift_ev3_ci = compute_bootstrap_ci(
        (df["profit_ev3"] - df["profit_approve_all"]).to_numpy(dtype=np.float64)
    )
    lift_ev2_vs_flat_ci = compute_bootstrap_ci(
        (df["profit_ev2"] - df["profit_ml_flat"]).to_numpy(dtype=np.float64)
    )

    print("[INFO] Running 12-scenario economic stress-test grid...")
    sensitivity_grid = run_sensitivity_grid(p_risk, y_true, price)
    price_tiers = build_price_tier_breakdown(df)
    monthly_drift = build_monthly_drift_report(df)
    store_watchlist = build_store_watchlist(df, min_orders=100, top_n=15)

    ev2_win_rate = sum(1 for r in sensitivity_grid if r["ev2_lift_usd"] > 0) / len(sensitivity_grid)
    ev3_win_rate = sum(1 for r in sensitivity_grid if r["ev3_lift_usd"] > 0) / len(sensitivity_grid)

    report = {
        "category": category,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "bootstrap_95_ci": {
            "ev2_lift_vs_approve_all": lift_ev2_ci,
            "ev3_lift_vs_approve_all": lift_ev3_ci,
            "ev2_lift_vs_ml_flat": lift_ev2_vs_flat_ci,
        },
        "sensitivity_summary": {
            "scenarios_tested": len(sensitivity_grid),
            "ev2_positive_lift_rate": round(ev2_win_rate, 4),
            "ev3_positive_lift_rate": round(ev3_win_rate, 4),
            "min_ev2_lift_usd": min(r["ev2_lift_usd"] for r in sensitivity_grid),
            "max_ev2_lift_usd": max(r["ev2_lift_usd"] for r in sensitivity_grid),
        },
        "sensitivity_grid": sensitivity_grid,
        "price_tier_breakdown": price_tiers,
        "monthly_drift_2023": monthly_drift,
        "store_risk_watchlist_top15": store_watchlist,
    }

    reports_dir.mkdir(parents=True, exist_ok=True)
    report_path = reports_dir / f"{category}_phase2_diagnostics.json"
    report_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    record_step_lineage(
        step_id="step2_2_sensitivity_diagnostics",
        step_name="Economic Stress-Testing, Bootstrap CI & Slice Diagnostics",
        inputs={"test_decisions_parquet": decisions_path.name},
        outputs={"diagnostics_report": report_path.name},
        metrics={
            "scenarios_tested": len(sensitivity_grid),
            "ev2_stress_win_rate": round(ev2_win_rate, 4),
            "ev2_lift_ci95_low_usd": lift_ev2_ci["ci_95_low_usd"],
            "ev2_lift_ci95_high_usd": lift_ev2_ci["ci_95_high_usd"],
            "stores_flagged_watchlist": len(store_watchlist),
        },
    )

    print("\n=== Bootstrap 95% Confidence Intervals (2023 Blind Test) ===")
    print(
        f"  EV 2-Tier vs Approve-All : +${lift_ev2_ci['point_estimate_usd']:,.2f} "
        f"[95% CI: +${lift_ev2_ci['ci_95_low_usd']:,.2f}, +${lift_ev2_ci['ci_95_high_usd']:,.2f}]"
    )
    print(
        f"  EV 3-Tier vs Approve-All : +${lift_ev3_ci['point_estimate_usd']:,.2f} "
        f"[95% CI: +${lift_ev3_ci['ci_95_low_usd']:,.2f}, +${lift_ev3_ci['ci_95_high_usd']:,.2f}]"
    )
    print(
        f"  EV 2-Tier vs ML-Flat     : +${lift_ev2_vs_flat_ci['point_estimate_usd']:,.2f} "
        f"[95% CI: +${lift_ev2_vs_flat_ci['ci_95_low_usd']:,.2f}, +${lift_ev2_vs_flat_ci['ci_95_high_usd']:,.2f}]"
    )

    print("\n=== Price-Tier Breakdown (2023) ===")
    p_hdr = (
        f"{'Tier':<10} | {'Orders':>8} | {'Defect%':>7} | {'ApprAll ($)':>12} | "
        f"{'EV2 Lift ($)':>12} | {'EV3 Lift ($)':>12} | {'A/M/B % (3-Tier)':>18}"
    )
    print(p_hdr)
    print("-" * len(p_hdr))
    for r in price_tiers:
        amb = f"{r['ev3_approve_pct']:.0f}/{r['ev3_mitigate_pct']:.0f}/{r['ev3_block_pct']:.0f}"
        print(
            f"{r['price_tier']:<10} | {r['orders']:>8,} | {r['actual_defect_rate_pct']:>6.2f}% | "
            f"{r['approve_all_profit_usd']:>12,.0f} | {r['ev2_lift_usd']:>+12,.0f} | "
            f"{r['ev3_lift_usd']:>+12,.0f} | {amb:>18}"
        )

    print("\n=== Sensitivity Stress-Test Summary (12 Scenarios) ===")
    s_hdr = f"{'Scenario':<25} | {'ApprAll ($)':>12} | {'EV2 Lift ($)':>12} | {'EV3 Lift ($)':>12} | {'EV2 Blk%':>8}"
    print(s_hdr)
    print("-" * len(s_hdr))
    for r in sensitivity_grid:
        print(
            f"{r['scenario']:<25} | {r['approve_all_profit_usd']:>12,.0f} | "
            f"{r['ev2_lift_usd']:>+12,.0f} | {r['ev3_lift_usd']:>+12,.0f} | "
            f"{r['ev2_block_rate_pct']:>7.1f}%"
        )

    if store_watchlist:
        print("\n=== Top 5 High-Risk Stores Watchlist (min 100 orders) ===")
        for s in store_watchlist[:5]:
            print(
                f"  - {s['store']:<28} | Orders={s['orders']:>5,} | "
                f"Defect={s['actual_defect_rate_pct']:>5.1f}% | "
                f"EV2 Lift=+${s['ev2_lift_usd']:,.0f}"
            )

    print(f"\n[OK] Diagnostics report saved to {report_path}")
    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Step 2.2 sensitivity analysis and business slice diagnostics."
    )
    parser.add_argument(
        "--category",
        default=DEFAULT_CATEGORY,
        help=f"Category name (default: {DEFAULT_CATEGORY})",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    run_diagnostics(category=args.category)
    return 0


if __name__ == "__main__":
    sys.exit(main())