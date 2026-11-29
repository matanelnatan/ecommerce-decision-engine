"""Step 2.1: Risk-Adjusted E-Commerce Decision Engine & Temporal Backtesting."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import duckdb
import joblib
import numpy as np
import pandas as pd

from src.common.lineage import record_step_lineage

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DATA_DIR = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "artifacts" / "models"
REPORTS_DIR = PROJECT_ROOT / "artifacts" / "reports"
DEFAULT_CATEGORY = "Appliances"


@dataclass(frozen=True)
class UnitEconomics:
    """Economic parameters governing risk-adjusted fulfillment decisions."""

    margin_rate: float = 0.30          # Gross margin earned on a satisfied order
    return_loss_rate: float = 0.55     # Fraction of price lost on a negative/returned order
    fixed_return_cost: float = 8.00    # Fixed reverse-logistics + support handling cost ($)
    mitigation_cost: float = 2.50      # Pre-shipment QA / fitment check cost ($)
    mitigation_effectiveness: float = 0.35  # Relative reduction in failure risk when mitigated

    def break_even_risk(self, price: np.ndarray | float) -> np.ndarray:
        """Risk probability threshold above which standard fulfillment has negative EV."""
        p = np.asarray(price, dtype=np.float64)
        gain = self.margin_rate * p
        loss = self.fixed_return_cost + self.return_loss_rate * p
        return gain / np.maximum(gain + loss, 1e-9)


class RiskDecisionEngine:
    """Computes Expected Value across operational actions and selects optimal policies."""

    def __init__(self, econ: UnitEconomics | None = None) -> None:
        self.econ = econ or UnitEconomics()

    def expected_values(
        self, risk_prob: np.ndarray, price: np.ndarray
    ) -> dict[str, np.ndarray]:
        """Compute expected net profit ($) for APPROVE, MITIGATE, and BLOCK."""
        p_neg = np.clip(np.asarray(risk_prob, dtype=np.float64), 0.0, 1.0)
        prc = np.maximum(np.asarray(price, dtype=np.float64), 0.0)
        e = self.econ

        gain = e.margin_rate * prc
        loss = e.fixed_return_cost + e.return_loss_rate * prc

        ev_approve = (1.0 - p_neg) * gain - p_neg * loss

        p_neg_mit = p_neg * (1.0 - e.mitigation_effectiveness)
        ev_mitigate = (1.0 - p_neg_mit) * gain - p_neg_mit * loss - e.mitigation_cost

        ev_block = np.zeros_like(ev_approve)

        return {
            "ev_approve": ev_approve,
            "ev_mitigate": ev_mitigate,
            "ev_block": ev_block,
        }

    def decide_2tier(self, risk_prob: np.ndarray, price: np.ndarray) -> np.ndarray:
        """Pure counterfactual-free policy: APPROVE if EV > 0 else BLOCK."""
        evs = self.expected_values(risk_prob, price)
        return np.where(evs["ev_approve"] > 0.0, "APPROVE", "BLOCK")

    def decide_3tier(self, risk_prob: np.ndarray, price: np.ndarray) -> np.ndarray:
        """Full operational policy maximizing EV across APPROVE, MITIGATE, and BLOCK."""
        evs = self.expected_values(risk_prob, price)
        stacked = np.vstack([evs["ev_approve"], evs["ev_mitigate"], evs["ev_block"]])
        best_idx = np.argmax(stacked, axis=0)
        labels = np.array(["APPROVE", "MITIGATE", "BLOCK"])
        return labels[best_idx]

    def score_single_order(self, risk_prob: float, price: float) -> dict[str, Any]:
        """Real-time single-order decision payload (used by serving API & dashboard)."""
        p_arr = np.array([risk_prob], dtype=np.float64)
        prc_arr = np.array([price], dtype=np.float64)
        evs = self.expected_values(p_arr, prc_arr)
        action_2 = str(self.decide_2tier(p_arr, prc_arr)[0])
        action_3 = str(self.decide_3tier(p_arr, prc_arr)[0])
        be_risk = float(self.econ.break_even_risk(price))
        return {
            "risk_probability": round(float(risk_prob), 4),
            "price_usd": round(float(price), 2),
            "break_even_risk": round(be_risk, 4),
            "ev_approve_usd": round(float(evs["ev_approve"][0]), 2),
            "ev_mitigate_usd": round(float(evs["ev_mitigate"][0]), 2),
            "ev_block_usd": 0.0,
            "recommended_action_2tier": action_2,
            "recommended_action_3tier": action_3,
        }

    def realized_profit(
        self,
        actions: np.ndarray,
        y_true: np.ndarray,
        price: np.ndarray,
    ) -> np.ndarray:
        """Evaluate realized net profit ($) per order on historical ground-truth labels."""
        y = np.asarray(y_true, dtype=np.int32)
        prc = np.maximum(np.asarray(price, dtype=np.float64), 0.0)
        e = self.econ

        gain = e.margin_rate * prc
        loss = e.fixed_return_cost + e.return_loss_rate * prc

        profit_approve = np.where(y == 0, gain, -loss)
        # Expected counterfactual outcome under mitigation:
        # satisfied orders stay satisfied minus QA cost; bad orders are prevented with probability delta
        profit_mitigate = np.where(
            y == 0,
            gain - e.mitigation_cost,
            e.mitigation_effectiveness * gain
            - (1.0 - e.mitigation_effectiveness) * loss
            - e.mitigation_cost,
        )

        out = np.zeros_like(profit_approve)
        approve_mask = actions == "APPROVE"
        mitigate_mask = actions == "MITIGATE"
        out[approve_mask] = profit_approve[approve_mask]
        out[mitigate_mask] = profit_mitigate[mitigate_mask]
        return out


def _sql_path(path: Path) -> str:
    return path.as_posix().replace("'", "''")


def load_eval_dataframe(
    features_path: Path, feature_cols: list[str]
) -> tuple[pd.DataFrame, list[str]]:
    """Load val and test splits along with available identifier columns."""
    feat_sql = _sql_path(features_path)
    con = duckdb.connect(":memory:")
    try:
        desc = con.execute(
            f"DESCRIBE SELECT * FROM read_parquet('{feat_sql}')"
        ).fetchall()
        available_cols = {row[0] for row in desc}

        candidate_meta = [
            "parent_asin",
            "asin",
            "user_id",
            "store",
            "main_category",
            "rating",
        ]
        meta_cols = [c for c in candidate_meta if c in available_cols and c not in feature_cols]

        meta_select = (", ".join(meta_cols) + ", ") if meta_cols else ""
        feat_select = ", ".join(f"CAST({c} AS DOUBLE) AS {c}" for c in feature_cols)

        df = con.execute(
            f"""
            SELECT
                split,
                review_ts,
                target_negative::INTEGER AS target_negative,
                {meta_select}
                {feat_select}
            FROM read_parquet('{feat_sql}')
            WHERE split IN ('val', 'test')
            ORDER BY review_ts ASC
            """
        ).df()
    finally:
        con.close()

    return df, meta_cols


def tune_flat_threshold(
    engine: RiskDecisionEngine,
    scores: np.ndarray,
    y_val: np.ndarray,
    price_val: np.ndarray,
) -> float:
    """Grid-search the best single probability cutoff on validation (2022) to maximize profit."""
    thresholds = np.linspace(0.10, 0.60, 101)
    best_t = 0.30
    best_profit = -np.inf
    for t in thresholds:
        actions = np.where(scores < t, "APPROVE", "BLOCK")
        total_p = float(np.sum(engine.realized_profit(actions, y_val, price_val)))
        if total_p > best_profit:
            best_profit = total_p
            best_t = float(t)
    return round(best_t, 4)


def summarize_policy(
    name: str,
    actions: np.ndarray,
    profits: np.ndarray,
    y_true: np.ndarray,
    price: np.ndarray,
    baseline_profit: float,
) -> dict[str, Any]:
    """Compute executive business KPIs for a candidate policy."""
    n = len(actions)
    approved = actions == "APPROVE"
    mitigated = actions == "MITIGATE"
    blocked = actions == "BLOCK"
    fulfilled = approved | mitigated

    total_profit = float(np.sum(profits))
    profit_lift = total_profit - baseline_profit
    gmv_retained = float(np.sum(price[fulfilled]))
    total_gmv = float(np.sum(price)) or 1.0

    # Bad orders avoided via BLOCK
    total_bad = int(np.sum(y_true == 1))
    blocked_bad = int(np.sum((y_true == 1) & blocked))
    fulfilled_bad_rate = (
        float(np.mean(y_true[fulfilled])) if np.any(fulfilled) else 0.0
    )

    return {
        "policy": name,
        "total_net_profit_usd": round(total_profit, 2),
        "profit_lift_vs_approve_all_usd": round(profit_lift, 2),
        "profit_lift_pct": round(
            (profit_lift / abs(baseline_profit) * 100.0) if baseline_profit != 0 else 0.0,
            2,
        ),
        "avg_profit_per_order_usd": round(total_profit / n, 4),
        "approve_rate_pct": round(float(np.mean(approved) * 100.0), 2),
        "mitigate_rate_pct": round(float(np.mean(mitigated) * 100.0), 2),
        "block_rate_pct": round(float(np.mean(blocked) * 100.0), 2),
        "gmv_retained_pct": round(gmv_retained / total_gmv * 100.0, 2),
        "bad_orders_blocked_pct": round(
            (blocked_bad / total_bad * 100.0) if total_bad else 0.0, 2
        ),
        "fulfilled_defect_rate_pct": round(fulfilled_bad_rate * 100.0, 2),
    }


def run_backtest(
    category: str = DEFAULT_CATEGORY,
    processed_dir: Path = PROCESSED_DATA_DIR,
    models_dir: Path = MODELS_DIR,
    reports_dir: Path = REPORTS_DIR,
    econ: UnitEconomics | None = None,
) -> dict[str, Any]:
    """Run leakage-free policy backtest on 2023 blind test set and persist decisions."""
    features_path = processed_dir / f"{category}_features.parquet"
    bundle_path = models_dir / f"{category}_risk_model_bundle.joblib"

    if not features_path.exists() or not bundle_path.exists():
        raise FileNotFoundError(
            "Missing features parquet or trained model bundle. Run Steps 1.1 and 1.2 first."
        )

    bundle = joblib.load(bundle_path)
    feature_cols: list[str] = bundle["feature_columns"]
    gbm = bundle["gbm_model"]
    calibrator = bundle["calibrator"]

    print(f"[INFO] Loading val (2022) and test (2023) records from {features_path.name}...")
    df, meta_cols = load_eval_dataframe(features_path, feature_cols)

    X_all = df[feature_cols].to_numpy(dtype=np.float32)
    raw_probs = gbm.predict_proba(X_all)[:, 1]
    cal_probs = calibrator.predict_proba(raw_probs)

    df["pred_risk_prob"] = cal_probs.astype(np.float64)

    val_df = df[df["split"] == "val"].copy()
    test_df = df[df["split"] == "test"].copy()

    engine = RiskDecisionEngine(econ=econ)

    # Tune baseline flat cutoffs strictly on validation (2022)
    heur_t = tune_flat_threshold(
        engine,
        val_df["prod_prior_neg_rate"].to_numpy(dtype=np.float64),
        val_df["target_negative"].to_numpy(dtype=np.int32),
        val_df["price_usd_filled"].to_numpy(dtype=np.float64),
    )
    ml_flat_t = tune_flat_threshold(
        engine,
        val_df["pred_risk_prob"].to_numpy(dtype=np.float64),
        val_df["target_negative"].to_numpy(dtype=np.int32),
        val_df["price_usd_filled"].to_numpy(dtype=np.float64),
    )

    # Evaluate all 5 policies on blind test set (2023)
    y_test = test_df["target_negative"].to_numpy(dtype=np.int32)
    price_test = test_df["price_usd_filled"].to_numpy(dtype=np.float64)
    p_test = test_df["pred_risk_prob"].to_numpy(dtype=np.float64)
    heur_test = test_df["prod_prior_neg_rate"].to_numpy(dtype=np.float64)

    evs_test = engine.expected_values(p_test, price_test)

    policies_actions = {
        "approve_all": np.full(len(test_df), "APPROVE", dtype=object),
        "heuristic_block": np.where(heur_test < heur_t, "APPROVE", "BLOCK"),
        "ml_flat_threshold": np.where(p_test < ml_flat_t, "APPROVE", "BLOCK"),
        "ev_optimal_2tier": engine.decide_2tier(p_test, price_test),
        "ev_optimal_3tier": engine.decide_3tier(p_test, price_test),
    }

    profits_map = {
        name: engine.realized_profit(acts, y_test, price_test)
        for name, acts in policies_actions.items()
    }
    baseline_profit = float(np.sum(profits_map["approve_all"]))

    policy_summaries = [
        summarize_policy(
            name=name,
            actions=policies_actions[name],
            profits=profits_map[name],
            y_true=y_test,
            price=price_test,
            baseline_profit=baseline_profit,
        )
        for name in [
            "approve_all",
            "heuristic_block",
            "ml_flat_threshold",
            "ev_optimal_2tier",
            "ev_optimal_3tier",
        ]
    ]

    # Save enriched 2023 decision dataset for Phase 2.2 slice/sensitivity analysis & Phase 3 dashboard
    out_cols = ["review_ts", *meta_cols, "price_usd_filled", "prod_prior_neg_rate", "target_negative"]
    decisions_df = test_df[out_cols].copy()
    decisions_df["pred_risk_prob"] = p_test
    decisions_df["break_even_risk"] = engine.econ.break_even_risk(price_test)
    decisions_df["ev_approve_usd"] = evs_test["ev_approve"]
    decisions_df["ev_mitigate_usd"] = evs_test["ev_mitigate"]
    decisions_df["action_2tier"] = policies_actions["ev_optimal_2tier"]
    decisions_df["action_3tier"] = policies_actions["ev_optimal_3tier"]
    decisions_df["profit_approve_all"] = profits_map["approve_all"]
    decisions_df["profit_ml_flat"] = profits_map["ml_flat_threshold"]
    decisions_df["profit_ev2"] = profits_map["ev_optimal_2tier"]
    decisions_df["profit_ev3"] = profits_map["ev_optimal_3tier"]

    decisions_path = processed_dir / f"{category}_test_decisions.parquet"
    decisions_df.to_parquet(decisions_path, index=False)

    reports_dir.mkdir(parents=True, exist_ok=True)
    report_path = reports_dir / f"{category}_phase2_backtest.json"

    report = {
        "category": category,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "test_order_count": int(len(test_df)),
        "test_total_gmv_usd": round(float(np.sum(price_test)), 2),
        "unit_economics": asdict(engine.econ),
        "val_2022_tuned_thresholds": {
            "heuristic_block_cutoff": heur_t,
            "ml_flat_cutoff": ml_flat_t,
        },
        "policy_comparison_2023": policy_summaries,
    }
    report_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    by_name = {p["policy"]: p for p in policy_summaries}
    record_step_lineage(
        step_id="step2_1_decision_engine",
        step_name="Risk-Adjusted Decision Engine & 2023 Policy Backtest",
        inputs={
            "features_parquet": features_path.name,
            "model_bundle": bundle_path.name,
        },
        outputs={
            "test_decisions_parquet": decisions_path.name,
            "backtest_report": report_path.name,
        },
        metrics={
            "approve_all_profit_usd": by_name["approve_all"]["total_net_profit_usd"],
            "ev2_profit_usd": by_name["ev_optimal_2tier"]["total_net_profit_usd"],
            "ev2_lift_usd": by_name["ev_optimal_2tier"]["profit_lift_vs_approve_all_usd"],
            "ev3_profit_usd": by_name["ev_optimal_3tier"]["total_net_profit_usd"],
            "ev3_lift_usd": by_name["ev_optimal_3tier"]["profit_lift_vs_approve_all_usd"],
        },
    )

    print(
        f"\n=== 2023 Blind Backtest ({len(test_df):,} orders | GMV=${np.sum(price_test):,.0f}) ==="
    )
    print(
        f"Validation-tuned cutoffs -> Heuristic={heur_t:.3f} | ML Flat={ml_flat_t:.3f}\n"
    )
    header = (
        f"{'Policy':<20} | {'Net Profit ($)':>14} | {'Lift ($)':>12} | {'Lift %':>7} | "
        f"{'Appr%':>6} | {'Mit%':>5} | {'Blk%':>6} | {'GMV%':>6} | {'Defect%':>7}"
    )
    print(header)
    print("-" * len(header))
    for p in policy_summaries:
        print(
            f"{p['policy']:<20} | {p['total_net_profit_usd']:>14,.2f} | "
            f"{p['profit_lift_vs_approve_all_usd']:>+12,.2f} | "
            f"{p['profit_lift_pct']:>+6.2f}% | "
            f"{p['approve_rate_pct']:>5.1f}% | "
            f"{p['mitigate_rate_pct']:>4.1f}% | "
            f"{p['block_rate_pct']:>5.1f}% | "
            f"{p['gmv_retained_pct']:>5.1f}% | "
            f"{p['fulfilled_defect_rate_pct']:>6.2f}%"
        )

    print(f"\n[OK] Scored 2023 decisions saved to {decisions_path}")
    print(f"[OK] Backtest report saved to {report_path}")
    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Risk-Adjusted Decision Engine backtest on 2023 test set."
    )
    parser.add_argument(
        "--category",
        default=DEFAULT_CATEGORY,
        help=f"Category name (default: {DEFAULT_CATEGORY})",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    run_backtest(category=args.category)
    return 0


if __name__ == "__main__":
    sys.exit(main())