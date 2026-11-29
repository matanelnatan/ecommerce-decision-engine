"""Step 2.3: Operational Hardening — Capacity-Constrained QA, Scaled Costs,
False-Block LTV Penalty, Price-Observability & Cold-Start Audits, and Brand Governance."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.common.lineage import record_step_lineage
from src.phase2.decision_engine import UnitEconomics

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DATA_DIR = PROJECT_ROOT / "data" / "processed"
REPORTS_DIR = PROJECT_ROOT / "artifacts" / "reports"
DEFAULT_CATEGORY = "Appliances"

_BASE_ECON = UnitEconomics()


@dataclass(frozen=True)
class OperationalPolicyConfig:
    """Realistic unit economics with scaled QA costs, false-block churn cost, and QA capacity."""

    margin_rate: float = _BASE_ECON.margin_rate
    return_loss_rate: float = _BASE_ECON.return_loss_rate
    fixed_return_cost: float = _BASE_ECON.fixed_return_cost
    mitigation_fixed_cost: float = _BASE_ECON.mitigation_cost
    mitigation_pct_cost: float = 0.02  # +2% of item price for handling/QA on high-ticket goods
    mitigation_effectiveness: float = _BASE_ECON.mitigation_effectiveness
    false_block_penalty_rate: float = 0.05  # 5% of price LTV/friction loss when blocking a good order
    max_mitigate_rate: float = 0.10  # Max 10% of orders can be routed to manual QA/packaging


class ConstrainedDecisionEngine:
    """Risk-adjusted EV decision engine supporting operational QA capacity & false-block costs."""

    def __init__(self, cfg: OperationalPolicyConfig | None = None) -> None:
        self.cfg = cfg or OperationalPolicyConfig()

    def qa_cost(self, price: np.ndarray) -> np.ndarray:
        return self.cfg.mitigation_fixed_cost + self.cfg.mitigation_pct_cost * price

    def expected_values(
        self, p_risk: np.ndarray, price: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Compute vectorized (EV_APPROVE, EV_MITIGATE, EV_BLOCK) per order."""
        c = self.cfg
        p = np.clip(p_risk, 0.0, 1.0)
        gain = c.margin_rate * price
        loss = c.return_loss_rate * price + c.fixed_return_cost

        ev_approve = (1.0 - p) * gain - p * loss

        p_mit = p * (1.0 - c.mitigation_effectiveness)
        ev_mitigate = (1.0 - p_mit) * gain - p_mit * loss - self.qa_cost(price)

        # False-block penalty applies when a non-defective order (prob 1 - p) is blocked
        ev_block = -(1.0 - p) * c.false_block_penalty_rate * price
        return ev_approve, ev_mitigate, ev_block

    def decide_2tier(self, p_risk: np.ndarray, price: np.ndarray) -> np.ndarray:
        ev_approve, _, ev_block = self.expected_values(p_risk, price)
        return np.where(ev_approve >= ev_block, "APPROVE", "BLOCK").astype(object)

    def decide_3tier_constrained(
        self,
        p_risk: np.ndarray,
        price: np.ndarray,
        max_mitigate_rate: float | None = None,
    ) -> np.ndarray:
        """Provably optimal cardinality-constrained QA allocation by marginal EV gain."""
        cap_rate = self.cfg.max_mitigate_rate if max_mitigate_rate is None else max_mitigate_rate
        ev_approve, ev_mitigate, ev_block = self.expected_values(p_risk, price)

        actions = np.where(ev_approve >= ev_block, "APPROVE", "BLOCK").astype(object)
        if cap_rate <= 0.0:
            return actions

        best_base_ev = np.maximum(ev_approve, ev_block)
        marginal_ev = ev_mitigate - best_base_ev
        eligible = np.flatnonzero(marginal_ev > 0.0)
        if len(eligible) == 0:
            return actions

        if cap_rate >= 1.0:
            actions[eligible] = "MITIGATE"
            return actions

        max_slots = int(np.floor(len(p_risk) * cap_rate))
        if max_slots <= 0:
            return actions

        if len(eligible) <= max_slots:
            actions[eligible] = "MITIGATE"
        else:
            # Select top `max_slots` orders with highest positive marginal EV from QA
            order = eligible[np.argsort(marginal_ev[eligible])[::-1][:max_slots]]
            actions[order] = "MITIGATE"
        return actions

    def realized_profit(
        self, actions: np.ndarray, y_true: np.ndarray, price: np.ndarray
    ) -> np.ndarray:
        """Compute realized per-order economic profit under the operational cost model."""
        c = self.cfg
        y = y_true.astype(np.float64)
        gain = c.margin_rate * price
        loss = c.return_loss_rate * price + c.fixed_return_cost
        qa = self.qa_cost(price)

        prof_approve = np.where(y == 0.0, gain, -loss)
        prof_mitigate = np.where(
            y == 0.0,
            gain - qa,
            c.mitigation_effectiveness * gain
            - (1.0 - c.mitigation_effectiveness) * loss
            - qa,
        )
        prof_block = np.where(y == 0.0, -c.false_block_penalty_rate * price, 0.0)

        out = np.empty_like(price, dtype=np.float64)
        m_app = actions == "APPROVE"
        m_mit = actions == "MITIGATE"
        m_blk = actions == "BLOCK"
        out[m_app] = prof_approve[m_app]
        out[m_mit] = prof_mitigate[m_mit]
        out[m_blk] = prof_block[m_blk]
        return out


def _evaluate_slice(
    sub_dec: pd.DataFrame,
    acts_hardened: np.ndarray,
    prof_hardened: np.ndarray,
    prof_all_hardened: np.ndarray,
) -> dict[str, Any]:
    p_all = float(sub_dec["profit_approve_all"].sum())
    p_ev2 = float(sub_dec["profit_ev2"].sum())
    p_flat = float(sub_dec["profit_ml_flat"].sum())
    return {
        "orders": int(len(sub_dec)),
        "gmv_usd": round(float(sub_dec["price_usd_filled"].sum()), 2),
        "actual_defect_rate_pct": round(float(sub_dec["target_negative"].mean() * 100.0), 2),
        "base_ev2_lift_vs_approve_all_usd": round(p_ev2 - p_all, 2),
        "base_ev2_lift_vs_ml_flat_usd": round(p_ev2 - p_flat, 2),
        "hardened_3tier_lift_usd": round(float(prof_hardened.sum() - prof_all_hardened.sum()), 2),
        "hardened_approve_pct": round(float((acts_hardened == "APPROVE").mean() * 100.0), 1),
        "hardened_mitigate_pct": round(float((acts_hardened == "MITIGATE").mean() * 100.0), 1),
        "hardened_block_pct": round(float((acts_hardened == "BLOCK").mean() * 100.0), 1),
    }


def build_capacity_frontier(
    p_risk: np.ndarray,
    y_true: np.ndarray,
    price: np.ndarray,
    base_cfg: OperationalPolicyConfig,
) -> list[dict[str, Any]]:
    """Measure profit lift & action mix across warehouse QA capacity caps."""
    eng = ConstrainedDecisionEngine(base_cfg)
    acts_all = np.full(len(y_true), "APPROVE", dtype=object)
    prof_all = float(np.sum(eng.realized_profit(acts_all, y_true, price)))
    total_gmv = float(np.sum(price))

    caps: list[tuple[str, float]] = [
        ("0% (2-Tier Only)", 0.00),
        ("5% QA Cap", 0.05),
        ("10% QA Cap (Default)", 0.10),
        ("15% QA Cap", 0.15),
        ("25% QA Cap", 0.25),
        ("Unlimited QA", 1.00),
    ]

    rows: list[dict[str, Any]] = []
    for label, cap in caps:
        acts = eng.decide_3tier_constrained(p_risk, price, max_mitigate_rate=cap)
        prof = float(np.sum(eng.realized_profit(acts, y_true, price)))
        non_blk = acts != "BLOCK"
        gmv_kept = float(np.sum(price[non_blk])) / total_gmv * 100.0
        defect_kept = float(np.mean(y_true[non_blk])) * 100.0 if np.any(non_blk) else 0.0
        rows.append(
            {
                "capacity_label": label,
                "max_mitigate_rate": cap,
                "net_profit_usd": round(prof, 2),
                "lift_vs_approve_all_usd": round(prof - prof_all, 2),
                "approve_pct": round(float(np.mean(acts == "APPROVE") * 100.0), 2),
                "mitigate_pct": round(float(np.mean(acts == "MITIGATE") * 100.0), 2),
                "block_pct": round(float(np.mean(acts == "BLOCK") * 100.0), 2),
                "gmv_retained_pct": round(gmv_kept, 2),
                "fulfilled_defect_rate_pct": round(defect_kept, 2),
            }
        )
    return rows


def build_false_block_sensitivity(
    p_risk: np.ndarray,
    y_true: np.ndarray,
    price: np.ndarray,
) -> list[dict[str, Any]]:
    """Test how customer churn / false-block penalty moderates blocking aggressiveness."""
    rows: list[dict[str, Any]] = []
    for pen in (0.00, 0.05, 0.10, 0.15):
        cfg = OperationalPolicyConfig(false_block_penalty_rate=pen)
        eng = ConstrainedDecisionEngine(cfg)
        acts_all = np.full(len(y_true), "APPROVE", dtype=object)
        acts_2 = eng.decide_2tier(p_risk, price)
        acts_3 = eng.decide_3tier_constrained(p_risk, price, max_mitigate_rate=0.10)

        prof_all = float(np.sum(eng.realized_profit(acts_all, y_true, price)))
        prof_2 = float(np.sum(eng.realized_profit(acts_2, y_true, price)))
        prof_3 = float(np.sum(eng.realized_profit(acts_3, y_true, price)))

        good_mask = y_true == 0
        false_block_rate_2 = float(np.mean(acts_2[good_mask] == "BLOCK") * 100.0)
        false_block_rate_3 = float(np.mean(acts_3[good_mask] == "BLOCK") * 100.0)

        rows.append(
            {
                "false_block_penalty_rate": pen,
                "ev2_block_pct": round(float(np.mean(acts_2 == "BLOCK") * 100.0), 2),
                "ev2_false_block_rate_pct": round(false_block_rate_2, 2),
                "ev2_lift_usd": round(prof_2 - prof_all, 2),
                "ev3_cap10_block_pct": round(float(np.mean(acts_3 == "BLOCK") * 100.0), 2),
                "ev3_cap10_mitigate_pct": round(float(np.mean(acts_3 == "MITIGATE") * 100.0), 2),
                "ev3_cap10_false_block_rate_pct": round(false_block_rate_3, 2),
                "ev3_cap10_lift_usd": round(prof_3 - prof_all, 2),
            }
        )
    return rows


def build_hardened_price_tiers(
    df_dec: pd.DataFrame,
    acts_hardened: np.ndarray,
    prof_hardened: np.ndarray,
    prof_all: np.ndarray,
) -> list[dict[str, Any]]:
    bins = [-0.01, 20.0, 50.0, 150.0, np.inf]
    labels = ["<$20", "$20-$50", "$50-$150", "$150+"]
    tier_s = pd.cut(df_dec["price_usd_filled"], bins=bins, labels=labels)

    rows: list[dict[str, Any]] = []
    for label in labels:
        mask = (tier_s == label).to_numpy()
        if not np.any(mask):
            continue
        sub = df_dec[mask]
        a = acts_hardened[mask]
        rows.append(
            {
                "price_tier": label,
                "orders": int(mask.sum()),
                "defect_rate_pct": round(float(sub["target_negative"].mean() * 100.0), 2),
                "hardened_lift_usd": round(float(prof_hardened[mask].sum() - prof_all[mask].sum()), 2),
                "approve_pct": round(float(np.mean(a == "APPROVE") * 100.0), 1),
                "mitigate_pct": round(float(np.mean(a == "MITIGATE") * 100.0), 1),
                "block_pct": round(float(np.mean(a == "BLOCK") * 100.0), 1),
            }
        )
    return rows


def build_brand_governance_watchlists(
    df_dec: pd.DataFrame, min_orders: int = 100, top_n: int = 10
) -> dict[str, list[dict[str, Any]]]:
    """Separate High Defect-Rate Brands (quality risk) from High Dollar-Exposure Brands."""
    if "store" not in df_dec.columns:
        return {"high_defect_rate_brands": [], "high_dollar_exposure_brands": []}

    cat_defect_pct = float(df_dec["target_negative"].mean() * 100.0)
    brands = df_dec["store"].fillna("Unknown").astype(str)
    all_rows: list[dict[str, Any]] = []

    for brand, sub in df_dec.groupby(brands):
        if len(sub) < min_orders or brand in {"Unknown", "Unknown Store", "None", ""}:
            continue
        defect_pct = float(sub["target_negative"].mean() * 100.0)
        lift2 = float((sub["profit_ev2"] - sub["profit_approve_all"]).sum())
        all_rows.append(
            {
                "brand_or_store": brand,
                "orders": int(len(sub)),
                "avg_price_usd": round(float(sub["price_usd_filled"].mean()), 2),
                "gmv_usd": round(float(sub["price_usd_filled"].sum()), 2),
                "actual_defect_rate_pct": round(defect_pct, 2),
                "defect_delta_vs_cat_pp": round(defect_pct - cat_defect_pct, 2),
                "ev2_block_rate_pct": round(float((sub["action_2tier"] == "BLOCK").mean() * 100.0), 1),
                "ev2_lift_usd": round(lift2, 2),
            }
        )

    # Strictly above category average by at least +5 percentage points
    high_defect = [r for r in all_rows if r["defect_delta_vs_cat_pp"] >= 5.0]
    high_defect.sort(key=lambda r: r["actual_defect_rate_pct"], reverse=True)

    high_exposure = sorted(all_rows, key=lambda r: r["ev2_lift_usd"], reverse=True)

    return {
        "category_baseline_defect_rate_pct": round(cat_defect_pct, 2),
        "high_defect_rate_brands": high_defect[:top_n],
        "high_dollar_exposure_brands": high_exposure[:top_n],
    }


def run_hardening_audit(
    category: str = DEFAULT_CATEGORY,
    processed_dir: Path = PROCESSED_DATA_DIR,
    reports_dir: Path = REPORTS_DIR,
) -> dict[str, Any]:
    dec_path = processed_dir / f"{category}_test_decisions.parquet"
    feat_path = processed_dir / f"{category}_features.parquet"
    if not dec_path.exists() or not feat_path.exists():
        raise FileNotFoundError("Missing Phase 1/2 artifacts. Run Steps 1.1–2.1 first.")

    df_dec = pd.read_parquet(dec_path).reset_index(drop=True)
    df_feat_test = pd.read_parquet(
        feat_path,
        columns=["split", "has_valid_price", "prior_product_reviews"],
    )
    df_feat_test = df_feat_test[df_feat_test["split"] == "test"].reset_index(drop=True)
    if len(df_dec) != len(df_feat_test):
        raise ValueError(f"Row alignment error: decisions={len(df_dec)} vs features={len(df_feat_test)}")

    p_risk = df_dec["pred_risk_prob"].to_numpy(dtype=np.float64)
    y_true = df_dec["target_negative"].to_numpy(dtype=np.int32)
    price = df_dec["price_usd_filled"].to_numpy(dtype=np.float64)

    default_cfg = OperationalPolicyConfig()
    eng = ConstrainedDecisionEngine(default_cfg)
    acts_all = np.full(len(y_true), "APPROVE", dtype=object)
    acts_hardened = eng.decide_3tier_constrained(p_risk, price)
    prof_all = eng.realized_profit(acts_all, y_true, price)
    prof_hardened = eng.realized_profit(acts_hardened, y_true, price)

    # Audit A: Price Observability (Observed Real Price vs Imputed)
    valid_price_mask = (df_feat_test["has_valid_price"] == 1).to_numpy()
    price_observability = {
        "observed_real_price": _evaluate_slice(
            df_dec[valid_price_mask],
            acts_hardened[valid_price_mask],
            prof_hardened[valid_price_mask],
            prof_all[valid_price_mask],
        ),
        "imputed_price": _evaluate_slice(
            df_dec[~valid_price_mask],
            acts_hardened[~valid_price_mask],
            prof_hardened[~valid_price_mask],
            prof_all[~valid_price_mask],
        ),
    }

    # Audit B: Cold-Start vs Warm-Start
    cold_mask = (df_feat_test["prior_product_reviews"] == 0).to_numpy()
    cold_vs_warm = {
        "cold_start_0_prior": _evaluate_slice(
            df_dec[cold_mask],
            acts_hardened[cold_mask],
            prof_hardened[cold_mask],
            prof_all[cold_mask],
        ),
        "warm_start_gt0_prior": _evaluate_slice(
            df_dec[~cold_mask],
            acts_hardened[~cold_mask],
            prof_hardened[~cold_mask],
            prof_all[~cold_mask],
        ),
    }

    # Audit C & D & E
    capacity_frontier = build_capacity_frontier(p_risk, y_true, price, default_cfg)
    false_block_sens = build_false_block_sensitivity(p_risk, y_true, price)
    hardened_tiers = build_hardened_price_tiers(df_dec, acts_hardened, prof_hardened, prof_all)
    brand_governance = build_brand_governance_watchlists(df_dec, min_orders=100, top_n=10)

    report = {
        "category": category,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "default_hardened_config": asdict(default_cfg),
        "price_observability_audit": price_observability,
        "cold_start_vs_warm_start_audit": cold_vs_warm,
        "qa_capacity_frontier": capacity_frontier,
        "hardened_price_tier_breakdown": hardened_tiers,
        "false_block_penalty_sensitivity": false_block_sens,
        "brand_governance": brand_governance,
    }

    reports_dir.mkdir(parents=True, exist_ok=True)
    report_path = reports_dir / f"{category}_phase2_hardening.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    record_step_lineage(
        step_id="step2_3_hardening_audit",
        step_name="Operational Constraints, Price Observability & Brand Governance Audit",
        inputs={"test_decisions": dec_path.name, "features": feat_path.name},
        outputs={"hardening_report": report_path.name},
        metrics={
            "observed_price_orders_pct": round(float(valid_price_mask.mean() * 100.0), 2),
            "observed_price_ev2_lift_usd": price_observability["observed_real_price"]["base_ev2_lift_vs_approve_all_usd"],
            "cold_start_ev2_lift_usd": cold_vs_warm["cold_start_0_prior"]["base_ev2_lift_vs_approve_all_usd"],
            "hardened_cap10_lift_usd": round(float(prof_hardened.sum() - prof_all.sum()), 2),
            "hardened_cap10_mitigate_pct": round(float(np.mean(acts_hardened == "MITIGATE") * 100.0), 2),
        },
    )

    print("\n=== Audit A: Price Observability (2023 Blind Test) ===")
    for k, v in price_observability.items():
        pct = v["orders"] / len(df_dec) * 100.0
        print(
            f"  {k:<22} | n={v['orders']:>7,} ({pct:5.1f}%) | "
            f"EV2 Lift=+${v['base_ev2_lift_vs_approve_all_usd']:>10,.0f} | "
            f"EV2 vs Flat=+${v['base_ev2_lift_vs_ml_flat_usd']:>8,.0f} | "
            f"Hardened 10% Lift=+${v['hardened_3tier_lift_usd']:>10,.0f}"
        )

    print("\n=== Audit B: Cold-Start vs Warm-Start ===")
    for k, v in cold_vs_warm.items():
        pct = v["orders"] / len(df_dec) * 100.0
        print(
            f"  {k:<22} | n={v['orders']:>7,} ({pct:5.1f}%) | "
            f"EV2 Lift=+${v['base_ev2_lift_vs_approve_all_usd']:>10,.0f} | "
            f"EV2 vs Flat=+${v['base_ev2_lift_vs_ml_flat_usd']:>8,.0f} | "
            f"Hardened 10% Lift=+${v['hardened_3tier_lift_usd']:>10,.0f}"
        )

    print("\n=== Audit C: Warehouse QA Capacity Frontier (Scaled QA=$2.50+2% & 5% False-Block Penalty) ===")
    hdr = f"{'QA Capacity':<22} | {'Lift ($)':>11} | {'Appr%':>6} | {'Mit%':>6} | {'Blk%':>6} | {'GMV%':>6} | {'Defect%':>7}"
    print(hdr)
    print("-" * len(hdr))
    for r in capacity_frontier:
        print(
            f"{r['capacity_label']:<22} | {r['lift_vs_approve_all_usd']:>+11,.0f} | "
            f"{r['approve_pct']:>5.1f}% | {r['mitigate_pct']:>5.1f}% | {r['block_pct']:>5.1f}% | "
            f"{r['gmv_retained_pct']:>5.1f}% | {r['fulfilled_defect_rate_pct']:>6.2f}%"
        )

    print("\n=== Hardened 10%-Cap Policy by Price Tier (A/M/B %) ===")
    for r in hardened_tiers:
        amb = f"{r['approve_pct']:.0f}/{r['mitigate_pct']:.0f}/{r['block_pct']:.0f}"
        print(
            f"  {r['price_tier']:<10} | Orders={r['orders']:>6,} | Lift=+${r['hardened_lift_usd']:>9,.0f} | A/M/B={amb}"
        )

    print("\n=== Audit D: False-Block Churn Penalty Sensitivity ===")
    for r in false_block_sens:
        print(
            f"  Penalty={r['false_block_penalty_rate']*100:>4.0f}% | "
            f"EV2 Blk={r['ev2_block_pct']:>5.1f}% (FalseBlk={r['ev2_false_block_rate_pct']:>4.1f}%) | "
            f"EV3(10%) Blk={r['ev3_cap10_block_pct']:>5.1f}% / Mit={r['ev3_cap10_mitigate_pct']:>4.1f}% | "
            f"Lift=+${r['ev3_cap10_lift_usd']:>9,.0f}"
        )

    print("\n=== Audit E: Corrected Brand Governance (Top 5 True High-Defect Brands, >= +5pp over cat avg) ===")
    for b in brand_governance["high_defect_rate_brands"][:5]:
        print(
            f"  - {b['brand_or_store']:<26} | Orders={b['orders']:>5,} | "
            f"Defect={b['actual_defect_rate_pct']:>5.1f}% ({b['defect_delta_vs_cat_pp']:>+5.1f}pp) | "
            f"AvgPrice=${b['avg_price_usd']:>6.1f} | EV2 Lift=+${b['ev2_lift_usd']:,.0f}"
        )

    print(f"\n[OK] Hardening audit saved to {report_path}")
    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Step 2.3 operational hardening & audit.")
    parser.add_argument("--category", default=DEFAULT_CATEGORY)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    run_hardening_audit(category=args.category)
    return 0


if __name__ == "__main__":
    sys.exit(main())