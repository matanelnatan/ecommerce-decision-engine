"""Step 3.1: Production Risk Scoring, Compact Feature Store, and Real-Time EV Decision Service."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from src.common.lineage import record_step_lineage
from src.phase2.operational_constraints import (
    ConstrainedDecisionEngine,
    OperationalPolicyConfig,
    build_capacity_frontier,
    build_hardened_price_tiers,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DATA_DIR = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "artifacts" / "models"
REPORTS_DIR = PROJECT_ROOT / "artifacts" / "reports"
DEFAULT_CATEGORY = "Appliances"


def build_feature_store(
    category: str = DEFAULT_CATEGORY,
    processed_dir: Path = PROCESSED_DATA_DIR,
    models_dir: Path = MODELS_DIR,
) -> tuple[Path, Path]:
    """Build compact latest-state product & store feature store from Phase 1 features."""
    feat_path = processed_dir / f"{category}_features.parquet"
    bundle_path = models_dir / f"{category}_risk_model_bundle.joblib"
    if not feat_path.exists() or not bundle_path.exists():
        raise FileNotFoundError("Missing Phase 1 features or model bundle.")

    bundle = joblib.load(bundle_path)
    feature_cols: list[str] = list(bundle["feature_columns"])
    meta_cols = ["parent_asin", "store", "category_leaf", "review_ts"]
    needed_cols = list(dict.fromkeys(meta_cols + feature_cols))

    df = pd.read_parquet(feat_path, columns=needed_cols)

    # Latest known snapshot per parent_asin
    df_sorted = df.sort_values("review_ts", kind="mergesort")
    prod_latest = df_sorted.drop_duplicates(subset=["parent_asin"], keep="last").reset_index(drop=True)

    # Category median prices (for exact price_ratio_to_cat_median recomputation on price override)
    valid_prices = df[df["has_valid_price"] == 1] if "has_valid_price" in df.columns else df
    global_median_price = float(valid_prices["price_usd_filled"].median())
    cat_medians = (
        valid_prices.groupby("category_leaf")["price_usd_filled"].median().to_dict()
        if "category_leaf" in valid_prices.columns
        else {}
    )
    cat_medians = {str(k): round(float(v), 4) for k, v in cat_medians.items() if pd.notna(v) and v > 0}

    # Latest store priors for Cold-Start fallback
    store_latest = (
        df_sorted.dropna(subset=["store"])
        .drop_duplicates(subset=["store"], keep="last")
        .set_index("store")[["store_prior_reviews", "store_prior_neg_rate", "store_90d_neg_rate"]]
        .to_dict(orient="index")
    )
    store_priors = {
        str(k): {fk: round(float(fv), 6) for fk, fv in v.items()}
        for k, v in store_latest.items()
    }

    # Cold-start baseline feature vector (medians from cold-start products, fallback to global)
    cold_df = df[df["prior_product_reviews"] == 0] if "prior_product_reviews" in df.columns else df
    cold_defaults: dict[str, float] = {}
    for col in feature_cols:
        val = cold_df[col].median() if len(cold_df) > 0 else df[col].median()
        if pd.isna(val):
            val = df[col].median()
        cold_defaults[col] = float(0.0 if pd.isna(val) else val)

    # Explicit cold-start structural invariants
    for zero_col in (
        "prior_product_reviews",
        "days_since_first_review",
        "days_since_prev_review",
        "prod_90d_reviews",
        "prod_365d_reviews",
    ):
        if zero_col in cold_defaults:
            cold_defaults[zero_col] = 0.0
    if "is_cold_start_product" in cold_defaults:
        cold_defaults["is_cold_start_product"] = 1.0

    models_dir.mkdir(parents=True, exist_ok=True)
    store_path = models_dir / f"{category}_feature_store.parquet"
    meta_path = models_dir / f"{category}_feature_store_meta.json"

    prod_latest.to_parquet(store_path, index=False)
    meta_payload = {
        "category": category,
        "built_at_utc": datetime.now(timezone.utc).isoformat(),
        "unique_products": int(len(prod_latest)),
        "unique_stores": int(len(store_priors)),
        "global_median_price_usd": round(global_median_price, 4),
        "category_median_prices": cat_medians,
        "cold_start_defaults": cold_defaults,
        "store_priors": store_priors,
    }
    meta_path.write_text(json.dumps(meta_payload, indent=2, ensure_ascii=False), encoding="utf-8")

    record_step_lineage(
        step_id="step3_1_feature_store",
        step_name="Build Production Feature Store Snapshot for Real-Time Scoring",
        inputs={"features": feat_path.name, "model_bundle": bundle_path.name},
        outputs={"feature_store": store_path.name, "feature_store_meta": meta_path.name},
        metrics={
            "unique_products": int(len(prod_latest)),
            "unique_stores": int(len(store_priors)),
            "global_median_price_usd": round(global_median_price, 2),
        },
    )
    return store_path, meta_path


class DecisionService:
    """Thread-safe in-memory scoring, decisioning, and policy simulation service."""

    def __init__(
        self,
        category: str = DEFAULT_CATEGORY,
        processed_dir: Path = PROCESSED_DATA_DIR,
        models_dir: Path = MODELS_DIR,
        reports_dir: Path = REPORTS_DIR,
    ) -> None:
        self.category = category
        self.processed_dir = processed_dir
        self.models_dir = models_dir
        self.reports_dir = reports_dir

        bundle_path = models_dir / f"{category}_risk_model_bundle.joblib"
        if not bundle_path.exists():
            raise FileNotFoundError(f"Model bundle not found: {bundle_path}")

        self.bundle: dict[str, Any] = joblib.load(bundle_path)
        self.feature_columns: list[str] = list(self.bundle["feature_columns"])
        self.gbm_model = self.bundle["gbm_model"]
        self.calibrator = self.bundle.get("calibrator")
        self.best_iteration = self.bundle.get("best_iteration")

        store_path = models_dir / f"{category}_feature_store.parquet"
        meta_path = models_dir / f"{category}_feature_store_meta.json"
        if not store_path.exists() or not meta_path.exists():
            build_feature_store(category=category, processed_dir=processed_dir, models_dir=models_dir)

        self.product_store: pd.DataFrame = pd.read_parquet(store_path).set_index("parent_asin")
        self.store_meta: dict[str, Any] = json.loads(meta_path.read_text(encoding="utf-8"))
        self.cold_defaults: dict[str, float] = self.store_meta["cold_start_defaults"]
        self.cat_medians: dict[str, float] = self.store_meta["category_median_prices"]
        self.store_priors: dict[str, dict[str, float]] = self.store_meta["store_priors"]
        self.global_median_price: float = float(self.store_meta["global_median_price_usd"])

        # Preload compact 2023 blind test decisions for millisecond policy simulation
        dec_path = processed_dir / f"{category}_test_decisions.parquet"
        self.test_decisions: pd.DataFrame | None = pd.read_parquet(dec_path) if dec_path.exists() else None

        # Preload hardening & governance report
        hardening_path = reports_dir / f"{category}_phase2_hardening.json"
        self.hardening_report: dict[str, Any] = (
            json.loads(hardening_path.read_text(encoding="utf-8")) if hardening_path.exists() else {}
        )

    def predict_from_features(self, X: pd.DataFrame) -> np.ndarray:
        """Score exact feature matrix with LightGBM + calibrator (zero training-serving skew)."""
        X_aligned = X[self.feature_columns].to_numpy(dtype=np.float32)
        if hasattr(self.gbm_model, "predict_proba"):
            raw = self.gbm_model.predict_proba(X_aligned)[:, 1]
        elif hasattr(self.gbm_model, "predict"):
            kwargs = {"num_iteration": self.best_iteration} if self.best_iteration is not None else {}
            raw = self.gbm_model.predict(X_aligned, **kwargs)
        else:
            raise TypeError(f"Unsupported gbm_model type: {type(self.gbm_model).__name__}")
        raw_arr = np.asarray(raw, dtype=np.float64).reshape(-1)

        if self.calibrator is None:
            probs = raw_arr
        elif hasattr(self.calibrator, "predict_proba"):
            cal_out = np.asarray(self.calibrator.predict_proba(raw_arr), dtype=np.float64)
            probs = cal_out[:, 1] if cal_out.ndim == 2 else cal_out.reshape(-1)
        elif hasattr(self.calibrator, "predict"):
            probs = np.asarray(self.calibrator.predict(raw_arr), dtype=np.float64).reshape(-1)
        else:
            raise TypeError(f"Unsupported calibrator type: {type(self.calibrator).__name__}")

        if probs.shape != (len(X_aligned),):
            raise ValueError(f"Expected {(len(X_aligned),)} predictions, got {probs.shape}")
        return np.clip(probs, 0.0, 1.0)

    def _build_feature_row(self, order: dict[str, Any]) -> tuple[dict[str, float], dict[str, Any]]:
        parent_asin = order.get("parent_asin")
        lookup_status = "cold_start"
        store_name = order.get("store")
        category_leaf = order.get("category_leaf")

        if parent_asin and parent_asin in self.product_store.index:
            rec = self.product_store.loc[parent_asin]
            if isinstance(rec, pd.DataFrame):
                rec = rec.iloc[-1]
            row = {col: float(rec[col]) for col in self.feature_columns}
            lookup_status = "catalog_match"
            store_name = store_name or (str(rec["store"]) if pd.notna(rec["store"]) else None)
            category_leaf = category_leaf or (
                str(rec["category_leaf"]) if pd.notna(rec["category_leaf"]) else None
            )
        else:
            row = dict(self.cold_defaults)
            if store_name and store_name in self.store_priors:
                for k, v in self.store_priors[store_name].items():
                    if k in row:
                        row[k] = float(v)

        # Apply explicit price override and keep derived price features strictly consistent
        price_override = order.get("price_usd")
        if price_override is not None and float(price_override) > 0:
            p = float(price_override)
            cat_med = self.cat_medians.get(str(category_leaf), self.global_median_price)
            if "price_usd" in row:
                row["price_usd"] = p
            if "price_usd_filled" in row:
                row["price_usd_filled"] = p
            if "log_price_usd" in row:
                row["log_price_usd"] = float(np.log1p(p))
            if "has_valid_price" in row:
                row["has_valid_price"] = 1.0
            if "price_ratio_to_cat_median" in row:
                row["price_ratio_to_cat_median"] = float(p / max(cat_med, 1.0))

        # Apply optional contextual overrides
        if order.get("verified_purchase") is not None and "verified_purchase" in row:
            row["verified_purchase"] = 1.0 if bool(order["verified_purchase"]) else 0.0

        now_utc = datetime.now(timezone.utc)
        if "review_month" in row:
            row["review_month"] = float(order.get("order_month") or now_utc.month)
        if "review_dayofweek" in row:
            row["review_dayofweek"] = float(
                order["order_dayofweek"] if order.get("order_dayofweek") is not None else now_utc.weekday()
            )

        # Allow advanced callers to override specific risk features for what-if testing
        feature_overrides = order.get("feature_overrides") or {}
        for k, v in feature_overrides.items():
            if k in row and v is not None:
                row[k] = float(v)

        effective_price = float(row.get("price_usd_filled", self.global_median_price))
        meta = {
            "parent_asin": parent_asin,
            "lookup_status": lookup_status,
            "store": store_name or "Unknown",
            "category_leaf": category_leaf or self.category,
            "effective_price_usd": round(effective_price, 2),
            "prior_product_reviews": int(round(row.get("prior_product_reviews", 0.0))),
            "prod_prior_neg_rate": round(float(row.get("prod_prior_neg_rate", 0.0)), 4),
            "prod_90d_neg_rate": round(float(row.get("prod_90d_neg_rate", 0.0)), 4),
        }
        return row, meta

    @staticmethod
    def _explain_decision(
        action: str,
        p_risk: float,
        price: float,
        ev_approve: float,
        ev_mitigate: float,
        ev_block: float,
        meta: dict[str, Any],
        cfg: OperationalPolicyConfig,
    ) -> tuple[str, list[str]]:
        drivers: list[str] = []
        if meta["lookup_status"] == "cold_start":
            drivers.append("Cold-start product (0 prior reviews; using store/category priors)")
        elif meta["prod_prior_neg_rate"] >= 0.30:
            drivers.append(f"Elevated historical defect rate ({meta['prod_prior_neg_rate']*100:.1f}%)")
        elif meta["prod_prior_neg_rate"] <= 0.12 and meta["prior_product_reviews"] >= 10:
            drivers.append(f"Strong historical quality ({meta['prod_prior_neg_rate']*100:.1f}% defect rate)")

        if meta["prod_90d_neg_rate"] - meta["prod_prior_neg_rate"] >= 0.08:
            drivers.append("Recent 90-day quality deterioration detected")
        if price >= 150.0:
            drivers.append(f"High-ticket exposure (${price:.2f}) amplifies return cost")
        elif price < 25.0:
            drivers.append(f"Low-ticket item (${price:.2f}) makes fixed return cost + QA dominant")

        if action == "APPROVE":
            reason = (
                f"Expected profit of standard fulfillment (${ev_approve:.2f}) exceeds "
                f"QA mitigation (${ev_mitigate:.2f}) and blocking (${ev_block:.2f})."
            )
        elif action == "MITIGATE":
            qa_c = cfg.mitigation_fixed_cost + cfg.mitigation_pct_cost * price
            reason = (
                f"Pre-shipment QA/packaging (${qa_c:.2f}) cuts defect risk by "
                f"{cfg.mitigation_effectiveness*100:.0f}% and lifts EV to ${ev_mitigate:.2f} "
                f"(vs ${ev_approve:.2f} Approve / ${ev_block:.2f} Block)."
            )
        else:
            reason = (
                f"Defect risk ({p_risk*100:.1f}%) makes both standard fulfillment (${ev_approve:.2f}) "
                f"and QA (${ev_mitigate:.2f}) worse than blocking (${ev_block:.2f})."
            )
        return reason, drivers

    def decide_single(
        self,
        order: dict[str, Any],
        policy_cfg: OperationalPolicyConfig | None = None,
        allow_mitigate: bool = True,
    ) -> dict[str, Any]:
        cfg = policy_cfg or OperationalPolicyConfig()
        row, meta = self._build_feature_row(order)
        X = pd.DataFrame([row], columns=self.feature_columns)
        p_risk = float(self.predict_from_features(X)[0])
        price = float(meta["effective_price_usd"])

        eng = ConstrainedDecisionEngine(cfg)
        ev_app_a, ev_mit_a, ev_blk_a = eng.expected_values(np.array([p_risk]), np.array([price]))
        ev_app, ev_mit, ev_blk = float(ev_app_a[0]), float(ev_mit_a[0]), float(ev_blk_a[0])

        if allow_mitigate and cfg.max_mitigate_rate > 0.0:
            best_idx = int(np.argmax([ev_app, ev_mit, ev_blk]))
            action = ("APPROVE", "MITIGATE", "BLOCK")[best_idx]
        else:
            action = "APPROVE" if ev_app >= ev_blk else "BLOCK"

        gain = cfg.margin_rate * price
        loss = cfg.return_loss_rate * price + cfg.fixed_return_cost
        churn = cfg.false_block_penalty_rate * price
        # Break-even p where EV_APPROVE == EV_BLOCK: (1-p)*(gain + churn) = p*loss
        p_breakeven = (gain + churn) / max(gain + churn + loss, 1e-9)
        qa_cost = float(eng.qa_cost(np.array([price]))[0])
        marginal_qa_ev = ev_mit - max(ev_app, ev_blk)

        reason, drivers = self._explain_decision(
            action, p_risk, price, ev_app, ev_mit, ev_blk, meta, cfg
        )

        return {
            "action": action,
            "pred_risk_prob": round(p_risk, 4),
            "breakeven_block_prob": round(float(p_breakeven), 4),
            "expected_values_usd": {
                "approve": round(ev_app, 2),
                "mitigate": round(ev_mit, 2),
                "block": round(ev_blk, 2),
            },
            "qa_cost_usd": round(qa_cost, 2),
            "marginal_qa_ev_usd": round(marginal_qa_ev, 2),
            "decision_reason": reason,
            "risk_drivers": drivers,
            "product_context": meta,
            "policy_used": asdict(cfg),
        }

    def decide_batch(
        self,
        orders: list[dict[str, Any]],
        policy_cfg: OperationalPolicyConfig | None = None,
    ) -> dict[str, Any]:
        cfg = policy_cfg or OperationalPolicyConfig()
        if not orders:
            return {"decisions": [], "summary": {"total_orders": 0}}

        rows: list[dict[str, float]] = []
        metas: list[dict[str, Any]] = []
        for order in orders:
            r, m = self._build_feature_row(order)
            rows.append(r)
            metas.append(m)

        X = pd.DataFrame(rows, columns=self.feature_columns)
        p_risk = self.predict_from_features(X)
        prices = np.array([m["effective_price_usd"] for m in metas], dtype=np.float64)

        eng = ConstrainedDecisionEngine(cfg)
        ev_app, ev_mit, ev_blk = eng.expected_values(p_risk, prices)
        actions = eng.decide_3tier_constrained(p_risk, prices, max_mitigate_rate=cfg.max_mitigate_rate)
        qa_costs = eng.qa_cost(prices)

        chosen_ev = np.where(actions == "APPROVE", ev_app, np.where(actions == "MITIGATE", ev_mit, ev_blk))
        decisions: list[dict[str, Any]] = []
        for i in range(len(orders)):
            act = str(actions[i])
            reason, drivers = self._explain_decision(
                act,
                float(p_risk[i]),
                float(prices[i]),
                float(ev_app[i]),
                float(ev_mit[i]),
                float(ev_blk[i]),
                metas[i],
                cfg,
            )
            decisions.append(
                {
                    "order_index": i,
                    "action": act,
                    "pred_risk_prob": round(float(p_risk[i]), 4),
                    "expected_values_usd": {
                        "approve": round(float(ev_app[i]), 2),
                        "mitigate": round(float(ev_mit[i]), 2),
                        "block": round(float(ev_blk[i]), 2),
                    },
                    "qa_cost_usd": round(float(qa_costs[i]), 2),
                    "decision_reason": reason,
                    "risk_drivers": drivers,
                    "product_context": metas[i],
                }
            )

        non_blk = actions != "BLOCK"
        total_gmv = float(np.sum(prices))
        kept_gmv = float(np.sum(prices[non_blk]))
        summary = {
            "total_orders": len(orders),
            "approve_count": int(np.sum(actions == "APPROVE")),
            "mitigate_count": int(np.sum(actions == "MITIGATE")),
            "block_count": int(np.sum(actions == "BLOCK")),
            "mitigate_rate_pct": round(float(np.mean(actions == "MITIGATE") * 100.0), 2),
            "total_expected_profit_usd": round(float(np.sum(chosen_ev)), 2),
            "approve_all_expected_profit_usd": round(float(np.sum(ev_app)), 2),
            "expected_lift_vs_approve_all_usd": round(float(np.sum(chosen_ev - ev_app)), 2),
            "gmv_retained_pct": round(kept_gmv / max(total_gmv, 1e-9) * 100.0, 2),
            "policy_used": asdict(cfg),
        }
        return {"decisions": decisions, "summary": summary}

    def simulate_policy(
        self,
        policy_cfg: OperationalPolicyConfig | None = None,
        include_frontier: bool = True,
    ) -> dict[str, Any]:
        """Run exact vectorized backtest on all 123,208 blind 2023 test orders."""
        if self.test_decisions is None:
            raise FileNotFoundError("2023 test decisions parquet not found.")
        cfg = policy_cfg or OperationalPolicyConfig()
        df = self.test_decisions
        p_risk = df["pred_risk_prob"].to_numpy(dtype=np.float64)
        y_true = df["target_negative"].to_numpy(dtype=np.int32)
        price = df["price_usd_filled"].to_numpy(dtype=np.float64)

        eng = ConstrainedDecisionEngine(cfg)
        acts_all = np.full(len(y_true), "APPROVE", dtype=object)
        acts_2tier = eng.decide_2tier(p_risk, price)
        acts_3tier = eng.decide_3tier_constrained(p_risk, price, max_mitigate_rate=cfg.max_mitigate_rate)

        prof_all = eng.realized_profit(acts_all, y_true, price)
        prof_2tier = eng.realized_profit(acts_2tier, y_true, price)
        prof_3tier = eng.realized_profit(acts_3tier, y_true, price)

        total_gmv = float(np.sum(price))
        non_blk = acts_3tier != "BLOCK"
        good_mask = y_true == 0

        summary = {
            "orders_evaluated": int(len(y_true)),
            "total_gmv_usd": round(total_gmv, 2),
            "approve_all_profit_usd": round(float(np.sum(prof_all)), 2),
            "ev2_net_profit_usd": round(float(np.sum(prof_2tier)), 2),
            "ev2_lift_usd": round(float(np.sum(prof_2tier - prof_all)), 2),
            "ev3_net_profit_usd": round(float(np.sum(prof_3tier)), 2),
            "ev3_lift_usd": round(float(np.sum(prof_3tier - prof_all)), 2),
            "approve_pct": round(float(np.mean(acts_3tier == "APPROVE") * 100.0), 2),
            "mitigate_pct": round(float(np.mean(acts_3tier == "MITIGATE") * 100.0), 2),
            "block_pct": round(float(np.mean(acts_3tier == "BLOCK") * 100.0), 2),
            "false_block_rate_pct": round(float(np.mean(acts_3tier[good_mask] == "BLOCK") * 100.0), 2),
            "gmv_retained_pct": round(float(np.sum(price[non_blk]) / total_gmv * 100.0), 2),
            "baseline_defect_rate_pct": round(float(np.mean(y_true) * 100.0), 2),
            "fulfilled_defect_rate_pct": round(
                float(np.mean(y_true[non_blk]) * 100.0) if np.any(non_blk) else 0.0, 2
            ),
        }

        price_tiers = build_hardened_price_tiers(df, acts_3tier, prof_3tier, prof_all)
        frontier = build_capacity_frontier(p_risk, y_true, price, cfg) if include_frontier else []

        return {
            "category": self.category,
            "policy_used": asdict(cfg),
            "summary": summary,
            "price_tier_breakdown": price_tiers,
            "qa_capacity_frontier": frontier,
        }

    def sample_catalog_products(self, limit: int = 8) -> list[dict[str, Any]]:
        """Return diverse real catalog products across risk & price profiles for quick testing."""
        df = self.product_store.reset_index()
        warm = df[df["prior_product_reviews"] >= 20].copy()
        if warm.empty:
            warm = df.copy()

        picks = [
            ("Low-Risk Accessory", warm[(warm["price_usd_filled"] < 30) & (warm["prod_prior_neg_rate"] < 0.12)]),
            ("High-Risk Budget Part", warm[(warm["price_usd_filled"] < 30) & (warm["prod_prior_neg_rate"] > 0.35)]),
            ("Mid-Ticket Moderate Risk", warm[(warm["price_usd_filled"].between(60, 140)) & (warm["prod_prior_neg_rate"].between(0.18, 0.32))]),
            ("High-Ticket QA Candidate", warm[(warm["price_usd_filled"] >= 200) & (warm["prod_prior_neg_rate"].between(0.15, 0.35))]),
            ("High-Ticket High Risk", warm[(warm["price_usd_filled"] >= 200) & (warm["prod_prior_neg_rate"] > 0.40)]),
            ("High-Ticket Low Risk", warm[(warm["price_usd_filled"] >= 200) & (warm["prod_prior_neg_rate"] < 0.10)]),
        ]

        out: list[dict[str, Any]] = []
        seen: set[str] = set()
        for label, sub in picks:
            if sub.empty:
                continue
            row = sub.sort_values("prior_product_reviews", ascending=False).iloc[0]
            asin = str(row["parent_asin"])
            if asin in seen:
                continue
            seen.add(asin)
            out.append(
                {
                    "profile_label": label,
                    "parent_asin": asin,
                    "store": str(row["store"]) if pd.notna(row["store"]) else "Unknown",
                    "category_leaf": str(row["category_leaf"]) if pd.notna(row["category_leaf"]) else self.category,
                    "price_usd": round(float(row["price_usd_filled"]), 2),
                    "prior_product_reviews": int(row["prior_product_reviews"]),
                    "prod_prior_neg_rate": round(float(row["prod_prior_neg_rate"]), 4),
                }
            )
            if len(out) >= limit:
                break
        return out


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build Phase 3 feature store snapshot.")
    parser.add_argument("--category", default=DEFAULT_CATEGORY)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    store_path, meta_path = build_feature_store(category=args.category)
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    print(f"[OK] Feature store saved to {store_path}")
    print(f"     Products={meta['unique_products']:,} | Stores={meta['unique_stores']:,} | Median Price=${meta['global_median_price_usd']:.2f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())