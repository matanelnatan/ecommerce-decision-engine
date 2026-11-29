"""Step 3.2: Executive Decision Simulator (Streamlit + Plotly) powered by DecisionService."""

from __future__ import annotations

import json
import sys
from pathlib import Path
_ROOT = str(Path(__file__).resolve().parents[2])
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)
from typing import Any

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.phase2.operational_constraints import OperationalPolicyConfig
from src.phase3.scoring_service import (
    DEFAULT_CATEGORY,
    MODELS_DIR,
    REPORTS_DIR,
    DecisionService,
)


@st.cache_resource(show_spinner="Loading calibrated risk model & 94K-product feature store...")
def get_service(category: str = DEFAULT_CATEGORY) -> DecisionService:
    return DecisionService(category=category)


@st.cache_data(show_spinner="Running 2023 blind policy simulation...")
def run_cached_simulation(
    category: str,
    margin_rate: float,
    return_loss_rate: float,
    fixed_return_cost: float,
    mitigation_fixed_cost: float,
    mitigation_pct_cost: float,
    mitigation_effectiveness: float,
    false_block_penalty_rate: float,
    max_mitigate_rate: float,
) -> dict[str, Any]:
    cfg = OperationalPolicyConfig(
        margin_rate=margin_rate,
        return_loss_rate=return_loss_rate,
        fixed_return_cost=fixed_return_cost,
        mitigation_fixed_cost=mitigation_fixed_cost,
        mitigation_pct_cost=mitigation_pct_cost,
        mitigation_effectiveness=mitigation_effectiveness,
        false_block_penalty_rate=false_block_penalty_rate,
        max_mitigate_rate=max_mitigate_rate,
    )
    return get_service(category).simulate_policy(policy_cfg=cfg, include_frontier=True)


def load_static_reports(category: str = DEFAULT_CATEGORY) -> dict[str, Any]:
    metrics_path = MODELS_DIR / f"{category}_risk_metrics.json"
    diag_path = REPORTS_DIR / f"{category}_phase2_diagnostics.json"
    return {
        "risk_metrics": json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.exists() else {},
        "diagnostics": json.loads(diag_path.read_text(encoding="utf-8")) if diag_path.exists() else {},
    }


def build_frontier_figure(frontier_rows: list[dict[str, Any]], active_cap_pct: float) -> go.Figure:
    df = pd.DataFrame(frontier_rows)
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=df["mitigate_pct"],
            y=df["lift_vs_approve_all_usd"],
            mode="lines+markers+text",
            name="Net Profit Lift ($)",
            text=[f"+${v:,.0f}" for v in df["lift_vs_approve_all_usd"]],
            textposition="top center",
            line=dict(color="#1f77b4", width=3),
            marker=dict(size=9),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=df["mitigate_pct"],
            y=df["gmv_retained_pct"],
            mode="lines+markers",
            name="GMV Retained (%)",
            yaxis="y2",
            line=dict(color="#2ca02c", width=2, dash="dot"),
            marker=dict(size=7),
        )
    )
    fig.add_vline(
        x=active_cap_pct,
        line_dash="dash",
        line_color="#d62728",
        annotation_text=f"Active QA Cap ({active_cap_pct:.0f}%)",
        annotation_position="bottom right",
    )
    fig.update_layout(
        title="Warehouse QA Capacity Frontier (2023 Blind Test — 123,208 Orders)",
        xaxis_title="Effective Orders Routed to Pre-Shipment QA (%)",
        yaxis=dict(title="Net Profit Lift vs. Approve-All ($)", tickprefix="$", separatethousands=True),
        yaxis2=dict(title="GMV Retained (%)", overlaying="y", side="right", range=[50, 100]),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0),
        height=420,
        margin=dict(l=40, r=40, t=60, b=40),
    )
    return fig


def build_price_tier_action_figure(tier_rows: list[dict[str, Any]]) -> go.Figure:
    df = pd.DataFrame(tier_rows)
    melted = df.melt(
        id_vars=["price_tier", "orders", "hardened_lift_usd"],
        value_vars=["approve_pct", "mitigate_pct", "block_pct"],
        var_name="Action",
        value_name="Share (%)",
    )
    label_map = {
        "approve_pct": "APPROVE",
        "mitigate_pct": "MITIGATE (QA)",
        "block_pct": "BLOCK",
    }
    melted["Action"] = melted["Action"].map(label_map)
    fig = px.bar(
        melted,
        x="price_tier",
        y="Share (%)",
        color="Action",
        barmode="stack",
        text_auto=".0f",
        color_discrete_map={
            "APPROVE": "#2ca02c",
            "MITIGATE (QA)": "#ff7f0e",
            "BLOCK": "#d62728",
        },
        title="Action Allocation Across Order Price Tiers (%)",
    )
    fig.update_layout(
        xaxis_title="Order Price Tier",
        yaxis_title="Share of Orders (%)",
        height=390,
        margin=dict(l=40, r=20, t=60, b=40),
    )
    return fig


def build_single_order_ev_figure(decision: dict[str, Any]) -> go.Figure:
    evs = decision["expected_values_usd"]
    df = pd.DataFrame(
        {
            "Action": ["APPROVE", "MITIGATE (QA)", "BLOCK"],
            "Expected Value ($)": [evs["approve"], evs["mitigate"], evs["block"]],
        }
    )
    colors = [
        "#2ca02c" if act == decision["action"] else "#8c969e"
        for act in ("APPROVE", "MITIGATE", "BLOCK")
    ]
    fig = go.Figure(
        data=[
            go.Bar(
                x=df["Action"],
                y=df["Expected Value ($)"],
                marker_color=colors,
                text=[f"${v:,.2f}" for v in df["Expected Value ($)"]],
                textposition="outside",
            )
        ]
    )
    fig.update_layout(
        title=f"Expected Net Profit by Fulfillment Action (Selected: {decision['action']})",
        yaxis_title="Expected Net Profit ($)",
        yaxis=dict(tickprefix="$"),
        height=340,
        margin=dict(l=30, r=20, t=55, b=30),
    )
    return fig


def render_dashboard() -> None:
    st.set_page_config(
        page_title="E-Commerce Risk & Profit Decision Engine",
        page_icon="🛡️",
        layout="wide",
    )

    st.title("🛡️ Risk-Adjusted E-Commerce Fulfillment Decision Engine")
    st.caption(
        "Causal Point-in-Time ML + Calibrated Probabilities + Unit-Economics Expected Value Optimization "
        "(2.1M Amazon Appliances Reviews | Blind 2023 Backtest)"
    )

    svc = get_service(DEFAULT_CATEGORY)
    static_reports = load_static_reports(DEFAULT_CATEGORY)

    # Sidebar: Interactive Unit Economics & Operational Policy Controls
    st.sidebar.header("⚙️ Unit Economics & Ops Policy")
    defaults = OperationalPolicyConfig()
    margin_pct = st.sidebar.slider("Gross Margin (%)", 10, 60, int(round(defaults.margin_rate * 100)), step=1)
    return_loss_pct = st.sidebar.slider("Return Value Loss (% of Price)", 15, 90, int(round(defaults.return_loss_rate * 100)), step=5)
    fixed_return_cost = st.sidebar.slider("Fixed Reverse-Logistics Cost ($)", 0.0, 25.0, float(defaults.fixed_return_cost), step=0.5)
    st.sidebar.divider()
    mit_fixed = st.sidebar.slider("QA Base Fixed Cost ($)", 0.0, 15.0, float(defaults.mitigation_fixed_cost), step=0.5)
    mit_pct = st.sidebar.slider("QA Variable Cost (% of Price)", 0.0, 10.0, round(defaults.mitigation_pct_cost * 100.0, 2), step=0.5)
    mit_eff = st.sidebar.slider("QA Defect Reduction Effectiveness (%)", 10, 75, int(round(defaults.mitigation_effectiveness * 100)), step=5)
    st.sidebar.divider()
    churn_pen_pct = st.sidebar.slider("False-Block Churn Penalty (% of Price)", 0, 25, int(round(defaults.false_block_penalty_rate * 100)), step=1)
    qa_cap_pct = st.sidebar.slider("Warehouse QA Capacity Cap (% of Orders)", 0, 50, int(round(defaults.max_mitigate_rate * 100)), step=1)

    cfg = OperationalPolicyConfig(
        margin_rate=margin_pct / 100.0,
        return_loss_rate=return_loss_pct / 100.0,
        fixed_return_cost=float(fixed_return_cost),
        mitigation_fixed_cost=float(mit_fixed),
        mitigation_pct_cost=mit_pct / 100.0,
        mitigation_effectiveness=mit_eff / 100.0,
        false_block_penalty_rate=churn_pen_pct / 100.0,
        max_mitigate_rate=qa_cap_pct / 100.0,
    )

    sim = run_cached_simulation(
        DEFAULT_CATEGORY,
        cfg.margin_rate,
        cfg.return_loss_rate,
        cfg.fixed_return_cost,
        cfg.mitigation_fixed_cost,
        cfg.mitigation_pct_cost,
        cfg.mitigation_effectiveness,
        cfg.false_block_penalty_rate,
        cfg.max_mitigate_rate,
    )
    s = sim["summary"]

    # Top KPI Strip
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric(
        "Approve-All Baseline Profit",
        f"${s['approve_all_profit_usd']:,.0f}",
        f"{s['orders_evaluated']:,} orders",
    )
    c2.metric(
        "EV 2-Tier Net Profit",
        f"${s['ev2_net_profit_usd']:,.0f}",
        f"+${s['ev2_lift_usd']:,.0f} vs Baseline",
    )
    c3.metric(
        f"EV 3-Tier ({qa_cap_pct}% QA Cap)",
        f"${s['ev3_net_profit_usd']:,.0f}",
        f"+${s['ev3_lift_usd']:,.0f} vs Baseline",
    )
    c4.metric(
        "GMV Retained",
        f"{s['gmv_retained_pct']:.1f}%",
        f"A:{s['approve_pct']:.0f}% | M:{s['mitigate_pct']:.0f}% | B:{s['block_pct']:.0f}%",
    )
    c5.metric(
        "Fulfilled Defect Rate",
        f"{s['fulfilled_defect_rate_pct']:.2f}%",
        f"{s['fulfilled_defect_rate_pct'] - s['baseline_defect_rate_pct']:+.2f}pp vs Baseline",
        delta_color="inverse",
    )

    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "📊 Portfolio Policy & Capacity Frontier",
            "🔍 Real-Time Order Decision Inspector",
            "🏷️ Brand Governance & Audits",
            "🧠 Model Calibration & Feature Gain",
        ]
    )

    # TAB 1: Portfolio Policy Simulation
    with tab1:
        col_left, col_right = st.columns([1.35, 1.0])
        with col_left:
            st.plotly_chart(
                build_frontier_figure(sim["qa_capacity_frontier"], float(qa_cap_pct)),
                use_container_width=True,
            )
        with col_right:
            st.plotly_chart(
                build_price_tier_action_figure(sim["price_tier_breakdown"]),
                use_container_width=True,
            )

        st.subheader("Breakdown by Order Price Tier")
        tier_df = pd.DataFrame(sim["price_tier_breakdown"])
        st.dataframe(tier_df, use_container_width=True, hide_index=True)

    # TAB 2: Real-Time Order Scoring & EV Decision
    with tab2:
        st.subheader("Score a Single Order (Warm-Start Catalog Lookup or Cold-Start)")
        samples = svc.sample_catalog_products(limit=6)
        sample_labels = ["Custom / Cold-Start Order"] + [
            f"{item['profile_label']} — {item['parent_asin']} (${item['price_usd']:.2f}, prior defect {item['prod_prior_neg_rate']*100:.1f}%)"
            for item in samples
        ]
        choice = st.selectbox("Quick-Load Catalog Profile", sample_labels)

        if choice == "Custom / Cold-Start Order":
            default_asin = ""
            default_price = 180.0
            default_store = "Unknown"
            default_prior_neg = 0.22
        else:
            idx = sample_labels.index(choice) - 1
            picked = samples[idx]
            default_asin = picked["parent_asin"]
            default_price = float(picked["price_usd"])
            default_store = picked["store"]
            default_prior_neg = float(picked["prod_prior_neg_rate"])

        in1, in2, in3, in4 = st.columns(4)
        asin_in = in1.text_input("Parent ASIN (blank = Cold-Start)", value=default_asin)
        price_in = in2.number_input("Order Price ($ USD)", min_value=1.0, max_value=5000.0, value=default_price, step=5.0)
        store_in = in3.text_input("Brand / Store", value=default_store)
        override_risk = in4.checkbox("Override Historical Defect Rate (What-If)", value=False)

        overrides: dict[str, float] | None = None
        if override_risk:
            sim_neg = st.slider("Simulated Historical Defect Rate", 0.01, 0.85, float(default_prior_neg), step=0.01)
            overrides = {
                "prod_prior_neg_rate": sim_neg,
                "prod_90d_neg_rate": sim_neg,
                "prod_365d_neg_rate": sim_neg,
            }

        order_payload = {
            "parent_asin": asin_in.strip() or None,
            "price_usd": float(price_in),
            "store": store_in.strip() or None,
            "verified_purchase": True,
            "feature_overrides": overrides,
        }
        decision = svc.decide_single(order=order_payload, policy_cfg=cfg, allow_mitigate=True)

        res_left, res_right = st.columns([1.0, 1.15])
        with res_left:
            act = decision["action"]
            badge = {"APPROVE": "✅ APPROVE", "MITIGATE": "🛠️ MITIGATE (Pre-Shipment QA)", "BLOCK": "🛑 BLOCK"}[act]
            st.markdown(f"### Recommended Action: **{badge}**")
            m1, m2, m3 = st.columns(3)
            m1.metric("Calibrated Defect Risk", f"{decision['pred_risk_prob']*100:.1f}%")
            m2.metric("Break-Even Block Risk", f"{decision['breakeven_block_prob']*100:.1f}%")
            m3.metric("Scaled QA Cost", f"${decision['qa_cost_usd']:.2f}")

            st.info(decision["decision_reason"])
            if decision["risk_drivers"]:
                st.markdown("**Key Risk & Economic Drivers:**")
                for drv in decision["risk_drivers"]:
                    st.markdown(f"- {drv}")

            with st.expander("Product Context & Feature Snapshot"):
                st.json(decision["product_context"])

        with res_right:
            st.plotly_chart(build_single_order_ev_figure(decision), use_container_width=True)

    # TAB 3: Brand Governance & Hardening Audits
    with tab3:
        hard = svc.hardening_report
        if not hard:
            st.warning("Hardening report not found. Run `python -m src.phase2.operational_constraints`.")
        else:
            gov = hard.get("brand_governance", {})
            st.subheader(
                f"Brand Governance (Category Baseline Defect Rate: {gov.get('category_baseline_defect_rate_pct', 21.46):.2f}%)"
            )
            g1, g2 = st.columns(2)
            with g1:
                st.markdown("**High Defect-Rate Brands (>= +5pp above category avg)**")
                st.dataframe(pd.DataFrame(gov.get("high_defect_rate_brands", [])), use_container_width=True, hide_index=True)
            with g2:
                st.markdown("**High Dollar-Exposure Brands (Ranked by EV2 Dollars Saved)**")
                st.dataframe(pd.DataFrame(gov.get("high_dollar_exposure_brands", [])), use_container_width=True, hide_index=True)

            st.divider()
            a1, a2 = st.columns(2)
            with a1:
                st.markdown("**Price Observability Audit (Observed vs. Imputed)**")
                obs_df = pd.DataFrame.from_dict(hard.get("price_observability_audit", {}), orient="index").reset_index()
                st.dataframe(obs_df, use_container_width=True, hide_index=True)
            with a2:
                st.markdown("**Cold-Start vs. Warm-Start Audit**")
                cs_df = pd.DataFrame.from_dict(hard.get("cold_start_vs_warm_start_audit", {}), orient="index").reset_index()
                st.dataframe(cs_df, use_container_width=True, hide_index=True)

    # TAB 4: Model Calibration & Feature Importance
    with tab4:
        rm = static_reports.get("risk_metrics", {})
        if rm:
            st.subheader("Blind Test Set (2023) Model Benchmark")
            bench_df = pd.DataFrame.from_dict(
                rm.get("benchmark", {}).get("test_2023_blind", {}), orient="index"
            ).reset_index().rename(columns={"index": "Model"})
            st.dataframe(bench_df, use_container_width=True, hide_index=True)

            top_feats = pd.DataFrame(rm.get("top_features_by_gain", []))
            if not top_feats.empty:
                fig_imp = px.bar(
                    top_feats.sort_values("gain_share_pct", ascending=True),
                    x="gain_share_pct",
                    y="feature",
                    orientation="h",
                    title="Top Causal Point-in-Time Features by LightGBM Gain (%)",
                    text_auto=".2f",
                )
                fig_imp.update_layout(height=420, xaxis_title="Gain Share (%)", yaxis_title="")
                st.plotly_chart(fig_imp, use_container_width=True)


if __name__ == "__main__":
    render_dashboard()