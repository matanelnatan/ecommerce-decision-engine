"""Step 3.1: FastAPI Real-Time E-Commerce Risk & Profit Decision Service."""

from __future__ import annotations

import os
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, HTTPException, Query, Request
from pydantic import BaseModel, Field

from src.phase2.operational_constraints import OperationalPolicyConfig
from src.phase3.scoring_service import DEFAULT_CATEGORY, DecisionService


_DEFAULT_POLICY = OperationalPolicyConfig()


class PolicyParams(BaseModel):
    margin_rate: float = Field(default=_DEFAULT_POLICY.margin_rate, ge=0.05, le=0.80)
    return_loss_rate: float = Field(default=_DEFAULT_POLICY.return_loss_rate, ge=0.05, le=1.50)
    fixed_return_cost: float = Field(default=_DEFAULT_POLICY.fixed_return_cost, ge=0.0, le=100.0)
    mitigation_fixed_cost: float = Field(default=_DEFAULT_POLICY.mitigation_fixed_cost, ge=0.0, le=100.0)
    mitigation_pct_cost: float = Field(default=_DEFAULT_POLICY.mitigation_pct_cost, ge=0.0, le=0.25)
    mitigation_effectiveness: float = Field(default=_DEFAULT_POLICY.mitigation_effectiveness, ge=0.0, le=0.95)
    false_block_penalty_rate: float = Field(default=_DEFAULT_POLICY.false_block_penalty_rate, ge=0.0, le=0.50)
    max_mitigate_rate: float = Field(default=_DEFAULT_POLICY.max_mitigate_rate, ge=0.0, le=1.0)

    def to_config(self) -> OperationalPolicyConfig:
        return OperationalPolicyConfig(**self.model_dump())


class OrderInput(BaseModel):
    parent_asin: str | None = Field(default=None, description="Amazon parent_asin for catalog lookup; omit for cold-start.")
    price_usd: float | None = Field(default=None, gt=0.0, description="Order item price in USD (overrides catalog price).")
    store: str | None = Field(default=None, description="Brand/store name (used for cold-start prior lookup).")
    category_leaf: str | None = Field(default=None)
    verified_purchase: bool = Field(default=True)
    order_month: int | None = Field(default=None, ge=1, le=12)
    order_dayofweek: int | None = Field(default=None, ge=0, le=6)
    feature_overrides: dict[str, float] | None = Field(
        default=None,
        description="Optional manual feature overrides for what-if stress testing.",
    )


class SingleDecisionRequest(BaseModel):
    order: OrderInput
    policy: PolicyParams | None = None
    allow_mitigate: bool = Field(default=True)


class BatchDecisionRequest(BaseModel):
    orders: list[OrderInput] = Field(..., min_length=1, max_length=5000)
    policy: PolicyParams | None = None


class SimulationRequest(BaseModel):
    policy: PolicyParams = Field(default_factory=PolicyParams)
    include_frontier: bool = Field(default=True)


def create_app(category: str | None = None) -> FastAPI:
    cat = category or os.getenv("AMAZON_CATEGORY", DEFAULT_CATEGORY)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.service = DecisionService(category=cat)
        yield

    app = FastAPI(
        title="E-Commerce Risk & Profit Decision Engine API",
        description=(
            "Real-time calibrated defect-risk scoring, price-aware Expected Value (EV) "
            "fulfillment decisions (APPROVE / MITIGATE / BLOCK), QA capacity allocation, "
            "and 2023 blind backtest simulation."
        ),
        version="3.1.0",
        lifespan=lifespan,
    )

    def _svc(request: Request) -> DecisionService:
        svc: DecisionService | None = getattr(request.app.state, "service", None)
        if svc is None:
            raise HTTPException(status_code=503, detail="DecisionService not initialized.")
        return svc

    @app.get("/health")
    def health(request: Request) -> dict[str, Any]:
        svc = _svc(request)
        return {
            "status": "ok",
            "category": svc.category,
            "model_features": len(svc.feature_columns),
            "catalog_products": int(len(svc.product_store)),
            "test_orders_loaded": int(len(svc.test_decisions)) if svc.test_decisions is not None else 0,
        }

    @app.get("/v1/catalog/sample")
    def catalog_sample(request: Request, limit: int = Query(default=6, ge=1, le=50)) -> dict[str, Any]:
        svc = _svc(request)
        return {"category": svc.category, "samples": svc.sample_catalog_products(limit=limit)}

    @app.post("/v1/decide")
    def decide_order(payload: SingleDecisionRequest, request: Request) -> dict[str, Any]:
        svc = _svc(request)
        cfg = payload.policy.to_config() if payload.policy else None
        return svc.decide_single(
            order=payload.order.model_dump(),
            policy_cfg=cfg,
            allow_mitigate=payload.allow_mitigate,
        )

    @app.post("/v1/decide/batch")
    def decide_batch(payload: BatchDecisionRequest, request: Request) -> dict[str, Any]:
        svc = _svc(request)
        cfg = payload.policy.to_config() if payload.policy else None
        return svc.decide_batch(
            orders=[o.model_dump() for o in payload.orders],
            policy_cfg=cfg,
        )

    @app.post("/v1/simulate")
    def simulate(payload: SimulationRequest, request: Request) -> dict[str, Any]:
        svc = _svc(request)
        return svc.simulate_policy(
            policy_cfg=payload.policy.to_config(),
            include_frontier=payload.include_frontier,
        )

    @app.get("/v1/governance/brands")
    def brand_governance(request: Request) -> dict[str, Any]:
        svc = _svc(request)
        if not svc.hardening_report:
            raise HTTPException(status_code=404, detail="Hardening report not found.")
        return {
            "category": svc.category,
            "brand_governance": svc.hardening_report.get("brand_governance", {}),
            "price_observability_audit": svc.hardening_report.get("price_observability_audit", {}),
            "cold_start_vs_warm_start_audit": svc.hardening_report.get("cold_start_vs_warm_start_audit", {}),
        }

    return app


app = create_app()