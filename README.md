# Risk-Adjusted E-Commerce Fulfillment Decision Engine

An end-to-end, leakage-free Machine Learning & Unit-Economics Decision System built on 2.1M+ Amazon Appliances reviews (2000-2023).
Predicts calibrated post-purchase defect risk and selects the EV-optimal fulfillment action (`APPROVE`, `MITIGATE`, or `BLOCK`) under warehouse QA capacity and customer churn constraints.

## Interactive Dashboard & Real-Time Decision Inspector

| Portfolio Policy & QA Capacity Frontier (2023 Blind Test) | Real-Time Counterfactual Order Inspector (`ASIN B09VTZ54J7`) |
| :---: | :---: |
| ![Portfolio Policy & Capacity Frontier](docs/images/dashboard_frontier.png) | ![Real-Time Order Decision Inspector](docs/images/dashboard_inspector.png) |

### Live Interactive Walkthrough (32s)
https://github.com/user-attachments/assets/b6b18174-d895-45a5-9110-59ad9ec359d2

## Key Results (2023 Blind Test - 123,208 Orders | $8.57M GMV)

| Policy | Net Profit ($) | Lift vs. Approve-All | GMV Retained | Fulfilled Defect Rate |
| :--- | ---: | ---: | ---: | ---: |
| **Approve-All (Status Quo)** | $168,866 | $0 | 100.0% | 21.46% |
| **Heuristic Prior Cutoff** | $570,172 | +$401,307 | 66.4% | 16.28% |
| **Flat ML Probability Cutoff** | $643,528 | +$474,663 | 66.9% | 16.48% |
| **EV-Optimal 2-Tier (No Churn Penalty)** | **$659,280** | **+$490,415** *(95% CI: +$447K..+$533K)* | 66.8% | **14.85%** |
| **Hardened EV 3-Tier (10% QA Cap + Churn)** | **$789,059** | **+$620,194** *(95.6% of uncapped max)* | **79.7%** | 16.42% |

> *Note: Under the hardened 5% false-block churn penalty shown in the dashboard and showcase deck, 2-Tier EV net profit is **$595,020** (+$426,154 lift).*

## Highlights
- **Strict Point-in-Time Causality:** 37 causal features engineered in DuckDB & Parquet using strictly past timestamps (`review_ts < t`) with zero static catalog leakage.
- **Calibration Under Drift:** Post-hoc Platt calibration achieved **ECE = 0.0039** (`ROC-AUC = 0.7127`, `PR-AUC = 0.4205`) on blind 2023 orders despite base-rate drift (`14.2%` to `21.5%`).
- **Operational Realism:** Scaled QA costs (`$2.50 + 2%` price), `5%` LTV churn penalty on false blocks, and marginal-EV QA allocation under a `10%` warehouse capacity cap.
- **Stress-Tested & Cold-Start Ready:** Verified positive net profit lift across **12/12 economic shock scenarios** and **+$33,090 lift** on `5,981` zero-prior-review cold-start SKU orders using hierarchical brand/category priors.
- **Zero Training-Serving Skew:** Shared feature extraction and policy modules verified by automated pytest assertions (`max diff < 1e-5`).

## Real-Time Serving Example (`POST /v1/decide`)

```bash
curl -X POST "http://127.0.0.1:8000/v1/decide" \
  -H "Content-Type: application/json" \
  -d '{"parent_asin": "B09VTZ54J7", "order_price": 106.93, "qa_capacity_cap": 0.10}'  -d '{"parent_asin": "B09VTZ54J7", "order_price": 106.93, "qa_capacity_cap": 0.10}'
```

```json
{
  "parent_asin": "B09VTZ54J7",
  "calibrated_defect_risk": 0.374,
  "break_even_block_risk": 0.359,
  "recommended_action": "MITIGATE",
  "expected_profit_usd": {
    "APPROVE": -4.95,
    "MITIGATE": 3.37,
    "BLOCK": -3.34
  },
  "primary_driver": "Recent 90-day quality deterioration detected"
}
```

## Architecture
- **Phase 0 (`src/phase0/`):** Idempotent ingestion (SHA-256), ZSTD Parquet, strict chronological split (`<=2021` train / `2022` calibration / `2023` blind test).
- **Phase 1 (`src/phase1/`):** Point-in-time rolling features (37) and calibrated LightGBM risk classifier.
- **Phase 2 (`src/phase2/`):** Unit-economics EV engine, 2023 blind backtest, bootstrap CIs, 12-scenario stress tests, QA frontier, and Brand Governance audits.
- **Phase 3 (`src/phase3/`):** 94K-product Feature Store, contract-enforced FastAPI scoring service, and Streamlit + Plotly Executive Simulator.

## Quickstart
```powershell
pytest -v
uvicorn src.phase3.api:app --reload --port 8000
streamlit run src/phase3/dashboard.py
```

## Reproduce Full Pipeline (Phases 0-3)

Model weights (`.joblib`), raw/processed datasets, and the rebuilt feature store are git-ignored. Run the full end-to-end pipeline locally with:

```bash
python -m src.phase0.download_data
python -m src.phase0.build_parquet
python -m src.phase0.temporal_split
python -m src.phase1.build_features
python -m src.phase1.train_risk_model
python -m src.phase2.decision_engine
python -m src.phase2.sensitivity_and_slices
python -m src.phase2.operational_constraints
```

## Testing (40 Automated Checks)

```bash
# Fast portable unit tests (anti-leakage invariants, EV math, API schemas)
pytest -v -m "not data and not network"

# Full verification suite (40/40 checks across data, trained model, API, dashboard)
pytest -v
```
