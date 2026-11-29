# Pipeline Data Lineage & Funnel

Auto-generated from `artifacts/lineage/*.json`. Do not edit manually.

```mermaid
flowchart TD
    STEP0_3_PARQUET["step0_3_parquet: Clean & Convert Raw JSONL.GZ to ZSTD Parquet<br/>Clean Rows: 2,105,948<br/>Dropped/Deduped: 22,657<br/>Products: 94,319"]
    STEP0_4_TEMPORAL_SPLIT["step0_4_temporal_split: Temporal Split & Target Materialization<br/>Train: 1,537,427 | Val: 296,199 | Test: 123,208<br/>Defect/Neg Rate: 15.48%"]
    STEP0_3_PARQUET --> STEP0_4_TEMPORAL_SPLIT
    STEP1_1_FEATURES["step1_1_features: Point-in-Time Causal Feature Engineering"]
    STEP0_4_TEMPORAL_SPLIT --> STEP1_1_FEATURES
    STEP1_2_RISK_MODEL["step1_2_risk_model: Calibrated LightGBM Risk Model & Benchmark"]
    STEP1_1_FEATURES --> STEP1_2_RISK_MODEL
    STEP2_1_DECISION_ENGINE["step2_1_decision_engine: Risk-Adjusted Decision Engine & 2023 Policy Backtest"]
    STEP1_2_RISK_MODEL --> STEP2_1_DECISION_ENGINE
    STEP2_2_SENSITIVITY_DIAGNOSTICS["step2_2_sensitivity_diagnostics: Economic Stress-Testing, Bootstrap CI & Slice Diagnostics"]
    STEP2_1_DECISION_ENGINE --> STEP2_2_SENSITIVITY_DIAGNOSTICS
    STEP2_3_HARDENING_AUDIT["step2_3_hardening_audit: Operational Constraints, Price Observability & Brand Governance Audit"]
    STEP2_2_SENSITIVITY_DIAGNOSTICS --> STEP2_3_HARDENING_AUDIT
    STEP3_1_FEATURE_STORE["step3_1_feature_store: Build Production Feature Store Snapshot for Real-Time Scoring<br/>Products: 94,319"]
    STEP2_3_HARDENING_AUDIT --> STEP3_1_FEATURE_STORE
```
