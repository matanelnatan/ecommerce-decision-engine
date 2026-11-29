"""Step 1.2: Train, calibrate, and benchmark causal risk models (Baseline vs. LightGBM)."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import duckdb
import joblib
import lightgbm as lgb
import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    log_loss,
    roc_auc_score,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.common.lineage import record_step_lineage
from src.phase1.calibration import PlattCalibrator

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DATA_DIR = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "artifacts" / "models"
DEFAULT_CATEGORY = "Appliances"


def _sql_path(path: Path) -> str:
    return path.as_posix().replace("'", "''")


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Compute Expected Calibration Error (ECE) across equal-width probability bins."""
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n_total = len(y_true)
    for i in range(n_bins):
        low, high = bin_edges[i], bin_edges[i + 1]
        if i == n_bins - 1:
            mask = (y_prob >= low) & (y_prob <= high)
        else:
            mask = (y_prob >= low) & (y_prob < high)
        if np.any(mask):
            bin_acc = float(np.mean(y_true[mask]))
            bin_conf = float(np.mean(y_prob[mask]))
            ece += (np.sum(mask) / n_total) * abs(bin_acc - bin_conf)
    return round(float(ece), 5)


def evaluate_predictions(y_true: np.ndarray, y_prob: np.ndarray) -> dict[str, float]:
    """Compute ranking and probability calibration metrics."""
    p_clipped = np.clip(y_prob, 1e-6, 1.0 - 1e-6)
    return {
        "roc_auc": round(float(roc_auc_score(y_true, p_clipped)), 5),
        "pr_auc": round(float(average_precision_score(y_true, p_clipped)), 5),
        "log_loss": round(float(log_loss(y_true, p_clipped)), 5),
        "brier_score": round(float(brier_score_loss(y_true, p_clipped)), 5),
        "ece": compute_ece(y_true, p_clipped),
        "mean_pred_prob": round(float(np.mean(p_clipped)), 5),
        "actual_pos_rate": round(float(np.mean(y_true)), 5),
    }


def load_modeling_arrays(
    features_path: Path,
    feature_cols: list[str],
) -> dict[str, np.ndarray]:
    """Load train, val, and test splits into compact float32/int32 NumPy arrays via DuckDB."""
    feat_sql = _sql_path(features_path)
    select_exprs = ", ".join(f"CAST({col} AS DOUBLE) AS {col}" for col in feature_cols)

    con = duckdb.connect(":memory:")
    try:
        df = con.execute(
            f"""
            SELECT
                split,
                review_ts,
                target_negative::INTEGER AS target_negative,
                {select_exprs}
            FROM read_parquet('{feat_sql}')
            WHERE split IN ('train', 'val', 'test')
            ORDER BY review_ts ASC
            """
        ).df()
    finally:
        con.close()

    X = df[feature_cols].to_numpy(dtype=np.float32)
    y = df["target_negative"].to_numpy(dtype=np.int32)
    split = df["split"].to_numpy()
    ts = df["review_ts"].to_numpy()

    return {"X": X, "y": y, "split": split, "review_ts": ts}


def train_and_evaluate(
    category: str = DEFAULT_CATEGORY,
    processed_dir: Path = PROCESSED_DATA_DIR,
    models_dir: Path = MODELS_DIR,
) -> dict[str, Any]:
    """Train baselines and calibrated LightGBM risk model, persist artifacts and metrics."""
    features_path = processed_dir / f"{category}_features.parquet"
    schema_path = processed_dir / f"{category}_feature_schema.json"

    if not features_path.exists() or not schema_path.exists():
        raise FileNotFoundError(
            f"Missing features or schema in {processed_dir}. Run Step 1.1 first."
        )

    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    feature_cols: list[str] = schema["feature_columns"]
    prior_col_idx = feature_cols.index("prod_prior_neg_rate")

    print(f"[INFO] Loading {len(feature_cols)} causal features from {features_path.name}...")
    data = load_modeling_arrays(features_path, feature_cols)
    X, y, split, ts = data["X"], data["y"], data["split"], data["review_ts"]

    train_mask = split == "train"
    val_mask = split == "val"
    test_mask = split == "test"

    # Sub-splits inside train (for early stopping) and val (for leakage-free calibration)
    train_fit_mask = train_mask & (ts < np.datetime64("2021-01-01"))
    train_es_mask = train_mask & (ts >= np.datetime64("2021-01-01"))
    val_calib_mask = val_mask & (ts < np.datetime64("2022-07-01"))
    val_eval_mask = val_mask & (ts >= np.datetime64("2022-07-01"))

    X_train, y_train = X[train_mask], y[train_mask]
    X_val, y_val = X[val_mask], y[val_mask]
    X_test, y_test = X[test_mask], y[test_mask]

    # 1. Heuristic Baseline: Bayesian-smoothed historical product defect rate
    p_heur_val = X_val[:, prior_col_idx]
    p_heur_test = X_test[:, prior_col_idx]

    # 2. Linear Baseline: Median-imputed + Standardized Logistic Regression
    print("[INFO] Training Linear Baseline (Imputer + Scaler + LogisticRegression)...")
    logreg_pipe = make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        LogisticRegression(C=0.5, max_iter=300),
    )
    logreg_pipe.fit(X_train, y_train)
    p_lr_val = logreg_pipe.predict_proba(X_val)[:, 1]
    p_lr_test = logreg_pipe.predict_proba(X_test)[:, 1]

    # 3. Primary Model: LightGBM (handles NaN natively on price_usd) with temporal early stopping
    print("[INFO] Finding optimal LightGBM iteration using 2021 temporal holdout...")
    lgb_params: dict[str, Any] = {
        "objective": "binary",
        "metric": "binary_logloss",
        "boosting_type": "gbdt",
        "learning_rate": 0.05,
        "num_leaves": 63,
        "min_child_samples": 200,
        "subsample": 0.8,
        "subsample_freq": 1,
        "colsample_bytree": 0.8,
        "reg_alpha": 1.0,
        "reg_lambda": 5.0,
        "n_estimators": 800,
        "n_jobs": -1,
        "random_state": 42,
        "verbose": -1,
    }

    es_model = lgb.LGBMClassifier(**lgb_params)
    es_model.fit(
        X[train_fit_mask],
        y[train_fit_mask],
        eval_set=[(X[train_es_mask], y[train_es_mask])],
        callbacks=[lgb.early_stopping(stopping_rounds=40, verbose=False)],
    )
    best_iter = max(int(es_model.best_iteration_ or 250), 100)
    print(f"[INFO] Refitting LightGBM on full train (2015-2021) for {best_iter} trees...")

    final_params = {**lgb_params, "n_estimators": best_iter}
    gbm = lgb.LGBMClassifier(**final_params)
    gbm.fit(X_train, y_train)

    p_gbm_raw_val = gbm.predict_proba(X_val)[:, 1]
    p_gbm_raw_test = gbm.predict_proba(X_test)[:, 1]

    # 4. Probability Calibration (fit on H1-2022, evaluate on H2-2022 & blind 2023 test)
    calibrator = PlattCalibrator().fit(
        gbm.predict_proba(X[val_calib_mask])[:, 1],
        y[val_calib_mask],
    )
    p_gbm_cal_val_h2 = calibrator.predict_proba(gbm.predict_proba(X[val_eval_mask])[:, 1])
    p_gbm_cal_test = calibrator.predict_proba(p_gbm_raw_test)

    # Top feature importances (by gain)
    gains = gbm.booster_.feature_importance(importance_type="gain")
    total_gain = float(np.sum(gains)) or 1.0
    top_features = [
        {"feature": feat, "gain_share_pct": round(float(g / total_gain * 100.0), 2)}
        for feat, g in sorted(zip(feature_cols, gains), key=lambda x: x[1], reverse=True)[:12]
    ]

    benchmark = {
        "validation_2022": {
            "heuristic_prior": evaluate_predictions(y_val, p_heur_val),
            "logistic_regression": evaluate_predictions(y_val, p_lr_val),
            "lightgbm_raw": evaluate_predictions(y_val, p_gbm_raw_val),
            "lightgbm_calibrated_h2": evaluate_predictions(y[val_eval_mask], p_gbm_cal_val_h2),
        },
        "test_2023_blind": {
            "heuristic_prior": evaluate_predictions(y_test, p_heur_test),
            "logistic_regression": evaluate_predictions(y_test, p_lr_test),
            "lightgbm_raw": evaluate_predictions(y_test, p_gbm_raw_test),
            "lightgbm_calibrated": evaluate_predictions(y_test, p_gbm_cal_test),
        },
    }

    models_dir.mkdir(parents=True, exist_ok=True)
    bundle_path = models_dir / f"{category}_risk_model_bundle.joblib"
    metrics_path = models_dir / f"{category}_risk_metrics.json"

    joblib.dump(
        {
            "category": category,
            "feature_columns": feature_cols,
            "gbm_model": gbm,
            "calibrator": calibrator,
            "best_iteration": best_iter,
        },
        bundle_path,
        compress=3,
    )

    report = {
        "category": category,
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "best_iteration": best_iter,
        "feature_count": len(feature_cols),
        "benchmark": benchmark,
        "top_features_by_gain": top_features,
    }
    metrics_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    test_cal = benchmark["test_2023_blind"]["lightgbm_calibrated"]
    test_heur = benchmark["test_2023_blind"]["heuristic_prior"]
    record_step_lineage(
        step_id="step1_2_risk_model",
        step_name="Calibrated LightGBM Risk Model & Benchmark",
        inputs={
            "features_parquet": features_path.name,
            "feature_count": len(feature_cols),
        },
        outputs={
            "model_bundle": bundle_path.name,
            "metrics_report": metrics_path.name,
        },
        metrics={
            "test_roc_auc": test_cal["roc_auc"],
            "baseline_roc_auc": test_heur["roc_auc"],
            "test_pr_auc": test_cal["pr_auc"],
            "test_brier_score": test_cal["brier_score"],
            "test_ece": test_cal["ece"],
        },
    )

    print("\n=== Blind Test Set (2023) Benchmark ===")
    for model_name, m in benchmark["test_2023_blind"].items():
        print(
            f"[{model_name:<22}] ROC-AUC={m['roc_auc']:.4f} | PR-AUC={m['pr_auc']:.4f} | "
            f"LogLoss={m['log_loss']:.4f} | Brier={m['brier_score']:.4f} | ECE={m['ece']:.4f}"
        )
    print("\n=== Top 8 Causal Features by Gain ===")
    for item in top_features[:8]:
        print(f"  - {item['feature']:<28}: {item['gain_share_pct']:>5.2f}%")
    print(f"\n[OK] Model bundle saved to {bundle_path}")
    print(f"[OK] Metrics report saved to {metrics_path}")
    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train and calibrate causal risk prediction model."
    )
    parser.add_argument(
        "--category",
        default=DEFAULT_CATEGORY,
        help=f"Category name (default: {DEFAULT_CATEGORY})",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    train_and_evaluate(category=args.category)
    return 0


if __name__ == "__main__":
    sys.exit(main())