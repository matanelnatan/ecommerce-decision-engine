"""Probability calibration utilities with stable module path for joblib serialization."""

from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression


class PlattCalibrator:
    """1D logistic calibration on log-odds to align predicted risk probabilities."""

    def __init__(self) -> None:
        self._lr = LogisticRegression(C=1e6, solver="lbfgs")

    @staticmethod
    def _to_logit(probs: np.ndarray) -> np.ndarray:
        p = np.clip(probs, 1e-6, 1.0 - 1e-6)
        return np.log(p / (1.0 - p)).reshape(-1, 1)

    def fit(self, raw_probs: np.ndarray, y_true: np.ndarray) -> "PlattCalibrator":
        self._lr.fit(self._to_logit(raw_probs), y_true)
        return self

    def predict_proba(self, raw_probs: np.ndarray) -> np.ndarray:
        return self._lr.predict_proba(self._to_logit(raw_probs))[:, 1]