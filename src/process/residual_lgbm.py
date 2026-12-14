"""
src/process/residual_lgbm.py — Tier 2: Production Residual LightGBM + Independent Temp Scaling.

Implements AI_AGENT_SPEC v2.0 Section 2.2 [PR-2]:
- Fixed init_score = logit(P_sharp(T)) across Train, Early-Stopping, and Calibration splits.
- Strict temporal 3-way split inside each Walk-Forward training horizon:
    [0 .. 70%] -> Train | [70% .. 85%] -> Early Stopping | [85% .. 100%] -> Calibration alpha in [0, 1]
- Missing values (np.nan) passed directly to LightGBM native split handling.
"""
from __future__ import annotations

from typing import Any

import lightgbm as lgb
import numpy as np
from scipy.optimize import minimize_scalar
from sklearn.metrics import log_loss

from src.process.baseline_logit import logit, sigmoid

LGBM_PARAMS: dict[str, Any] = {
    "objective": "binary",
    "metric": "binary_logloss",
    "boosting_type": "gbdt",
    "learning_rate": 0.015,
    "num_leaves": 7,
    "max_depth": 3,
    "min_child_samples": 80,
    "lambda_l2": 25.0,
    "lambda_l1": 2.0,
    "feature_fraction": 0.75,
    "bagging_fraction": 0.80,
    "bagging_freq": 1,
    "verbose": -1,
    "seed": 42,
}


def fit_residual_lgbm_calibrated(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    p_tr: np.ndarray,
    X_es: np.ndarray,
    y_es: np.ndarray,
    p_es: np.ndarray,
    X_cal: np.ndarray,
    y_cal: np.ndarray,
    p_cal: np.ndarray,
    params_override: dict[str, Any] | None = None,
) -> tuple[lgb.Booster, float]:
    """
    Strict temporal 3-way split inside each Walk-Forward training horizon:
      [0 .. 70%] -> Train | [70% .. 85%] -> Early Stopping | [85% .. 100%] -> Calibration alpha
    """
    init_tr = logit(p_tr)
    init_es = logit(p_es)
    init_cal = logit(p_cal)

    params = dict(LGBM_PARAMS)
    if params_override:
        params.update(params_override)

    dtr = lgb.Dataset(X_tr, label=y_tr, init_score=init_tr)
    des = lgb.Dataset(X_es, label=y_es, init_score=init_es, reference=dtr)

    booster = lgb.train(
        params,
        dtr,
        num_boost_round=600,
        valid_sets=[des],
        callbacks=[lgb.early_stopping(stopping_rounds=40, verbose=False)],
    )

    raw_cal = booster.predict(X_cal, raw_score=True)
    opt = minimize_scalar(
        lambda a: log_loss(y_cal, sigmoid(init_cal + a * raw_cal), labels=[0, 1]),
        bounds=(0.0, 1.0),
        method="bounded",
    )
    return booster, float(opt.x)


def fit_residual_lgbm_temporal_split(
    X_train_full: np.ndarray,
    y_train_full: np.ndarray,
    p_train_full: np.ndarray,
    params_override: dict[str, Any] | None = None,
) -> tuple[lgb.Booster, float]:
    """Apply strict [0..70%] / [70%..85%] / [85%..100%] temporal 3-way split on ordered training data."""
    n = len(y_train_full)
    i_tr = int(n * 0.70)
    i_es = int(n * 0.85)
    if i_tr < 30 or (i_es - i_tr) < 10 or (n - i_es) < 10:
        raise ValueError(f"Training horizon too small ({n} rows) for 70/15/15 temporal split.")

    return fit_residual_lgbm_calibrated(
        X_train_full[:i_tr], y_train_full[:i_tr], p_train_full[:i_tr],
        X_train_full[i_tr:i_es], y_train_full[i_tr:i_es], p_train_full[i_tr:i_es],
        X_train_full[i_es:], y_train_full[i_es:], p_train_full[i_es:],
        params_override=params_override,
    )


def predict_residual_lgbm(
    booster: lgb.Booster,
    temp_alpha: float,
    X: np.ndarray,
    p_sharp: np.ndarray,
) -> np.ndarray:
    """Predict calibrated final home win probability: sigmoid(logit(p_sharp) + alpha * raw_res)."""
    raw_res = booster.predict(X, raw_score=True)
    return sigmoid(logit(p_sharp) + float(temp_alpha) * raw_res)
