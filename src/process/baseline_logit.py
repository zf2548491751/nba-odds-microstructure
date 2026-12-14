"""
src/process/baseline_logit.py — Tier 1: L2-Regularized Offset Logistic Regression.

Implements AI_AGENT_SPEC v2.0 Section 2.2 [PR-2]:
- Fixed offset = logit(P_sharp(T)) — NEVER trains win/loss from scratch.
- Strictly binary cross-entropy (Binary Log-Loss) + L2 regularization.
- Fold-isolated median imputation + z-score standardization (zero global leakage).
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize


def logit(p: np.ndarray | float, eps: float = 1e-6) -> np.ndarray:
    p_arr = np.clip(np.asarray(p, dtype=np.float64), eps, 1.0 - eps)
    return np.log(p_arr / (1.0 - p_arr))


def sigmoid(z: np.ndarray | float) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(np.asarray(z, dtype=np.float64), -30.0, 30.0)))


def fit_offset_l2_logit(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    p_sharp_tr: np.ndarray,
    l2_reg: float = 10.0,
) -> np.ndarray:
    """
    Fixed offset = logit(p_sharp_tr).
    Caller must standardize X_tr inside each fold (median impute + z-score).
    """
    offset = logit(p_sharp_tr)
    n, d = X_tr.shape

    def loss_and_grad(w: np.ndarray) -> tuple[float, np.ndarray]:
        z = offset + X_tr @ w
        p = sigmoid(z)
        eps = 1e-12
        nll = -np.mean(y_tr * np.log(p + eps) + (1.0 - y_tr) * np.log(1.0 - p + eps))
        loss = float(nll + 0.5 * (l2_reg / n) * np.sum(w ** 2))
        grad = (X_tr.T @ (p - y_tr)) / n + (l2_reg / n) * w
        return loss, grad

    res = minimize(loss_and_grad, np.zeros(d, dtype=np.float64), jac=True, method="L-BFGS-B")
    return res.x


class FoldOffsetLogitModel:
    """Fold-isolated median imputer + z-score standardizer + Offset L2 Logit."""

    def __init__(self, l2_reg: float = 10.0) -> None:
        self.l2_reg = float(l2_reg)
        self.medians_: np.ndarray | None = None
        self.means_: np.ndarray | None = None
        self.stds_: np.ndarray | None = None
        self.weights_: np.ndarray | None = None

    def _fit_transform(self, X: np.ndarray) -> np.ndarray:
        X_arr = np.asarray(X, dtype=np.float64)
        n, d = X_arr.shape
        medians = np.zeros(d, dtype=np.float64)
        X_imp = X_arr.copy()
        for j in range(d):
            col = X_imp[:, j]
            finite = np.isfinite(col)
            if finite.any():
                med = float(np.median(col[finite]))
                medians[j] = med
                col[~finite] = med
            else:
                medians[j] = 0.0
                col[:] = 0.0

        means = np.mean(X_imp, axis=0)
        stds = np.std(X_imp, axis=0)
        stds = np.where(stds < 1e-8, 1.0, stds)

        self.medians_ = medians
        self.means_ = means
        self.stds_ = stds
        return (X_imp - means) / stds

    def _transform(self, X: np.ndarray) -> np.ndarray:
        assert self.medians_ is not None and self.means_ is not None and self.stds_ is not None
        X_imp = np.asarray(X, dtype=np.float64).copy()
        for j in range(X_imp.shape[1]):
            col = X_imp[:, j]
            col[~np.isfinite(col)] = self.medians_[j]
        return (X_imp - self.means_) / self.stds_

    def fit(self, X_tr: np.ndarray, y_tr: np.ndarray, p_sharp_tr: np.ndarray) -> "FoldOffsetLogitModel":
        X_std = self._fit_transform(X_tr)
        self.weights_ = fit_offset_l2_logit(
            X_std,
            np.asarray(y_tr, dtype=np.float64),
            np.asarray(p_sharp_tr, dtype=np.float64),
            l2_reg=self.l2_reg,
        )
        return self

    def predict_proba(self, X: np.ndarray, p_sharp: np.ndarray) -> np.ndarray:
        assert self.weights_ is not None
        X_std = self._transform(X)
        return sigmoid(logit(p_sharp) + X_std @ self.weights_)
