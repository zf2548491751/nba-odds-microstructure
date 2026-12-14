"""
src/output/pricing_adapter.py — Minimal-Diff Pricing Adapter.

Implements AI_AGENT_SPEC v2.0 Section 3.1 [OUT-1]:
- Drop-in replacement for value-betting-scanner's fair_prob() function.
- Gracefully falls back to Pinnacle Power+Shin de-vigged P_sharp when booster is None
  (default safety lock before real-data GATE_PASS == True).
"""
from __future__ import annotations

from typing import Any, Callable

import numpy as np
import pandas as pd

from src.input.devig import devig_two_way, prob_to_logit
from src.process.microstructure import FEATURE_COLUMNS, build_features


class MicrostructurePricingAdapter:
    """Drop-in replacement for value-betting-scanner's fair_prob() function."""

    def __init__(
        self,
        feature_fn: Callable[..., dict[str, float]] = build_features,
        booster: Any = None,
        temp_alpha: float = 1.0,
        feature_cols: tuple[str, ...] = FEATURE_COLUMNS,
    ) -> None:
        self.feature_fn = feature_fn
        self.booster = booster
        self.temp_alpha = float(temp_alpha)
        self.feature_cols = feature_cols

    def predict_home_prob(
        self,
        snapshots_df: pd.DataFrame | None,
        as_of_utc: pd.Timestamp,
        sharp_odds_h: float,
        sharp_odds_a: float,
    ) -> dict[str, Any]:
        """
        Compute fair home win probability.
        - If booster is None: graceful fallback -> p_final = p_sharp, residual_logit = 0.0.
        - Otherwise: p_final = sigmoid(logit(p_sharp) + temp_alpha * booster.predict(feats, raw_score=True)).
        """
        dv = devig_two_way(sharp_odds_h, sharp_odds_a)
        p_sharp = float(dv["p_power"])
        l_sharp = prob_to_logit(p_sharp)

        # Graceful fallback before historical dataset reaches minimum training threshold / GATE_PASS
        if self.booster is None:
            return {
                "p_final": p_sharp,
                "p_sharp": p_sharp,
                "residual_logit": 0.0,
                "temp_alpha": 0.0,
                "model_version": "sharp_power_shin_fallback",
                **dv,
            }

        feats_dict = self.feature_fn(snapshots_df, as_of_utc=as_of_utc)
        feat_vec = np.array(
            [[feats_dict.get(col, np.nan) for col in self.feature_cols]],
            dtype=np.float64,
        )
        raw_res = float(self.booster.predict(feat_vec, raw_score=True)[0])
        adj_res = float(self.temp_alpha * raw_res)
        p_final = float(1.0 / (1.0 + np.exp(-np.clip(l_sharp + adj_res, -30.0, 30.0))))

        return {
            "p_final": p_final,
            "p_sharp": p_sharp,
            "residual_logit": adj_res,
            "temp_alpha": self.temp_alpha,
            "model_version": "tier2_residual_lgbm",
            "features": feats_dict,
            **dv,
        }
