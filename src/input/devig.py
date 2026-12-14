"""
src/input/devig.py — Dual-Engine De-Vigging (Power + mberk/shin) & Log-Odds Helpers.

Implements AI_AGENT_SPEC v2.0 Section 1.3 [IN-3]:
- Power Method via scipy.optimize.brentq (precision < 1e-9 vs octopus444/devig-science oracle)
- Shin Method via mberk/shin (zero-modification import, returns p_shin and insider ratio shin_z)
- prob_to_logit() and spread_to_implied_ml_prob()
"""
from __future__ import annotations

import math

import numpy as np
import shin
from scipy.optimize import brentq
from scipy.stats import norm


def _validate_decimal_odds(value: float, name: str) -> float:
    v = float(value)
    if not math.isfinite(v) or v <= 1.0:
        raise ValueError(f"{name} must be finite decimal odds > 1.0, got {value!r}")
    return v


def devig_two_way(odds_h: float, odds_a: float) -> dict[str, float]:
    """
    Dual-engine two-way de-vigging (Power + Shin).

    Returns:
      {
        "p_power": float,   # Fair home probability via Power method (q_h**k + q_a**k = 1)
        "p_shin":  float,   # Fair home probability via Shin method (mberk/shin)
        "shin_z":  float,   # Shin informed-trader proportion z
        "vig":     float,   # Raw overround excess (1/odds_h + 1/odds_a - 1)
      }
    """
    oh = _validate_decimal_odds(odds_h, "odds_h")
    oa = _validate_decimal_odds(odds_a, "odds_a")

    q_h, q_a = 1.0 / oh, 1.0 / oa
    vig = q_h + q_a - 1.0

    if vig <= 1e-8:
        p = float(q_h / (q_h + q_a))
        return {"p_power": p, "p_shin": p, "shin_z": 0.0, "vig": float(vig)}

    def _residual(x: float) -> float:
        return (q_h ** x) + (q_a ** x) - 1.0

    b_hi = 10.0
    while _residual(b_hi) > 0.0 and b_hi < 1e6:
        b_hi *= 2.0

    k = brentq(_residual, a=1.0, b=b_hi, xtol=1e-12, rtol=1e-12)
    p_power = float(q_h ** k)

    s_res = shin.calculate_implied_probabilities([oh, oa], full_output=True)
    p_shin = float(s_res.implied_probabilities[0])

    return {
        "p_power": p_power,
        "p_shin": p_shin,
        "shin_z": float(s_res.z),
        "vig": float(vig),
    }


def prob_to_logit(p: float, eps: float = 1e-6) -> float:
    """Convert probability p in (0, 1) to log-odds with numerical clipping."""
    pc = float(np.clip(p, eps, 1.0 - eps))
    return float(np.log(pc / (1.0 - pc)))


def spread_to_implied_ml_prob(home_spread: float, sigma_pts: float = 12.0) -> float:
    """Approximate home win probability from home handicap S (e.g., -5.5 -> Phi(5.5/12))."""
    return float(norm.cdf(-home_spread / sigma_pts))
