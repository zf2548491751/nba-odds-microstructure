"""
src/output/decision_engine.py — Dual-Channel Decision Engine & Risk State Machine.

Implements AI_AGENT_SPEC v2.0 Section 3.1 [OUT-1]:
- Circuit breaker evaluated FIRST (rolling_dd >= 15% OR rolling_100_clv < 0 -> HALT_CIRCUIT_BREAKER).
- Channel mode == "low_vig_ev":
    min_ev >= 0.02, max_ev_dirty_guard <= 0.15 (else MANUAL_REVIEW_DIRTY_EV),
    max_odds <= 4.50, optional min_soft_deviating >= 2.
- Channel mode == "high_vig_sniper":
    Function 1 Retail trap shield (BLOCK_RETAIL_TRAP) + Function 2 Extreme lag sniper.
- Fractional Kelly (1/8) + Hard Single-Match Cap (1.5%) + Hard Daily Exposure Cap (8.0%).
"""
from __future__ import annotations

from typing import Any


def decide_signal(
    p_model: float,
    p_sharp: float,
    odds_target: float,
    bankroll: float,
    daily_used_pct: float,
    rolling_dd: float,
    rolling_100_clv: float,
    cfg: dict[str, Any],
    micro_diag: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """
    Dual-channel state machine:
      - Circuit breaker ALWAYS evaluated first.
      - mode == 'low_vig_ev': standard +EV execution with dirty-quote upper bound.
      - mode == 'high_vig_sniper': retail trap shield + extreme lag sniper (e.g., 11%-13% vig channels).
    """
    diag = micro_diag or {}
    rc = cfg["risk_controls"]

    # 1. Hard Circuit Breaker (evaluated FIRST)
    if rolling_dd >= rc["halt_max_drawdown"] or rolling_100_clv < rc["halt_rolling_100_clv"]:
        return {
            "action": "HALT_CIRCUIT_BREAKER",
            "ev": round(p_model * odds_target - 1.0, 4),
            "stake_pct": 0.0,
            "stake_amt": 0.0,
        }

    ev = float(p_model) * float(odds_target) - 1.0
    mode = cfg["channel_execution"]["mode"]

    # 2. Channel-Specific Filter
    if mode == "low_vig_ev":
        p = cfg["channel_execution"]["low_vig_params"]
        if ev > p["max_ev_dirty_guard"]:
            return {
                "action": "MANUAL_REVIEW_DIRTY_EV",
                "ev": round(ev, 4),
                "stake_pct": 0.0,
                "stake_amt": 0.0,
            }
        if not (ev >= p["min_ev"] and odds_target <= p["max_odds"]):
            return {
                "action": "NO_BET",
                "ev": round(ev, 4),
                "stake_pct": 0.0,
                "stake_amt": 0.0,
            }
        if "soft_deviating_count" in diag and diag["soft_deviating_count"] < p.get("min_soft_deviating", 0):
            return {
                "action": "NO_BET",
                "ev": round(ev, 4),
                "stake_pct": 0.0,
                "stake_amt": 0.0,
                "reason": "insufficient_soft_deviating",
            }
    elif mode == "high_vig_sniper":
        p = cfg["channel_execution"]["high_vig_params"]
        # Function 1: Retail trap shield (soft/target implies much higher prob than Sharp)
        if diag.get("sharp_target_gap_logit", 0.0) < -p["shield_gap_logit"]:
            return {
                "action": "BLOCK_RETAIL_TRAP",
                "ev": round(ev, 4),
                "stake_pct": 0.0,
                "stake_amt": 0.0,
            }
        # Function 2: Extreme lag sniper (Sharp jumped sharply while target quote stayed stale)
        is_extreme_lag = (
            abs(diag.get("sharp_dp_30m", 0.0)) >= p["sniper_sharp_dp"]
            and diag.get("target_stale_mins", 0.0) >= p["sniper_target_stale_mins"]
            and ev >= p["min_ev"]
        )
        if not is_extreme_lag:
            return {
                "action": "NO_BET",
                "ev": round(ev, 4),
                "stake_pct": 0.0,
                "stake_amt": 0.0,
            }
    else:
        raise ValueError(f"Unsupported channel_execution.mode: {mode!r}")

    # 3. Fractional Kelly + Hard Single-Match & Daily Exposure Caps
    full_kelly = ev / max(float(odds_target) - 1.0, 1e-6)
    raw_pct = full_kelly * float(rc["kelly_fraction"])
    rem_daily = max(0.0, float(rc["max_daily_exposure_pct"]) - float(daily_used_pct))
    final_pct = min(max(raw_pct, 0.0), float(rc["max_single_match_pct"]), rem_daily)

    return {
        "action": "TRIGGER_BET" if final_pct > 0.0 else "DAILY_CAP_REACHED",
        "ev": round(ev, 4),
        "stake_pct": round(final_pct, 5),
        "stake_amt": round(float(bankroll) * final_pct, 2),
    }
