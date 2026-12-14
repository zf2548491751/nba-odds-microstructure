"""
src/output/monitoring.py — Automated CLV/Slippage Settlement & Feature Drift PSI Audit.

Implements AI_AGENT_SPEC v2.0 Section 3.2 [OUT-2]:
- Automated CLV & Slippage settlement against closing Pinnacle line:
    clv_pct      = p_close_devig * odds_executed - 1
    clv_logit    = logit(p_close_devig) - logit(1 / odds_executed)
    slippage_bps = (odds_alert - odds_executed) / odds_alert * 10000
- Monthly Population Stability Index (PSI) drift audit:
    PSI = sum((Actual% - Expected%) * ln(Actual% / Expected%))
    Any core feature with PSI > 0.25 triggers drift warning & Walk-Forward retrain flag.
"""
from __future__ import annotations

import sqlite3
from typing import Any, Sequence

import numpy as np
import pandas as pd

from src.input.devig import devig_two_way, prob_to_logit


def settle_clv_for_bets(conn: sqlite3.Connection) -> int:
    """
    Settle CLV and slippage for paper_ledger bets that do not yet have a clv_settlements row,
    using the latest pre-game sharp (Pinnacle preferred) h2h snapshot as the closing line.
    """
    pending = conn.execute(
        """
        SELECT l.bet_id, l.match_id, l.side, l.odds_alert, l.odds_executed, l.market_type
          FROM paper_ledger l
          LEFT JOIN clv_settlements c ON l.bet_id = c.bet_id
         WHERE c.bet_id IS NULL
           AND l.status != 'VOID'
        """
    ).fetchall()

    settled = 0
    with conn:
        for b in pending:
            close_row = conn.execute(
                """
                SELECT captured_utc, odds_home, odds_away
                  FROM odds_snapshots
                 WHERE match_id = ?
                   AND market_type = ?
                   AND book_tier = 'sharp'
                   AND is_suspended = 0
                 ORDER BY CASE WHEN bookmaker = 'pinnacle' THEN 0 ELSE 1 END ASC,
                          mins_to_tipoff ASC,
                          captured_utc DESC
                 LIMIT 1
                """,
                (b["match_id"], b["market_type"]),
            ).fetchone()
            if close_row is None:
                continue

            sh_h = float(close_row["odds_home"])
            sh_a = float(close_row["odds_away"])
            dv = devig_two_way(sh_h, sh_a)
            p_close_side = dv["p_power"] if b["side"] == "home" else (1.0 - dv["p_power"])

            odds_alert = float(b["odds_alert"])
            odds_exec = float(b["odds_executed"] if b["odds_executed"] is not None else odds_alert)
            clv_pct = float(p_close_side * odds_exec - 1.0)
            clv_logit = float(prob_to_logit(p_close_side) - prob_to_logit(1.0 / odds_exec))
            slippage_bps = float((odds_alert - odds_exec) / max(odds_alert, 1e-9) * 10000.0)

            conn.execute(
                """
                INSERT OR REPLACE INTO clv_settlements (
                    bet_id, close_utc, sharp_close_h, sharp_close_a,
                    p_close_devig, clv_pct, clv_logit, slippage_bps
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    int(b["bet_id"]),
                    close_row["captured_utc"],
                    sh_h,
                    sh_a,
                    float(p_close_side),
                    clv_pct,
                    clv_logit,
                    slippage_bps,
                ),
            )
            settled += 1
    return settled


def compute_psi(
    expected: np.ndarray | Sequence[float],
    actual: np.ndarray | Sequence[float],
    bins: int = 10,
    eps: float = 1e-6,
) -> float:
    """
    Compute Population Stability Index:
        PSI = sum((Actual% - Expected%) * ln(Actual% / Expected%))
    """
    exp_arr = np.asarray(expected, dtype=np.float64)
    act_arr = np.asarray(actual, dtype=np.float64)
    exp_arr = exp_arr[np.isfinite(exp_arr)]
    act_arr = act_arr[np.isfinite(act_arr)]

    if len(exp_arr) < 2 or len(act_arr) < 2:
        return 0.0

    quantiles = np.linspace(0.0, 1.0, bins + 1)
    edges = np.unique(np.quantile(exp_arr, quantiles))
    if len(edges) < 2:
        return 0.0
    edges[0] = -np.inf
    edges[-1] = np.inf

    exp_counts, _ = np.histogram(exp_arr, bins=edges)
    act_counts, _ = np.histogram(act_arr, bins=edges)

    exp_pct = np.clip(exp_counts / max(exp_counts.sum(), 1), eps, 1.0)
    act_pct = np.clip(act_counts / max(act_counts.sum(), 1), eps, 1.0)
    return float(np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct)))


def audit_feature_drift(
    expected_df: pd.DataFrame,
    actual_df: pd.DataFrame,
    feature_cols: Sequence[str],
    *,
    psi_threshold: float = 0.25,
) -> dict[str, Any]:
    """Audit PSI across all input features; flag retrain if any feature PSI > 0.25."""
    psi_map: dict[str, float] = {}
    drifted: list[str] = []

    for col in feature_cols:
        if col not in expected_df.columns or col not in actual_df.columns:
            continue
        psi_val = compute_psi(expected_df[col].to_numpy(), actual_df[col].to_numpy())
        psi_map[col] = round(psi_val, 5)
        if psi_val > psi_threshold:
            drifted.append(col)

    return {
        "psi_by_feature": psi_map,
        "drifted_features": drifted,
        "retrain_required": len(drifted) > 0,
        "psi_threshold": psi_threshold,
    }
