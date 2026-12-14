"""
src/output/ledger_and_risk.py — Atomic Paper Ledger & Risk-State Queries (SQLite WAL).

Implements AI_AGENT_SPEC v2.0 Section 3.2 [OUT-2]:
- Atomic persistence of model_predictions + paper_ledger rows.
- Enforces one_bet_per_match deduplication, daily UTC exposure tracking,
  rolling peak-to-trough drawdown, and rolling 100-bet CLV state.
- Auto-settlement of OPEN paper bets once matches.home_win is backfilled.
"""
from __future__ import annotations

import sqlite3
from typing import Any


def has_bet_for_match(conn: sqlite3.Connection, match_id: str) -> bool:
    """Return True if an OPEN or settled non-VOID bet already exists for match_id."""
    row = conn.execute(
        """
        SELECT 1
          FROM paper_ledger
         WHERE match_id = ?
           AND status != 'VOID'
         LIMIT 1
        """,
        (match_id,),
    ).fetchone()
    return row is not None


def get_daily_exposure_pct(conn: sqlite3.Connection, utc_date_prefix: str) -> float:
    """Sum stake_pct placed on the given UTC calendar day ('YYYY-MM-DD')."""
    row = conn.execute(
        """
        SELECT COALESCE(SUM(stake_pct), 0.0) AS total_pct
          FROM paper_ledger
         WHERE placed_utc LIKE ?
           AND status != 'VOID'
        """,
        (f"{utc_date_prefix}%",),
    ).fetchone()
    return float(row["total_pct"]) if row else 0.0


def get_rolling_drawdown(conn: sqlite3.Connection, initial_bankroll: float) -> float:
    """Compute current drawdown from equity peak based on settled paper_ledger PnL."""
    rows = conn.execute(
        """
        SELECT pnl_amt
          FROM paper_ledger
         WHERE status IN ('WON', 'LOST', 'PUSH')
           AND pnl_amt IS NOT NULL
         ORDER BY bet_id ASC
        """
    ).fetchall()
    if not rows or initial_bankroll <= 0.0:
        return 0.0

    equity = float(initial_bankroll)
    peak = equity
    for r in rows:
        equity += float(r["pnl_amt"])
        if equity > peak:
            peak = equity
    if peak <= 0.0:
        return 1.0
    return float(max(0.0, (peak - equity) / peak))


def get_rolling_clv(
    conn: sqlite3.Connection,
    window: int = 100,
    min_samples: int = 100,
) -> float:
    """
    Compute mean clv_pct over the latest `window` settled CLV bets.
    Returns 0.0 if fewer than `min_samples` CLV settlements exist (avoids false trip on startup).
    """
    rows = conn.execute(
        """
        SELECT clv_pct
          FROM clv_settlements
         ORDER BY bet_id DESC
         LIMIT ?
        """,
        (int(window),),
    ).fetchall()
    if len(rows) < min_samples:
        return 0.0
    return float(sum(float(r["clv_pct"]) for r in rows) / len(rows))


def record_prediction_and_paper_bet(
    conn: sqlite3.Connection,
    pred_row: dict[str, Any],
    bet_row: dict[str, Any] | None = None,
    *,
    one_bet_per_match: bool = True,
) -> tuple[int, int | None]:
    """
    Atomically write model_predictions and (if triggered) paper_ledger in a single transaction.
    Returns (pred_id, bet_id_or_None).
    """
    with conn:
        cur_p = conn.execute(
            """
            INSERT INTO model_predictions (
                match_id, decision_utc, mins_to_tipoff, model_version,
                p_sharp_power, p_sharp_shin, shin_z,
                residual_logit, temp_alpha, p_final_home
            )
            VALUES (
                :match_id, :decision_utc, :mins_to_tipoff, :model_version,
                :p_sharp_power, :p_sharp_shin, :shin_z,
                :residual_logit, :temp_alpha, :p_final_home
            )
            """,
            pred_row,
        )
        pred_id = int(cur_p.lastrowid)
        bet_id: int | None = None

        if bet_row is not None:
            if one_bet_per_match and has_bet_for_match(conn, bet_row["match_id"]):
                return pred_id, None

            cur_b = conn.execute(
                """
                INSERT INTO paper_ledger (
                    match_id, placed_utc, channel_mode, target_book, market_type,
                    side, p_model, odds_alert, odds_executed, ev_alert,
                    stake_pct, stake_amt, status, pnl_amt
                )
                VALUES (
                    :match_id, :placed_utc, :channel_mode, :target_book, :market_type,
                    :side, :p_model, :odds_alert, :odds_executed, :ev_alert,
                    :stake_pct, :stake_amt, :status, :pnl_amt
                )
                """,
                {
                    "match_id": bet_row["match_id"],
                    "placed_utc": bet_row["placed_utc"],
                    "channel_mode": bet_row["channel_mode"],
                    "target_book": bet_row["target_book"],
                    "market_type": bet_row.get("market_type", "h2h"),
                    "side": bet_row["side"],
                    "p_model": float(bet_row["p_model"]),
                    "odds_alert": float(bet_row["odds_alert"]),
                    "odds_executed": float(bet_row.get("odds_executed", bet_row["odds_alert"])),
                    "ev_alert": float(bet_row["ev_alert"]),
                    "stake_pct": float(bet_row["stake_pct"]),
                    "stake_amt": float(bet_row["stake_amt"]),
                    "status": bet_row.get("status", "OPEN"),
                    "pnl_amt": bet_row.get("pnl_amt"),
                },
            )
            bet_id = int(cur_b.lastrowid)

    return pred_id, bet_id


def settle_finished_bets(conn: sqlite3.Connection) -> int:
    """Settle OPEN h2h paper bets whose match now has ground-truth matches.home_win."""
    rows = conn.execute(
        """
        SELECT l.bet_id, l.side, l.odds_executed, l.odds_alert, l.stake_amt, m.home_win
          FROM paper_ledger l
          JOIN matches m ON l.match_id = m.match_id
         WHERE l.status = 'OPEN'
           AND l.market_type = 'h2h'
           AND m.home_win IS NOT NULL
        """
    ).fetchall()
    settled = 0
    with conn:
        for r in rows:
            odds = float(r["odds_executed"] if r["odds_executed"] is not None else r["odds_alert"])
            stake = float(r["stake_amt"])
            home_win = int(r["home_win"])
            won = (r["side"] == "home" and home_win == 1) or (r["side"] == "away" and home_win == 0)
            status = "WON" if won else "LOST"
            pnl = stake * (odds - 1.0) if won else -stake
            conn.execute(
                "UPDATE paper_ledger SET status = ?, pnl_amt = ? WHERE bet_id = ?",
                (status, round(pnl, 2), int(r["bet_id"])),
            )
            settled += 1
    return settled
