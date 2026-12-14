"""
src/output/shadow_ledger.py — Isolated 3-Tier Shadow Ledger (🟢 GREEN / 🔵 BLUE / 🟣 PURPLE).

STRICT ISOLATION GUARANTEE:
- Uses dedicated `shadow_daily_ledger` and `system_kv_state` tables.
- NEVER writes to `paper_ledger`, `clv_settlements`, or affects drawdown/CLV circuit breakers!
- Primary Key: (match_id, tier) where tier IN ('GREEN', 'BLUE', 'PURPLE').
  * GREEN:  Mirrors Rule C (EV 3%..12%, odds <= 3.00, online soft book, 1/8 Kelly capped at 1.5%)
  * BLUE:   Observation tier (EV 0.5%..3.0%, odds <= 3.00, online soft book, flat 100 virtual stake)
  * PURPLE: Daily full-slate prediction (every NBA game in 5..180m window, Pinnacle-favored side
            p_sharp, best online soft odds & EV, flat 100 virtual stake)
"""
from __future__ import annotations

import logging
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from src.input.devig import devig_two_way
from src.input.nba_schedule_sync import to_chinese_team_name

logger = logging.getLogger(__name__)

SHADOW_DDL = """
CREATE TABLE IF NOT EXISTS shadow_daily_ledger (
    match_id        TEXT NOT NULL,
    tier            TEXT NOT NULL CHECK(tier IN ('GREEN','BLUE','PURPLE')),
    tipoff_utc      TEXT NOT NULL,
    recorded_utc    TEXT NOT NULL,
    mins_to_tipoff  REAL NOT NULL,
    home_team       TEXT NOT NULL,
    away_team       TEXT NOT NULL,
    side            TEXT NOT NULL CHECK(side IN ('home','away')),
    target_book     TEXT NOT NULL,
    p_sharp         REAL NOT NULL,
    odds_recorded   REAL NOT NULL,
    ev_recorded     REAL NOT NULL,
    stake_amt       REAL NOT NULL,
    status          TEXT NOT NULL DEFAULT 'OPEN' CHECK(status IN ('OPEN','WON','LOST','PUSH','VOID')),
    pnl_amt         REAL,
    p_close_devig   REAL,
    clv_pct         REAL,
    PRIMARY KEY (match_id, tier)
);

CREATE TABLE IF NOT EXISTS system_kv_state (
    key         TEXT PRIMARY KEY,
    value       TEXT NOT NULL,
    updated_utc TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS collector_runs (
    run_id                 INTEGER PRIMARY KEY AUTOINCREMENT,
    run_utc                TEXT NOT NULL,
    events_found           INTEGER NOT NULL DEFAULT 0,
    matches_with_odds      INTEGER NOT NULL DEFAULT 0,
    new_snapshots          INTEGER NOT NULL DEFAULT 0,
    api_credits_remaining  INTEGER,
    status                 TEXT NOT NULL CHECK(status IN ('OK','SKIP','ERROR')),
    error_msg              TEXT
);

CREATE INDEX IF NOT EXISTS idx_collector_runs_utc
    ON collector_runs (run_utc);
"""


def ensure_shadow_tables(conn: sqlite3.Connection) -> None:
    conn.executescript(SHADOW_DDL)
    conn.commit()


def record_collector_run(
    conn: sqlite3.Connection,
    *,
    run_utc: str,
    events_found: int,
    matches_with_odds: int,
    new_snapshots: int,
    api_credits_remaining: int | None,
    status: str,
    error_msg: str | None = None,
) -> None:
    """Record one lightweight execution summary of OddsCollector.poll_once()."""
    ensure_shadow_tables(conn)
    norm_status = status if status in ("OK", "SKIP", "ERROR") else "ERROR"
    with conn:
        conn.execute(
            """
            INSERT INTO collector_runs (
                run_utc, events_found, matches_with_odds, new_snapshots,
                api_credits_remaining, status, error_msg
            )
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                run_utc,
                int(events_found),
                int(matches_with_odds),
                int(new_snapshots),
                int(api_credits_remaining) if api_credits_remaining is not None else None,
                norm_status,
                (error_msg[:300] if error_msg else None),
            ),
        )


def set_kv_state(conn: sqlite3.Connection, key: str, value: str) -> None:
    ensure_shadow_tables(conn)
    now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    with conn:
        conn.execute(
            """
            INSERT INTO system_kv_state (key, value, updated_utc)
            VALUES (?, ?, ?)
            ON CONFLICT(key) DO UPDATE SET value = excluded.value, updated_utc = excluded.updated_utc
            """,
            (key, str(value), now_iso),
        )


def get_kv_state(conn: sqlite3.Connection, key: str, default: str = "") -> str:
    ensure_shadow_tables(conn)
    row = conn.execute("SELECT value FROM system_kv_state WHERE key = ?", (key,)).fetchone()
    return str(row["value"]) if row else default


def _upsert_shadow_row(conn: sqlite3.Connection, row: dict[str, Any], *, update_if_near_t30: bool = False) -> bool:
    """
    Insert a (match_id, tier) row if absent.
    If update_if_near_t30=True and the match is in [20..40]m before tipoff and still OPEN,
    refresh to the cleaner T-30m snapshot.
    """
    ensure_shadow_tables(conn)
    existing = conn.execute(
        "SELECT mins_to_tipoff, status FROM shadow_daily_ledger WHERE match_id = ? AND tier = ?",
        (row["match_id"], row["tier"]),
    ).fetchone()

    if existing is None:
        with conn:
            conn.execute(
                """
                INSERT INTO shadow_daily_ledger (
                    match_id, tier, tipoff_utc, recorded_utc, mins_to_tipoff,
                    home_team, away_team, side, target_book, p_sharp,
                    odds_recorded, ev_recorded, stake_amt, status
                )
                VALUES (
                    :match_id, :tier, :tipoff_utc, :recorded_utc, :mins_to_tipoff,
                    :home_team, :away_team, :side, :target_book, :p_sharp,
                    :odds_recorded, :ev_recorded, :stake_amt, 'OPEN'
                )
                """,
                row,
            )
        return True

    if (
        update_if_near_t30
        and existing["status"] == "OPEN"
        and 20.0 <= float(row["mins_to_tipoff"]) <= 40.0
        and float(existing["mins_to_tipoff"]) > 40.0
    ):
        with conn:
            conn.execute(
                """
                UPDATE shadow_daily_ledger
                   SET recorded_utc   = :recorded_utc,
                       mins_to_tipoff = :mins_to_tipoff,
                       side           = :side,
                       target_book    = :target_book,
                       p_sharp        = :p_sharp,
                       odds_recorded  = :odds_recorded,
                       ev_recorded    = :ev_recorded,
                       stake_amt      = :stake_amt
                 WHERE match_id = :match_id AND tier = :tier AND status = 'OPEN'
                """,
                row,
            )
        return True
    return False


def record_shadow_tiers_for_match(
    conn: sqlite3.Connection,
    *,
    match_id: str,
    tipoff_utc: str,
    recorded_utc: str,
    mins_to_tipoff: float,
    home_team: str,
    away_team: str,
    p_sharp_home: float,
    online_h2h: pd.DataFrame,
    cfg: dict[str, Any],
) -> list[str]:
    """
    Record virtual shadow entries (GREEN / BLUE / PURPLE) for a match inside the 5..180m window.
    Returns list of tiers recorded/updated.
    """
    if not (5.0 <= float(mins_to_tipoff) <= 180.0):
        return []
    if online_h2h.empty:
        return []

    lv = cfg["channel_execution"]["low_vig_params"]
    rc = cfg["risk_controls"]
    bankroll = float(cfg.get("execution_safety", {}).get("bankroll_usd", 10000.0))

    min_ev_green = float(lv.get("min_ev", 0.030))
    max_ev_green = float(lv.get("max_ev_dirty_guard", 0.12))
    max_odds = float(lv.get("max_odds", 3.00))
    kelly_frac = float(rc.get("kelly_fraction", 0.125))
    max_single = float(rc.get("max_single_match_pct", 0.015))

    p_sh_h = float(p_sharp_home)
    p_sh_a = 1.0 - p_sh_h

    soft_df = online_h2h[online_h2h["book_tier"].isin(["soft", "target"])]
    pool = soft_df if not soft_df.empty else online_h2h

    best_h_row = pool.loc[pool["odds_home"].idxmax()]
    best_a_row = pool.loc[pool["odds_away"].idxmax()]
    oh_best, bk_h = float(best_h_row["odds_home"]), str(best_h_row["bookmaker"])
    oa_best, bk_a = float(best_a_row["odds_away"]), str(best_a_row["bookmaker"])

    recorded_tiers: list[str] = []

    # 1. PURPLE: Every NBA match in 5..180m window (Pinnacle-favored side, flat 100 virtual stake)
    if p_sh_h >= 0.5:
        p_side, p_prob, p_odds, p_book = "home", p_sh_h, oh_best, bk_h
    else:
        p_side, p_prob, p_odds, p_book = "away", p_sh_a, oa_best, bk_a
    p_ev = p_prob * p_odds - 1.0
    if _upsert_shadow_row(
        conn,
        {
            "match_id": match_id,
            "tier": "PURPLE",
            "tipoff_utc": tipoff_utc,
            "recorded_utc": recorded_utc,
            "mins_to_tipoff": float(mins_to_tipoff),
            "home_team": home_team,
            "away_team": away_team,
            "side": p_side,
            "target_book": p_book,
            "p_sharp": p_prob,
            "odds_recorded": p_odds,
            "ev_recorded": round(p_ev, 5),
            "stake_amt": 100.0,
        },
        update_if_near_t30=True,
    ):
        recorded_tiers.append("PURPLE")

    # Best EV side across online soft books (for GREEN & BLUE)
    if not soft_df.empty:
        cands = [
            ("home", p_sh_h, oh_best, bk_h, p_sh_h * oh_best - 1.0),
            ("away", p_sh_a, oa_best, bk_a, p_sh_a * oa_best - 1.0),
        ]
        side, prob, odds, book, ev = max(cands, key=lambda x: x[4])

        # 2. GREEN: Mirrors Rule C (EV 3%..12%, odds <= 3.00, 1/8 Kelly capped at 1.5%)
        if min_ev_green <= ev <= max_ev_green and odds <= max_odds:
            full_k = ev / max(odds - 1.0, 1e-6)
            stake_pct = min(max(full_k * kelly_frac, 0.0), max_single)
            stake_amt = round(bankroll * stake_pct, 2)
            if stake_amt > 0 and _upsert_shadow_row(
                conn,
                {
                    "match_id": match_id,
                    "tier": "GREEN",
                    "tipoff_utc": tipoff_utc,
                    "recorded_utc": recorded_utc,
                    "mins_to_tipoff": float(mins_to_tipoff),
                    "home_team": home_team,
                    "away_team": away_team,
                    "side": side,
                    "target_book": book,
                    "p_sharp": prob,
                    "odds_recorded": odds,
                    "ev_recorded": round(ev, 5),
                    "stake_amt": stake_amt,
                },
                update_if_near_t30=False,
            ):
                recorded_tiers.append("GREEN")

        # 3. BLUE: Observation tier (EV 0.5%..3.0%, odds <= 3.00, flat 100 virtual stake)
        if 0.005 <= ev < min_ev_green and odds <= max_odds:
            if _upsert_shadow_row(
                conn,
                {
                    "match_id": match_id,
                    "tier": "BLUE",
                    "tipoff_utc": tipoff_utc,
                    "recorded_utc": recorded_utc,
                    "mins_to_tipoff": float(mins_to_tipoff),
                    "home_team": home_team,
                    "away_team": away_team,
                    "side": side,
                    "target_book": book,
                    "p_sharp": prob,
                    "odds_recorded": odds,
                    "ev_recorded": round(ev, 5),
                    "stake_amt": 100.0,
                },
                update_if_near_t30=True,
            ):
                recorded_tiers.append("BLUE")

    return recorded_tiers


def settle_shadow_ledger(conn: sqlite3.Connection) -> int:
    """
    Settle all OPEN shadow_daily_ledger rows whose match now has matches.home_win,
    and compute CLV against the closest pre-game sharp (Pinnacle preferred) closing line.
    """
    ensure_shadow_tables(conn)
    pending = conn.execute(
        """
        SELECT s.match_id, s.tier, s.side, s.odds_recorded, s.stake_amt, m.home_win
          FROM shadow_daily_ledger s
          JOIN matches m ON s.match_id = m.match_id
         WHERE s.status = 'OPEN'
           AND m.home_win IS NOT NULL
        """
    ).fetchall()

    settled = 0
    with conn:
        for r in pending:
            odds = float(r["odds_recorded"])
            stake = float(r["stake_amt"])
            hw = int(r["home_win"])
            won = (r["side"] == "home" and hw == 1) or (r["side"] == "away" and hw == 0)
            status = "WON" if won else "LOST"
            pnl = round(stake * (odds - 1.0) if won else -stake, 2)

            # Closing Pinnacle (or sharp) line for CLV
            close_row = conn.execute(
                """
                SELECT odds_home, odds_away
                  FROM odds_snapshots
                 WHERE match_id = ?
                   AND market_type = 'h2h'
                   AND book_tier = 'sharp'
                   AND is_suspended = 0
                 ORDER BY CASE WHEN bookmaker = 'pinnacle' THEN 0 ELSE 1 END ASC,
                          mins_to_tipoff ASC,
                          captured_utc DESC
                 LIMIT 1
                """,
                (r["match_id"],),
            ).fetchone()
            p_close_side = None
            clv_pct = None
            if close_row is not None:
                dv = devig_two_way(float(close_row["odds_home"]), float(close_row["odds_away"]))
                p_close_side = dv["p_power"] if r["side"] == "home" else (1.0 - dv["p_power"])
                clv_pct = float(p_close_side * odds - 1.0)

            conn.execute(
                """
                UPDATE shadow_daily_ledger
                   SET status        = ?,
                       pnl_amt       = ?,
                       p_close_devig = ?,
                       clv_pct       = ?
                 WHERE match_id = ? AND tier = ?
                """,
                (status, pnl, p_close_side, clv_pct, r["match_id"], r["tier"]),
            )
            settled += 1
    logger.info("Settled %d shadow_daily_ledger rows.", settled)
    return settled


def export_daily_review_csv(
    conn: sqlite3.Connection,
    out_path: str | Path = "data/daily_review_ledger.csv",
) -> Path:
    """Export shadow_daily_ledger to a clean CSV for offline review & Release backup."""
    ensure_shadow_tables(conn)
    df = pd.read_sql_query(
        """
        SELECT s.*, m.home_score, m.away_score, m.home_win
          FROM shadow_daily_ledger s
          LEFT JOIN matches m ON s.match_id = m.match_id
         ORDER BY s.tipoff_utc DESC, s.tier ASC
        """,
        conn,
    )
    if not df.empty:
        df["home_team_zh"] = df["home_team"].apply(to_chinese_team_name)
        df["away_team_zh"] = df["away_team"].apply(to_chinese_team_name)
    target = Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(target, index=False, encoding="utf-8-sig")
    logger.info("Exported %d shadow review rows to %s", len(df), target)
    return target
