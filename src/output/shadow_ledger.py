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

import json
import logging
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.stats import norm

from src.input.devig import devig_two_way
from src.input.nba_schedule_sync import to_chinese_team_name

# Calibrated offline on 957 real NBA multi-line games (zero-leakage Expanding OOS)
DEFAULT_ST_PROXY_SIGMA: dict[str, float] = {
    "spreads": 14.20,
    "totals": 17.85,
}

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

CREATE TABLE IF NOT EXISTS shadow_st_proxy_ledger (
    match_id           TEXT NOT NULL,
    market_type        TEXT NOT NULL CHECK(market_type IN ('spreads','totals')),
    tipoff_utc         TEXT NOT NULL,
    recorded_utc       TEXT NOT NULL,
    entry_captured_utc TEXT NOT NULL,
    mins_to_tipoff     REAL NOT NULL,
    home_team          TEXT NOT NULL,
    away_team          TEXT NOT NULL,
    pin_main_line      REAL NOT NULL,
    soft_main_line     REAL NOT NULL,
    side               TEXT NOT NULL CHECK(side IN ('home','away','over','under')),
    target_book        TEXT NOT NULL,
    p_proxy            REAL NOT NULL,
    sigma_used         REAL NOT NULL,
    odds_recorded      REAL NOT NULL,
    ev_recorded        REAL NOT NULL,
    stake_amt          REAL NOT NULL,
    kelly_stake_pct    REAL NOT NULL DEFAULT 0.0,
    kelly_stake_amt    REAL NOT NULL DEFAULT 0.0,
    status             TEXT NOT NULL DEFAULT 'OPEN' CHECK(status IN ('OPEN','WON','LOST','PUSH','VOID')),
    pnl_amt            REAL,
    kelly_pnl_amt      REAL,
    bankroll_after     REAL,
    p_close_devig      REAL,
    clv_pct            REAL,
    close_tier         TEXT,
    actual_odds        REAL,
    slippage_bps       REAL,
    logged_at_utc      TEXT,
    PRIMARY KEY (match_id, market_type)
);

CREATE TABLE IF NOT EXISTS shadow_sporttery_ledger (
    ticket_id         TEXT PRIMARY KEY,
    sale_date_bj      TEXT NOT NULL,
    ticket_type       TEXT NOT NULL CHECK(ticket_type IN ('SINGLE','PARLAY_2X1','MIRROR_BEST_2X1')),
    recorded_utc      TEXT NOT NULL,
    sell_end_bj       TEXT,
    legs_json         TEXT NOT NULL,
    combined_odds     REAL NOT NULL,
    combined_prob     REAL NOT NULL,
    ticket_ev         REAL NOT NULL,
    verify_flag       TEXT,
    stake_amt         REAL NOT NULL,
    bankroll_after    REAL,
    status            TEXT NOT NULL DEFAULT 'OPEN' CHECK(status IN ('OPEN','WON','LOST','PUSH','VOID')),
    pnl_amt           REAL,
    p_close_combined  REAL,
    clv_pct           REAL,
    close_tier        TEXT
);
"""

ST_PROXY_INITIAL_BANKROLL = 10000.0
ST_PROXY_KELLY_FRACTION = 0.125
ST_PROXY_MAX_SINGLE_PCT = 0.015
ST_PROXY_MAX_DAILY_PCT = 0.080

_ST_PROXY_MIGRATION_COLS: tuple[tuple[str, str], ...] = (
    ("kelly_stake_pct", "REAL NOT NULL DEFAULT 0.0"),
    ("kelly_stake_amt", "REAL NOT NULL DEFAULT 0.0"),
    ("kelly_pnl_amt", "REAL"),
    ("bankroll_after", "REAL"),
    ("actual_odds", "REAL"),
    ("slippage_bps", "REAL"),
    ("logged_at_utc", "TEXT"),
)


def _migrate_st_proxy_columns(conn: sqlite3.Connection) -> None:
    """Backward-compatible SQLite migration: add missing columns without touching existing rows."""
    existing = {
        str(row[1])
        for row in conn.execute("PRAGMA table_info(shadow_st_proxy_ledger);").fetchall()
    }
    for col_name, col_def in _ST_PROXY_MIGRATION_COLS:
        if col_name not in existing:
            conn.execute(f"ALTER TABLE shadow_st_proxy_ledger ADD COLUMN {col_name} {col_def};")


def ensure_shadow_tables(conn: sqlite3.Connection) -> None:
    conn.executescript(SHADOW_DDL)
    _migrate_st_proxy_columns(conn)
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


# ---------------------------------------------------------------------------
# Isolated Spreads & Totals Main-Line-Only Proxy Shadow Ledger
# ---------------------------------------------------------------------------

def _st_cond_win_prob(mu: float, sigma: float, threshold: float, is_integer: bool) -> float:
    """Conditional P(Y > threshold | Y != threshold) with +/-0.5 continuity correction on integer lines."""
    if not is_integer:
        return float(np.clip(1.0 - norm.cdf((threshold - mu) / sigma), 1e-6, 1.0 - 1e-6))
    p_win = float(1.0 - norm.cdf((threshold + 0.5 - mu) / sigma))
    p_loss = float(norm.cdf((threshold - 0.5 - mu) / sigma))
    denom = p_win + p_loss
    if denom <= 1e-12:
        return 0.5
    return float(np.clip(p_win / denom, 1e-6, 1.0 - 1e-6))


def compute_main_line_proxy_prob(
    market_type: str,
    l_pin: float,
    p_pin_first: float,
    l_soft: float,
    sigma_hist: float | None = None,
) -> float:
    """
    Convert Pinnacle's single main line (l_pin, p_pin_first) into an arbitrage-free
    conditional win probability at a nearby soft-book main line l_soft.
    """
    p_clamped = float(np.clip(p_pin_first, 1e-5, 1.0 - 1e-5))
    if abs(l_soft - l_pin) < 1e-9:
        return p_clamped

    sig = float(sigma_hist if sigma_hist is not None else DEFAULT_ST_PROXY_SIGMA.get(market_type, 15.0))
    sig = max(sig, 1.0)
    t_pin = -float(l_pin) if market_type == "spreads" else float(l_pin)
    t_soft = -float(l_soft) if market_type == "spreads" else float(l_soft)
    pin_is_int = abs(t_pin - round(t_pin)) < 1e-6
    soft_is_int = abs(t_soft - round(t_soft)) < 1e-6

    if not pin_is_int:
        mu = t_pin + sig * float(norm.ppf(p_clamped))
    else:
        mu = float(
            brentq(
                lambda m: _st_cond_win_prob(m, sig, t_pin, True) - p_clamped,
                t_pin - 6.0 * sig,
                t_pin + 6.0 * sig,
                xtol=1e-9,
                maxiter=100,
            )
        )
    return _st_cond_win_prob(mu, sig, t_soft, soft_is_int)


def get_st_proxy_bankroll(
    conn: sqlite3.Connection,
    initial_bankroll: float = ST_PROXY_INITIAL_BANKROLL,
) -> float:
    """Return Account #2 isolated virtual bankroll (initial 10,000 + settled Kelly PnL)."""
    ensure_shadow_tables(conn)
    row = conn.execute(
        """
        SELECT COALESCE(SUM(kelly_pnl_amt), 0.0) AS tot_pnl
          FROM shadow_st_proxy_ledger
         WHERE status IN ('WON', 'LOST', 'PUSH')
           AND kelly_pnl_amt IS NOT NULL
        """
    ).fetchone()
    pnl = float(row["tot_pnl"]) if row and row["tot_pnl"] is not None else 0.0
    return max(0.0, float(initial_bankroll) + pnl)


def get_st_proxy_daily_exposure_pct(
    conn: sqlite3.Connection,
    utc_date_str: str,
    bankroll: float,
) -> float:
    """Return Account #2 total Kelly stake percentage already committed on UTC date YYYY-MM-DD."""
    ensure_shadow_tables(conn)
    if bankroll <= 1e-9:
        return 1.0
    row = conn.execute(
        """
        SELECT COALESCE(SUM(kelly_stake_amt), 0.0) AS day_stake
          FROM shadow_st_proxy_ledger
         WHERE recorded_utc LIKE ?
           AND status != 'VOID'
        """,
        (f"{utc_date_str[:10]}%",),
    ).fetchone()
    day_stake = float(row["day_stake"]) if row and row["day_stake"] is not None else 0.0
    return float(day_stake / bankroll)


def record_st_proxy_shadow_with_detail(
    conn: sqlite3.Connection,
    *,
    match_id: str,
    tipoff_utc: str,
    recorded_utc: str,
    mins_to_tipoff: float,
    home_team: str,
    away_team: str,
    online_market_df: pd.DataFrame,
    market_type: str,
    min_ev: float = 0.020,
    max_ev: float = 0.120,
    max_odds: float = 3.00,
    max_line_diff: float = 2.0,
    flat_stake: float = 100.0,
    initial_bankroll: float = ST_PROXY_INITIAL_BANKROLL,
    kelly_fraction: float = ST_PROXY_KELLY_FRACTION,
    max_single_pct: float = ST_PROXY_MAX_SINGLE_PCT,
    max_daily_pct: float = ST_PROXY_MAX_DAILY_PCT,
) -> dict[str, Any] | None:
    """
    Record at most ONE virtual simulation bet per (match_id, market_type) in `shadow_st_proxy_ledger`
    using the T-15m Main-Line-Only Proxy (Rule B: EV 2%..12%, odds <= 3.00, |L_soft - L_pin| <= 2.0).

    Tracks BOTH flat stake (100) and isolated Account #2 1/8 Kelly stake (single <=1.5%, daily <=8.0%).
    STRICT ISOLATION: NEVER writes to paper_ledger, NEVER affects H2H circuit breakers.
    Returns the newly inserted record dict if inserted, else None.
    """
    if market_type not in ("spreads", "totals"):
        return None
    if not (5.0 <= mins_to_tipoff <= 30.0):
        return None
    if online_market_df is None or online_market_df.empty:
        return None

    ensure_shadow_tables(conn)
    df_valid = online_market_df[online_market_df["line_value"].notna()].copy()
    if df_valid.empty:
        return None

    pin_df = df_valid[df_valid["bookmaker"] == "pinnacle"]
    if pin_df.empty:
        return None
    pin_df = pin_df.assign(_bal=(pin_df["odds_home"] - pin_df["odds_away"]).abs())
    pin_row = pin_df.sort_values(["_bal", "captured_utc"], ascending=[True, False]).iloc[0]
    l_pin = float(pin_row["line_value"])
    p_pin_first = float(devig_two_way(float(pin_row["odds_home"]), float(pin_row["odds_away"]))["p_power"])
    pin_cap_ts = pd.Timestamp(pin_row["captured_utc"])

    soft_df = df_valid[df_valid["book_tier"] == "soft"]
    if soft_df.empty:
        return None

    sigma_used = float(DEFAULT_ST_PROXY_SIGMA[market_type])
    side_names = ("home", "away") if market_type == "spreads" else ("over", "under")

    best_cand: dict[str, Any] | None = None
    best_ev = -1e9

    for bm, grp in soft_df.groupby("bookmaker", sort=False):
        g = grp.assign(_bal=(grp["odds_home"] - grp["odds_away"]).abs())
        s_row = g.sort_values(["_bal", "captured_utc"], ascending=[True, False]).iloc[0]
        l_soft = float(s_row["line_value"])
        if abs(l_soft - l_pin) > max_line_diff + 1e-6:
            continue
        p_first = compute_main_line_proxy_prob(market_type, l_pin, p_pin_first, l_soft, sigma_used)
        p_second = 1.0 - p_first
        o_first = float(s_row["odds_home"])
        o_second = float(s_row["odds_away"])
        s_cap_ts = pd.Timestamp(s_row["captured_utc"])
        entry_cap_ts = max(pin_cap_ts, s_cap_ts)
        entry_cap_iso = (
            entry_cap_ts.tz_convert("UTC").strftime("%Y-%m-%dT%H:%M:%SZ")
            if entry_cap_ts.tzinfo
            else entry_cap_ts.strftime("%Y-%m-%dT%H:%M:%SZ")
        )

        for sname, pm, o_exec in ((side_names[0], p_first, o_first), (side_names[1], p_second, o_second)):
            ev = pm * o_exec - 1.0
            if min_ev <= ev <= max_ev and o_exec <= max_odds and ev > best_ev:
                best_ev = ev
                best_cand = {
                    "match_id": match_id,
                    "market_type": market_type,
                    "tipoff_utc": tipoff_utc,
                    "recorded_utc": recorded_utc,
                    "entry_captured_utc": entry_cap_iso,
                    "mins_to_tipoff": float(mins_to_tipoff),
                    "home_team": home_team,
                    "away_team": away_team,
                    "pin_main_line": l_pin,
                    "soft_main_line": l_soft,
                    "side": sname,
                    "target_book": str(bm),
                    "p_proxy": float(pm),
                    "sigma_used": sigma_used,
                    "odds_recorded": o_exec,
                    "ev_recorded": float(ev),
                    "stake_amt": float(flat_stake),
                }

    if best_cand is None:
        return None

    # Compute Account #2 isolated 1/8 Kelly stake with single <=1.5% & daily <=8.0% caps
    acct2_bankroll = get_st_proxy_bankroll(conn, initial_bankroll=initial_bankroll)
    day_used_pct = get_st_proxy_daily_exposure_pct(conn, recorded_utc[:10], acct2_bankroll)
    rem_daily_pct = max(0.0, float(max_daily_pct) - day_used_pct)
    full_k = best_cand["ev_recorded"] / max(best_cand["odds_recorded"] - 1.0, 1e-6)
    k_pct = min(max(full_k * float(kelly_fraction), 0.0), float(max_single_pct), rem_daily_pct)
    k_amt = round(acct2_bankroll * k_pct, 2)
    best_cand["kelly_stake_pct"] = float(k_pct)
    best_cand["kelly_stake_amt"] = float(k_amt)

    with conn:
        cur = conn.execute(
            """
            INSERT OR IGNORE INTO shadow_st_proxy_ledger (
                match_id, market_type, tipoff_utc, recorded_utc, entry_captured_utc,
                mins_to_tipoff, home_team, away_team, pin_main_line, soft_main_line,
                side, target_book, p_proxy, sigma_used, odds_recorded, ev_recorded,
                stake_amt, kelly_stake_pct, kelly_stake_amt, status
            )
            VALUES (
                :match_id, :market_type, :tipoff_utc, :recorded_utc, :entry_captured_utc,
                :mins_to_tipoff, :home_team, :away_team, :pin_main_line, :soft_main_line,
                :side, :target_book, :p_proxy, :sigma_used, :odds_recorded, :ev_recorded,
                :stake_amt, :kelly_stake_pct, :kelly_stake_amt, 'OPEN'
            )
            """,
            best_cand,
        )
    return best_cand if cur.rowcount > 0 else None


def record_st_proxy_shadow_for_match(
    conn: sqlite3.Connection,
    **kwargs: Any,
) -> bool:
    """Boolean wrapper around record_st_proxy_shadow_with_detail() for backward compatibility."""
    return record_st_proxy_shadow_with_detail(conn, **kwargs) is not None


def log_st_proxy_slippage(
    conn: sqlite3.Connection,
    match_id: str,
    market_type: str,
    actual_odds: float,
) -> dict[str, float]:
    """
    Record user-observed live fill odds on Account #2 and compute slippage in basis points:
        slippage_bps = (odds_recorded - actual_odds) / odds_recorded * 10000
    """
    ensure_shadow_tables(conn)
    row = conn.execute(
        """
        SELECT odds_recorded
          FROM shadow_st_proxy_ledger
         WHERE match_id = ? AND market_type = ?
        """,
        (match_id, market_type),
    ).fetchone()
    if row is None:
        raise ValueError(f"shadow_st_proxy_ledger row not found: ({match_id}, {market_type})")
    o_rec = float(row["odds_recorded"])
    o_act = float(actual_odds)
    slip_bps = float((o_rec - o_act) / max(o_rec, 1e-9) * 10000.0)
    now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    with conn:
        conn.execute(
            """
            UPDATE shadow_st_proxy_ledger
               SET actual_odds   = ?,
                   slippage_bps  = ?,
                   logged_at_utc = ?
             WHERE match_id = ? AND market_type = ?
            """,
            (o_act, slip_bps, now_iso, match_id, market_type),
        )
    return {"odds_recorded": o_rec, "actual_odds": o_act, "slippage_bps": round(slip_bps, 2)}


def settle_st_proxy_shadow_ledger(
    conn: sqlite3.Connection,
    *,
    initial_bankroll: float = ST_PROXY_INITIAL_BANKROLL,
) -> int:
    """
    Settle OPEN `shadow_st_proxy_ledger` rows against completed NBA final scores.

    CRITICAL INTEGRITY RULES:
    1. Integer-line Push settles as status='PUSH', pnl_amt=0.0, kelly_pnl_amt=0.0 (refund).
    2. Updates both flat PnL and Account #2 compounding 1/8 Kelly PnL & bankroll_after.
    3. Anti-Fake-CLV Guard: ONLY computes CLV when a pre-game Pinnacle snapshot exists
       with captured_utc STRICTLY LATER than entry_captured_utc (`captured_utc > entry_captured_utc`).
       If no later closing snapshot exists, forces p_close_devig=NULL, clv_pct=NULL,
       close_tier='single_snapshot_no_close' (NEVER self-validates entry snapshot as close!).
    """
    ensure_shadow_tables(conn)
    pending = conn.execute(
        """
        SELECT s.*, m.home_score, m.away_score
          FROM shadow_st_proxy_ledger s
          JOIN matches m ON s.match_id = m.match_id
         WHERE s.status = 'OPEN'
           AND m.home_score IS NOT NULL
           AND m.away_score IS NOT NULL
         ORDER BY s.tipoff_utc ASC, s.recorded_utc ASC
        """
    ).fetchall()

    running_bankroll = get_st_proxy_bankroll(conn, initial_bankroll=initial_bankroll)
    settled = 0
    with conn:
        for r in pending:
            mtype = str(r["market_type"])
            side = str(r["side"])
            l_soft = float(r["soft_main_line"])
            hs = int(r["home_score"])
            aws = int(r["away_score"])
            stake = float(r["stake_amt"])
            k_stake = float(r["kelly_stake_amt"] or 0.0)
            odds = float(r["odds_recorded"])
            sigma_used = float(r["sigma_used"])

            if mtype == "spreads":
                margin = (hs + l_soft) - aws
                is_first = side == "home"
            else:
                margin = (hs + aws) - l_soft
                is_first = side == "over"

            if abs(margin) < 1e-9:
                status = "PUSH"
                pnl = 0.0
                k_pnl = 0.0
            else:
                won = (margin > 0.0) if is_first else (margin < 0.0)
                status = "WON" if won else "LOST"
                pnl = stake * (odds - 1.0) if won else -stake
                k_pnl = k_stake * (odds - 1.0) if won else -k_stake

            running_bankroll = round(running_bankroll + k_pnl, 2)

            # Anti-Fake-CLV Guard: require Pinnacle snapshot STRICTLY AFTER entry_captured_utc
            close_row = conn.execute(
                """
                SELECT captured_utc, line_value, odds_home, odds_away
                  FROM odds_snapshots
                 WHERE match_id = ?
                   AND market_type = ?
                   AND bookmaker = 'pinnacle'
                   AND is_suspended = 0
                   AND line_value IS NOT NULL
                   AND captured_utc > ?
                 ORDER BY mins_to_tipoff ASC, captured_utc DESC
                 LIMIT 1
                """,
                (r["match_id"], mtype, str(r["entry_captured_utc"])),
            ).fetchone()

            p_close_side: float | None = None
            clv_pct: float | None = None
            if close_row is None:
                close_tier = "single_snapshot_no_close"
            else:
                l_close = float(close_row["line_value"])
                p_close_first = float(
                    devig_two_way(float(close_row["odds_home"]), float(close_row["odds_away"]))["p_power"]
                )
                if abs(l_close - l_soft) < 1e-6:
                    p_close_side = p_close_first if is_first else (1.0 - p_close_first)
                    clv_pct = float(p_close_side * odds - 1.0)
                    close_tier = "exact_close"
                elif abs(l_close - l_soft) <= 2.0 + 1e-6:
                    p_first_prox = compute_main_line_proxy_prob(mtype, l_close, p_close_first, l_soft, sigma_used)
                    p_close_side = p_first_prox if is_first else (1.0 - p_first_prox)
                    clv_pct = float(p_close_side * odds - 1.0)
                    close_tier = "proxy_close"
                else:
                    close_tier = "unmatched"

            conn.execute(
                """
                UPDATE shadow_st_proxy_ledger
                   SET status         = ?,
                       pnl_amt        = ?,
                       kelly_pnl_amt  = ?,
                       bankroll_after = ?,
                       p_close_devig  = ?,
                       clv_pct        = ?,
                       close_tier     = ?
                 WHERE match_id = ? AND market_type = ?
                """,
                (status, pnl, round(k_pnl, 2), running_bankroll, p_close_side, clv_pct, close_tier, r["match_id"], mtype),
            )
            settled += 1
    logger.info("Settled %d shadow_st_proxy_ledger rows (Account #2 bankroll=%.2f).", settled, running_bankroll)
    return settled


def export_st_proxy_review_csv(
    conn: sqlite3.Connection,
    out_path: str | Path = "data/st_proxy_review_ledger.csv",
) -> Path:
    """Export isolated Account #2 (spreads/totals proxy) ledger to CSV for post-game review."""
    ensure_shadow_tables(conn)
    df = pd.read_sql_query(
        """
        SELECT s.*, m.home_score, m.away_score
          FROM shadow_st_proxy_ledger s
          LEFT JOIN matches m ON s.match_id = m.match_id
         ORDER BY s.tipoff_utc DESC, s.market_type ASC
        """,
        conn,
    )
    if not df.empty:
        df["home_team_zh"] = df["home_team"].apply(to_chinese_team_name)
        df["away_team_zh"] = df["away_team"].apply(to_chinese_team_name)
    target = Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(target, index=False, encoding="utf-8-sig")
    logger.info("Exported %d S/T proxy shadow rows to %s", len(df), target)
    return target


# ---------------------------------------------------------------------------
# Isolated China Sports Lottery (竞彩篮球 22:00) Shadow Simulation Ledger
# ---------------------------------------------------------------------------

SPORTTERY_INITIAL_BANKROLL = 10000.0
SPORTTERY_KELLY_FRACTION = 0.125
SPORTTERY_MAX_SINGLE_PCT = 0.015       # 1.5% cap = 150 RMB on 10,000 bankroll
SPORTTERY_MAX_LINE_DIFF = 5.5          # Widened to capture 3~5pt injury line-lag against 12.5% vig
SPORTTERY_HIGH_EV_VERIFY_THR = 0.15    # >15% EV flagged CHECK_INJURY_OR_TYPO instead of silently dropped
SPORTTERY_SINGLE_MIN_EV = 0.020        # Single-game (单固) threshold: >= +2.0%
SPORTTERY_PARLAY_MIN_LEG_EV = 0.000    # 2x1 parlay leg floor: both legs >= 0.0%
SPORTTERY_PARLAY_MIN_EV = 0.030        # 2x1 parlay combined EV: >= +3.0%
SPORTTERY_MIRROR_STAKE = 100.0         # Daily mirror control group fixed flat stake


def round_down_2yuan(raw_amt: float) -> int:
    """China Sports Lottery ticket stake MUST be an integer multiple of 2 RMB, rounded DOWN."""
    return max(2, int(float(raw_amt) // 2.0) * 2)


def get_sporttery_bankroll(
    conn: sqlite3.Connection,
    initial_bankroll: float = SPORTTERY_INITIAL_BANKROLL,
) -> float:
    """Return isolated Sporttery virtual bankroll (ONLY SINGLE & PARLAY_2X1; excludes MIRROR control)."""
    ensure_shadow_tables(conn)
    row = conn.execute(
        """
        SELECT COALESCE(SUM(pnl_amt), 0.0) AS tot_pnl
          FROM shadow_sporttery_ledger
         WHERE ticket_type IN ('SINGLE', 'PARLAY_2X1')
           AND status IN ('WON', 'LOST', 'PUSH')
           AND pnl_amt IS NOT NULL
        """
    ).fetchone()
    pnl = float(row["tot_pnl"]) if row and row["tot_pnl"] is not None else 0.0
    return max(0.0, float(initial_bankroll) + pnl)


def evaluate_sporttery_legs(
    sporttery_matches: list[dict[str, Any]],
    pin_anchors: dict[tuple[str, str], dict[str, Any]],
    *,
    max_line_diff: float = SPORTTERY_MAX_LINE_DIFF,
    high_ev_verify_thr: float = SPORTTERY_HIGH_EV_VERIFY_THR,
) -> list[dict[str, Any]]:
    """
    Evaluate all available Sporttery legs (mnl/hdc/hilo) against 21:40 Pinnacle main lines
    using arbitrage-free compute_main_line_proxy_prob() up to |L_sporttery - L_pin| <= 5.5 pts.

    pin_anchors key: (home_canon, away_canon) -> {
        "match_id": str, "tipoff_utc": str,
        "h2h": {"p_home": float},
        "spreads": {"line": float, "p_home": float},
        "totals": {"line": float, "p_over": float},
    }
    """
    legs: list[dict[str, Any]] = []
    for sm in sporttery_matches:
        h_c = str(sm.get("home_team") or "")
        a_c = str(sm.get("away_team") or "")
        anchor = pin_anchors.get((h_c, a_c))
        if not anchor:
            continue
        mid = str(anchor.get("match_id") or f"ST:{a_c}@{h_c}")
        tip_iso = str(anchor.get("tipoff_utc") or "")
        sell_end = str(sm.get("sell_end_bj") or "")

        # 1. Moneyline (mnl)
        if anchor.get("h2h") and sm.get("ml_home") and sm.get("ml_away"):
            p_h = float(anchor["h2h"]["p_home"])
            for side, pm, odds in (("home", p_h, float(sm["ml_home"])), ("away", 1.0 - p_h, float(sm["ml_away"]))):
                ev = pm * odds - 1.0
                legs.append(
                    {
                        "match_id": mid,
                        "tipoff_utc": tip_iso,
                        "home_team": h_c,
                        "away_team": a_c,
                        "sell_end_bj": sell_end,
                        "market_type": "h2h",
                        "side": side,
                        "sporttery_line": None,
                        "pin_line_2140": None,
                        "sporttery_odds": odds,
                        "p_proxy_2140": round(pm, 6),
                        "leg_ev": round(ev, 6),
                        "single_allowed": bool(sm.get("mnl_single", False)),
                        "verify_flag": "CHECK_INJURY_OR_TYPO" if ev > high_ev_verify_thr else None,
                    }
                )

        # 2. Spreads (hdc)
        if anchor.get("spreads") and sm.get("hdc_line_home") is not None and sm.get("hdc_home") and sm.get("hdc_away"):
            l_pin = float(anchor["spreads"]["line"])
            p_pin_h = float(anchor["spreads"]["p_home"])
            l_st = float(sm["hdc_line_home"])
            if abs(l_st - l_pin) <= max_line_diff + 1e-6:
                p_h = compute_main_line_proxy_prob("spreads", l_pin, p_pin_h, l_st, DEFAULT_ST_PROXY_SIGMA["spreads"])
                for side, pm, odds in (("home", p_h, float(sm["hdc_home"])), ("away", 1.0 - p_h, float(sm["hdc_away"]))):
                    ev = pm * odds - 1.0
                    legs.append(
                        {
                            "match_id": mid,
                            "tipoff_utc": tip_iso,
                            "home_team": h_c,
                            "away_team": a_c,
                            "sell_end_bj": sell_end,
                            "market_type": "spreads",
                            "side": side,
                            "sporttery_line": l_st,
                            "pin_line_2140": l_pin,
                            "sporttery_odds": odds,
                            "p_proxy_2140": round(pm, 6),
                            "leg_ev": round(ev, 6),
                            "single_allowed": bool(sm.get("hdc_single", False)),
                            "verify_flag": "CHECK_INJURY_OR_TYPO" if ev > high_ev_verify_thr else None,
                        }
                    )

        # 3. Totals (hilo)
        if anchor.get("totals") and sm.get("hilo_line") is not None and sm.get("hilo_over") and sm.get("hilo_under"):
            l_pin = float(anchor["totals"]["line"])
            p_pin_o = float(anchor["totals"]["p_over"])
            l_st = float(sm["hilo_line"])
            if abs(l_st - l_pin) <= max_line_diff + 1e-6:
                p_o = compute_main_line_proxy_prob("totals", l_pin, p_pin_o, l_st, DEFAULT_ST_PROXY_SIGMA["totals"])
                for side, pm, odds in (("over", p_o, float(sm["hilo_over"])), ("under", 1.0 - p_o, float(sm["hilo_under"]))):
                    ev = pm * odds - 1.0
                    legs.append(
                        {
                            "match_id": mid,
                            "tipoff_utc": tip_iso,
                            "home_team": h_c,
                            "away_team": a_c,
                            "sell_end_bj": sell_end,
                            "market_type": "totals",
                            "side": side,
                            "sporttery_line": l_st,
                            "pin_line_2140": l_pin,
                            "sporttery_odds": odds,
                            "p_proxy_2140": round(pm, 6),
                            "leg_ev": round(ev, 6),
                            "single_allowed": bool(sm.get("hilo_single", False)),
                            "verify_flag": "CHECK_INJURY_OR_TYPO" if ev > high_ev_verify_thr else None,
                        }
                    )

    return legs


def record_sporttery_tickets(
    conn: sqlite3.Connection,
    *,
    sale_date_bj: str,
    evaluated_legs: list[dict[str, Any]],
    recorded_utc: str,
    initial_bankroll: float = SPORTTERY_INITIAL_BANKROLL,
) -> list[dict[str, Any]]:
    """
    Build & persist isolated Sporttery tickets into `shadow_sporttery_ledger`:
      1. SINGLE:          single_allowed=True & leg_ev >= +2.0% (best leg per match+market)
      2. PARLAY_2X1:      2 distinct matches, both leg_ev >= 0.0% & combined EV >= +3.0% (best pair)
      3. MIRROR_BEST_2X1: daily highest-EV 2x1 parlay across distinct matches (fixed 100 RMB control)

    Stake rule for SINGLE & PARLAY_2X1: 1/8 Kelly capped at 1.5% of Sporttery bankroll,
    strictly rounded DOWN to integer multiple of 2 RMB (max(2, int(raw // 2) * 2)).
    Returns list of newly inserted ticket dicts.
    """
    ensure_shadow_tables(conn)
    if not evaluated_legs:
        return []

    bankroll = get_sporttery_bankroll(conn, initial_bankroll=initial_bankroll)
    to_insert: list[dict[str, Any]] = []

    def _kelly_2yuan_stake(ev: float, odds: float) -> float:
        full_k = ev / max(odds - 1.0, 1e-6)
        pct = min(max(full_k * SPORTTERY_KELLY_FRACTION, 0.0), SPORTTERY_MAX_SINGLE_PCT)
        return float(round_down_2yuan(bankroll * pct))

    # 1. SINGLE tickets (best leg per match_id + market_type)
    single_by_key: dict[tuple[str, str], dict[str, Any]] = {}
    for leg in evaluated_legs:
        if leg["single_allowed"] and leg["leg_ev"] >= SPORTTERY_SINGLE_MIN_EV:
            k = (leg["match_id"], leg["market_type"])
            if k not in single_by_key or leg["leg_ev"] > single_by_key[k]["leg_ev"]:
                single_by_key[k] = leg

    for (mid, mtype), leg in single_by_key.items():
        odds = float(leg["sporttery_odds"])
        prob = float(leg["p_proxy_2140"])
        ev = float(leg["leg_ev"])
        to_insert.append(
            {
                "ticket_id": f"{sale_date_bj}:SINGLE:{mid}:{mtype}",
                "sale_date_bj": sale_date_bj,
                "ticket_type": "SINGLE",
                "recorded_utc": recorded_utc,
                "sell_end_bj": leg.get("sell_end_bj", ""),
                "legs": [leg],
                "legs_json": json.dumps([leg], ensure_ascii=False),
                "combined_odds": round(odds, 4),
                "combined_prob": round(prob, 6),
                "ticket_ev": round(ev, 6),
                "verify_flag": leg.get("verify_flag"),
                "stake_amt": _kelly_2yuan_stake(ev, odds),
            }
        )

    # Best leg per distinct match for 2x1 parlay construction
    best_leg_per_match: dict[str, dict[str, Any]] = {}
    for leg in evaluated_legs:
        mid = leg["match_id"]
        if mid not in best_leg_per_match or leg["leg_ev"] > best_leg_per_match[mid]["leg_ev"]:
            best_leg_per_match[mid] = leg

    match_legs = sorted(best_leg_per_match.values(), key=lambda x: x["leg_ev"], reverse=True)
    if len(match_legs) >= 2:
        l1, l2 = match_legs[0], match_legs[1]
        c_odds = float(l1["sporttery_odds"]) * float(l2["sporttery_odds"])
        c_prob = float(l1["p_proxy_2140"]) * float(l2["p_proxy_2140"])
        c_ev = c_prob * c_odds - 1.0
        v_flag = (
            "CHECK_INJURY_OR_TYPO"
            if (l1.get("verify_flag") or l2.get("verify_flag") or c_ev > SPORTTERY_HIGH_EV_VERIFY_THR)
            else None
        )
        sell_end = min(x for x in (l1.get("sell_end_bj", ""), l2.get("sell_end_bj", "")) if x) if (
            l1.get("sell_end_bj") or l2.get("sell_end_bj")
        ) else ""

        # 2. PARLAY_2X1 (both legs >= 0% & combined EV >= +3.0%)
        if (
            l1["leg_ev"] >= SPORTTERY_PARLAY_MIN_LEG_EV
            and l2["leg_ev"] >= SPORTTERY_PARLAY_MIN_LEG_EV
            and c_ev >= SPORTTERY_PARLAY_MIN_EV
        ):
            to_insert.append(
                {
                    "ticket_id": f"{sale_date_bj}:PARLAY_2X1:{l1['match_id']}+{l2['match_id']}",
                    "sale_date_bj": sale_date_bj,
                    "ticket_type": "PARLAY_2X1",
                    "recorded_utc": recorded_utc,
                    "sell_end_bj": sell_end,
                    "legs": [l1, l2],
                    "legs_json": json.dumps([l1, l2], ensure_ascii=False),
                    "combined_odds": round(c_odds, 4),
                    "combined_prob": round(c_prob, 6),
                    "ticket_ev": round(c_ev, 6),
                    "verify_flag": v_flag,
                    "stake_amt": _kelly_2yuan_stake(c_ev, c_odds),
                }
            )

        # 3. MIRROR_BEST_2X1 (daily control group, fixed 100 RMB, always silent)
        to_insert.append(
            {
                "ticket_id": f"{sale_date_bj}:MIRROR_BEST_2X1",
                "sale_date_bj": sale_date_bj,
                "ticket_type": "MIRROR_BEST_2X1",
                "recorded_utc": recorded_utc,
                "sell_end_bj": sell_end,
                "legs": [l1, l2],
                "legs_json": json.dumps([l1, l2], ensure_ascii=False),
                "combined_odds": round(c_odds, 4),
                "combined_prob": round(c_prob, 6),
                "ticket_ev": round(c_ev, 6),
                "verify_flag": v_flag,
                "stake_amt": SPORTTERY_MIRROR_STAKE,
            }
        )

    inserted: list[dict[str, Any]] = []
    with conn:
        for t in to_insert:
            cur = conn.execute(
                """
                INSERT OR IGNORE INTO shadow_sporttery_ledger (
                    ticket_id, sale_date_bj, ticket_type, recorded_utc, sell_end_bj,
                    legs_json, combined_odds, combined_prob, ticket_ev, verify_flag,
                    stake_amt, status
                )
                VALUES (
                    :ticket_id, :sale_date_bj, :ticket_type, :recorded_utc, :sell_end_bj,
                    :legs_json, :combined_odds, :combined_prob, :ticket_ev, :verify_flag,
                    :stake_amt, 'OPEN'
                )
                """,
                t,
            )
            if cur.rowcount > 0:
                inserted.append(t)
    return inserted


def settle_sporttery_shadow_ledger(
    conn: sqlite3.Connection,
    *,
    initial_bankroll: float = SPORTTERY_INITIAL_BANKROLL,
) -> int:
    """
    Settle OPEN `shadow_sporttery_ledger` tickets using completed ESPN final scores in `matches`,
    and compute true closing CLV ONLY from Pinnacle pre-game snapshots strictly AFTER recorded_utc.
    """
    ensure_shadow_tables(conn)
    pending = conn.execute(
        """
        SELECT *
          FROM shadow_sporttery_ledger
         WHERE status = 'OPEN'
         ORDER BY sale_date_bj ASC, recorded_utc ASC
        """
    ).fetchall()

    running_bankroll = get_sporttery_bankroll(conn, initial_bankroll=initial_bankroll)
    settled = 0
    with conn:
        for r in pending:
            legs = json.loads(str(r["legs_json"]))
            if not legs:
                continue

            leg_outcomes: list[tuple[str, float]] = []
            all_finished = True
            for leg in legs:
                mrow = conn.execute(
                    "SELECT home_score, away_score FROM matches WHERE match_id = ?",
                    (leg["match_id"],),
                ).fetchone()
                if mrow is None or mrow["home_score"] is None or mrow["away_score"] is None:
                    all_finished = False
                    break
                hs, aws = int(mrow["home_score"]), int(mrow["away_score"])
                mtype = str(leg["market_type"])
                side = str(leg["side"])
                odds = float(leg["sporttery_odds"])
                if mtype == "h2h":
                    if hs == aws:
                        leg_outcomes.append(("PUSH", 1.0))
                    else:
                        won = (hs > aws) if side == "home" else (aws > hs)
                        leg_outcomes.append(("WON" if won else "LOST", odds))
                elif mtype == "spreads":
                    margin = (hs + float(leg["sporttery_line"])) - aws
                    if abs(margin) < 1e-9:
                        leg_outcomes.append(("PUSH", 1.0))
                    else:
                        won = (margin > 0.0) if side == "home" else (margin < 0.0)
                        leg_outcomes.append(("WON" if won else "LOST", odds))
                else:
                    margin = (hs + aws) - float(leg["sporttery_line"])
                    if abs(margin) < 1e-9:
                        leg_outcomes.append(("PUSH", 1.0))
                    else:
                        won = (margin > 0.0) if side == "over" else (margin < 0.0)
                        leg_outcomes.append(("WON" if won else "LOST", odds))

            if not all_finished:
                continue

            stake = float(r["stake_amt"])
            if any(st == "LOST" for st, _ in leg_outcomes):
                status = "LOST"
                pnl = -stake
            elif all(st == "PUSH" for st, _ in leg_outcomes):
                status = "PUSH"
                pnl = 0.0
            else:
                eff_odds = 1.0
                for st, o in leg_outcomes:
                    eff_odds *= o if st == "WON" else 1.0
                status = "WON"
                pnl = round(stake * (eff_odds - 1.0), 2)

            if str(r["ticket_type"]) in ("SINGLE", "PARLAY_2X1"):
                running_bankroll = round(running_bankroll + pnl, 2)
                b_after: float | None = running_bankroll
            else:
                b_after = None

            # Anti-Fake-CLV Guard: require strictly later pre-game Pinnacle close for EVERY leg
            p_close_prod = 1.0
            all_have_close = True
            close_tiers: list[str] = []
            for leg in legs:
                mtype = str(leg["market_type"])
                side = str(leg["side"])
                crow = conn.execute(
                    """
                    SELECT captured_utc, line_value, odds_home, odds_away
                      FROM odds_snapshots
                     WHERE match_id = ?
                       AND market_type = ?
                       AND bookmaker = 'pinnacle'
                       AND is_suspended = 0
                       AND captured_utc > ?
                     ORDER BY mins_to_tipoff ASC, captured_utc DESC
                     LIMIT 1
                    """,
                    (leg["match_id"], mtype, str(r["recorded_utc"])),
                ).fetchone()
                if crow is None:
                    all_have_close = False
                    break
                p_first = float(devig_two_way(float(crow["odds_home"]), float(crow["odds_away"]))["p_power"])
                if mtype == "h2h":
                    p_leg = p_first if side == "home" else (1.0 - p_first)
                    close_tiers.append("exact_close")
                else:
                    l_close = float(crow["line_value"])
                    l_st = float(leg["sporttery_line"])
                    if abs(l_close - l_st) < 1e-6:
                        p_leg = p_first if side in ("home", "over") else (1.0 - p_first)
                        close_tiers.append("exact_close")
                    elif abs(l_close - l_st) <= SPORTTERY_MAX_LINE_DIFF + 1e-6:
                        p_f = compute_main_line_proxy_prob(mtype, l_close, p_first, l_st, DEFAULT_ST_PROXY_SIGMA[mtype])
                        p_leg = p_f if side in ("home", "over") else (1.0 - p_f)
                        close_tiers.append("proxy_close")
                    else:
                        all_have_close = False
                        break
                p_close_prod *= p_leg

            if all_have_close:
                p_cl_comb: float | None = round(p_close_prod, 6)
                clv_pct: float | None = round(p_close_prod * float(r["combined_odds"]) - 1.0, 6)
                c_tier = "exact_close" if all(t == "exact_close" for t in close_tiers) else "proxy_close"
            else:
                p_cl_comb = None
                clv_pct = None
                c_tier = "no_closing_snapshot"

            conn.execute(
                """
                UPDATE shadow_sporttery_ledger
                   SET status           = ?,
                       pnl_amt          = ?,
                       bankroll_after   = ?,
                       p_close_combined = ?,
                       clv_pct          = ?,
                       close_tier       = ?
                 WHERE ticket_id = ?
                """,
                (status, pnl, b_after, p_cl_comb, clv_pct, c_tier, r["ticket_id"]),
            )
            settled += 1
    logger.info("Settled %d shadow_sporttery_ledger tickets.", settled)
    return settled


def export_sporttery_review_csv(
    conn: sqlite3.Connection,
    out_path: str | Path = "data/sporttery_review_ledger.csv",
) -> Path:
    """Export isolated Sporttery 22:00 simulation ledger to CSV."""
    ensure_shadow_tables(conn)
    df = pd.read_sql_query(
        "SELECT * FROM shadow_sporttery_ledger ORDER BY sale_date_bj DESC, ticket_type ASC",
        conn,
    )
    target = Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(target, index=False, encoding="utf-8-sig")
    logger.info("Exported %d Sporttery shadow tickets to %s", len(df), target)
    return target
