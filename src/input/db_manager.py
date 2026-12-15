"""
src/input/db_manager.py — Canonical SQLite WAL Schema & Deduplicated Upsert Helpers.

Implements AI_AGENT_SPEC v2.0 Section 1.2 [IN-2] + Testing-Phase Patch:
- 5 canonical tables: matches, odds_snapshots (with last_seen_utc), model_predictions,
  paper_ledger, clv_settlements
- Composite indexes on odds_snapshots
- PRAGMA journal_mode=WAL; synchronous=NORMAL; foreign_keys=ON; busy_timeout=30000
- Strict pre-game guard: mins_to_tipoff MUST BE > 0 (enforced in both Python and SQLite CHECK)
- No-change deduplicated write: UPDATE last_seen_utc when (line_value, odds_home, odds_away,
  is_suspended) is unchanged AND gap <= 1.8 * poll_interval_minutes; otherwise INSERT new row.
"""
from __future__ import annotations

import math
import os
import re
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Sequence

import pandas as pd
import yaml


DEFAULT_DB_PATH = Path("data/nba_odds_market.db")
DEFAULT_SETTINGS_PATH = Path("config/settings.yaml")

CANONICAL_DDL = """
PRAGMA journal_mode = WAL;
PRAGMA synchronous = NORMAL;
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS matches (
    match_id        TEXT PRIMARY KEY,              -- Canonical event_id
    league          TEXT NOT NULL,
    season          TEXT NOT NULL,                 -- e.g., '2026-27'
    tipoff_utc      TEXT NOT NULL,                 -- ISO-8601 UTC string 'YYYY-MM-DDTHH:MM:SSZ'
    home_team       TEXT NOT NULL,                 -- Normalized via kyleskom canonical 30-team dict
    away_team       TEXT NOT NULL,
    home_score      INTEGER,
    away_score      INTEGER,
    home_win        INTEGER                        -- Ground truth: 1=home_win, 0=away_win, NULL=pending
);

CREATE TABLE IF NOT EXISTS odds_snapshots (
    snapshot_id     INTEGER PRIMARY KEY AUTOINCREMENT,
    match_id        TEXT NOT NULL REFERENCES matches(match_id),
    captured_utc    TEXT NOT NULL,                 -- Exact UTC first-seen ingest timestamp
    last_seen_utc   TEXT NOT NULL,                 -- Latest UTC timestamp this exact quote remained alive
    mins_to_tipoff  REAL NOT NULL CHECK(mins_to_tipoff > 0),  -- (tipoff_utc - captured_utc) in minutes; MUST BE > 0
    bookmaker       TEXT NOT NULL,
    book_tier       TEXT NOT NULL CHECK(book_tier IN ('sharp','soft','target')),
    market_type     TEXT NOT NULL CHECK(market_type IN ('h2h','spreads','totals')),
    line_value      REAL,                          -- Home perspective spread (e.g., -4.5) or total line; NULL for h2h
    odds_home       REAL NOT NULL,                 -- Decimal odds (or Over for totals)
    odds_away       REAL NOT NULL,                 -- Decimal odds (or Under for totals)
    is_suspended    INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS idx_snap_match_mkt_t ON odds_snapshots (match_id, market_type, captured_utc);
CREATE INDEX IF NOT EXISTS idx_snap_tier_mtt    ON odds_snapshots (book_tier, mins_to_tipoff);

CREATE TABLE IF NOT EXISTS model_predictions (
    pred_id         INTEGER PRIMARY KEY AUTOINCREMENT,
    match_id        TEXT NOT NULL REFERENCES matches(match_id),
    decision_utc    TEXT NOT NULL,
    mins_to_tipoff  REAL NOT NULL,
    model_version   TEXT NOT NULL,
    p_sharp_power   REAL NOT NULL,
    p_sharp_shin    REAL NOT NULL,
    shin_z          REAL NOT NULL,
    residual_logit  REAL NOT NULL,
    temp_alpha      REAL NOT NULL,
    p_final_home    REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS paper_ledger (
    bet_id          INTEGER PRIMARY KEY AUTOINCREMENT,
    match_id        TEXT NOT NULL REFERENCES matches(match_id),
    placed_utc      TEXT NOT NULL,
    channel_mode    TEXT NOT NULL,
    target_book     TEXT NOT NULL,
    market_type     TEXT NOT NULL,
    side            TEXT NOT NULL CHECK(side IN ('home','away')),
    p_model         REAL NOT NULL,
    odds_alert      REAL NOT NULL,                 -- Odds at signal time
    odds_executed   REAL,                          -- Actual fill odds for slippage audit
    ev_alert        REAL NOT NULL,
    stake_pct       REAL NOT NULL,
    stake_amt       REAL NOT NULL,
    status          TEXT NOT NULL DEFAULT 'OPEN' CHECK(status IN ('OPEN','WON','LOST','PUSH','VOID')),
    pnl_amt         REAL
);

CREATE TABLE IF NOT EXISTS clv_settlements (
    bet_id          INTEGER PRIMARY KEY REFERENCES paper_ledger(bet_id),
    close_utc       TEXT NOT NULL,
    sharp_close_h   REAL NOT NULL,
    sharp_close_a   REAL NOT NULL,
    p_close_devig   REAL NOT NULL,                 -- De-vigged Pinnacle closing prob of bet side
    clv_pct         REAL NOT NULL,                 -- p_close_devig * odds_executed - 1
    clv_logit       REAL NOT NULL,                 -- logit(p_close_devig) - logit(1 / odds_executed)
    slippage_bps    REAL                           -- (odds_alert - odds_executed) / odds_alert * 10000
);
"""


_ENV_PATTERN = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")


def _get_env_with_windows_registry_fallback(var_name: str) -> str:
    """Read env var from current process; on Windows fallback to HKCU\\Environment (setx)."""
    val = os.environ.get(var_name, "")
    if val:
        return val
    if os.name == "nt":
        try:
            import winreg

            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, r"Environment") as key:
                reg_val, _ = winreg.QueryValueEx(key, var_name)
                if reg_val:
                    return str(reg_val)
        except OSError:
            pass
    return ""


def _resolve_env_vars(obj: Any) -> Any:
    """Recursively expand ${ENV_VAR} placeholders in loaded YAML config."""
    if isinstance(obj, str):
        def _repl(match: re.Match[str]) -> str:
            var_name = match.group(1)
            return _get_env_with_windows_registry_fallback(var_name)
        return _ENV_PATTERN.sub(_repl, obj)
    if isinstance(obj, dict):
        return {k: _resolve_env_vars(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_resolve_env_vars(v) for v in obj]
    return obj


def load_settings(settings_path: str | Path = DEFAULT_SETTINGS_PATH) -> dict[str, Any]:
    """Load YAML configuration with ${ENV_VAR} substitution."""
    path = Path(settings_path)
    with path.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    return _resolve_env_vars(raw)


def _parse_utc_dt(ts: str | datetime) -> datetime:
    if isinstance(ts, datetime):
        return ts.astimezone(timezone.utc) if ts.tzinfo else ts.replace(tzinfo=timezone.utc)
    dt = datetime.fromisoformat(str(ts).replace("Z", "+00:00"))
    return dt.astimezone(timezone.utc) if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


def _opt_float_eq(a: float | None, b: float | None, tol: float = 1e-9) -> bool:
    if a is None and b is None:
        return True
    if a is None or b is None:
        return False
    return math.isclose(float(a), float(b), rel_tol=0.0, abs_tol=tol)


def get_connection(
    db_path: str | Path = DEFAULT_DB_PATH,
    timeout: float = 30.0,
) -> sqlite3.Connection:
    """Open a SQLite connection configured for WAL concurrent reads/writes."""
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path), timeout=timeout, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode = WAL;")
    conn.execute("PRAGMA synchronous = NORMAL;")
    conn.execute("PRAGMA foreign_keys = ON;")
    conn.execute(f"PRAGMA busy_timeout = {int(timeout * 1000)};")
    return conn


def _ensure_last_seen_column(conn: sqlite3.Connection) -> None:
    """Migrate legacy odds_snapshots table by adding last_seen_utc if missing."""
    cols = {
        row[1]
        for row in conn.execute("PRAGMA table_info(odds_snapshots);").fetchall()
    }
    if "last_seen_utc" not in cols:
        conn.execute("ALTER TABLE odds_snapshots ADD COLUMN last_seen_utc TEXT;")
        conn.execute(
            "UPDATE odds_snapshots SET last_seen_utc = captured_utc WHERE last_seen_utc IS NULL;"
        )


def init_db(db_path: str | Path = DEFAULT_DB_PATH) -> Path:
    """Create database file (if absent), apply canonical WAL DDL + indexes, and run migrations."""
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = get_connection(path)
    try:
        conn.executescript(CANONICAL_DDL)
        _ensure_last_seen_column(conn)
        conn.commit()
    finally:
        conn.close()
    return path


def upsert_match(conn: sqlite3.Connection, match: dict[str, Any]) -> None:
    """Insert or update a canonical match row without overwriting settled scores with NULL."""
    conn.execute(
        """
        INSERT INTO matches (
            match_id, league, season, tipoff_utc, home_team, away_team,
            home_score, away_score, home_win
        )
        VALUES (
            :match_id, :league, :season, :tipoff_utc, :home_team, :away_team,
            :home_score, :away_score, :home_win
        )
        ON CONFLICT(match_id) DO UPDATE SET
            league     = excluded.league,
            season     = excluded.season,
            tipoff_utc = excluded.tipoff_utc,
            home_team  = excluded.home_team,
            away_team  = excluded.away_team,
            home_score = COALESCE(excluded.home_score, matches.home_score),
            away_score = COALESCE(excluded.away_score, matches.away_score),
            home_win   = COALESCE(excluded.home_win, matches.home_win)
        """,
        {
            "match_id": match["match_id"],
            "league": match["league"],
            "season": match["season"],
            "tipoff_utc": match["tipoff_utc"],
            "home_team": match["home_team"],
            "away_team": match["away_team"],
            "home_score": match.get("home_score"),
            "away_score": match.get("away_score"),
            "home_win": match.get("home_win"),
        },
    )


def update_match_result(
    conn: sqlite3.Connection,
    match_id: str,
    home_score: int,
    away_score: int,
) -> int:
    """Backfill final scores and ground-truth home_win (1=home, 0=away) for a finished game."""
    if home_score == away_score:
        home_win = None
    else:
        home_win = 1 if home_score > away_score else 0
    cur = conn.execute(
        """
        UPDATE matches
           SET home_score = ?,
               away_score = ?,
               home_win   = ?
         WHERE match_id   = ?
        """,
        (int(home_score), int(away_score), home_win, match_id),
    )
    return cur.rowcount


def _snapshot_cache_key(
    match_id: str,
    bookmaker: str,
    market_type: str,
    line_value: float | None,
) -> tuple[str, str, str, float | None]:
    lv = None if line_value is None else round(float(line_value), 3)
    return (str(match_id), str(bookmaker), str(market_type), lv)


def load_latest_snapshot_cache(
    conn: sqlite3.Connection,
) -> dict[tuple[str, str, str, float | None], dict[str, Any]]:
    """
    Load the most recent snapshot per (match_id, bookmaker, market_type, line_value) into memory
    to seed the deduplication cache across daemon restarts.
    """
    rows = conn.execute(
        """
        SELECT o.snapshot_id, o.match_id, o.bookmaker, o.market_type,
               o.captured_utc, o.last_seen_utc, o.line_value,
               o.odds_home, o.odds_away, o.is_suspended
          FROM odds_snapshots o
          JOIN (
              SELECT match_id, bookmaker, market_type,
                     COALESCE(ROUND(line_value, 3), -999999.0) AS line_key,
                     MAX(snapshot_id) AS max_id
                FROM odds_snapshots
               GROUP BY match_id, bookmaker, market_type, line_key
          ) latest
            ON o.snapshot_id = latest.max_id
        """
    ).fetchall()
    cache: dict[tuple[str, str, str, float | None], dict[str, Any]] = {}
    for r in rows:
        key = _snapshot_cache_key(r["match_id"], r["bookmaker"], r["market_type"], r["line_value"])
        cache[key] = {
            "snapshot_id": int(r["snapshot_id"]),
            "captured_utc": r["captured_utc"],
            "last_seen_utc": r["last_seen_utc"] or r["captured_utc"],
            "line_value": r["line_value"],
            "odds_home": float(r["odds_home"]),
            "odds_away": float(r["odds_away"]),
            "is_suspended": int(r["is_suspended"]),
        }
    return cache


def upsert_odds_snapshots_dedup(
    conn: sqlite3.Connection,
    snapshots: Iterable[dict[str, Any]],
    latest_cache: dict[tuple[Any, ...], dict[str, Any]],
    poll_interval_minutes: float,
    *,
    gap_multiplier: float = 1.8,
    strict_reject_live: bool = False,
) -> dict[str, int]:
    """
    No-change deduplicated snapshot writer with gap-aware continuity guard.

    For each pre-game snapshot (mins_to_tipoff > 0):
    - Compare (line_value, odds_home, odds_away, is_suspended) against latest_cache.
    - If unchanged AND 0 <= (captured_utc - prev.last_seen_utc) <= gap_multiplier * poll_interval_minutes:
        UPDATE odds_snapshots SET last_seen_utc = ? WHERE snapshot_id = ?
      (No new row inserted!)
    - Otherwise (changed quote, first observation, or outage gap > 1.8 * poll_interval):
        INSERT a new row with last_seen_utc = captured_utc.
      (Prevents cross-gap lifeline / future leakage!)

    Returns {"inserted": int, "updated": int, "dropped_live": int}.
    """
    inserted = 0
    updated = 0
    dropped_live = 0
    max_gap_min = float(gap_multiplier) * float(poll_interval_minutes)

    for snap in snapshots:
        mtt = float(snap["mins_to_tipoff"])
        if mtt <= 0.0:
            if strict_reject_live:
                raise ValueError(
                    f"Live/in-play snapshot forbidden (mins_to_tipoff={mtt} <= 0) "
                    f"for match_id={snap.get('match_id')}"
                )
            dropped_live += 1
            continue

        cap_iso = str(snap["captured_utc"])
        last_seen_iso = str(snap.get("last_seen_utc") or cap_iso)
        line_val = None if snap.get("line_value") is None else float(snap["line_value"])
        odds_h = float(snap["odds_home"])
        odds_a = float(snap["odds_away"])
        is_susp = int(snap.get("is_suspended", 0))

        key = _snapshot_cache_key(str(snap["match_id"]), str(snap["bookmaker"]), str(snap["market_type"]), line_val)
        prev = latest_cache.get(key)

        can_update = False
        if prev is not None:
            same_quote = (
                _opt_float_eq(prev["line_value"], line_val)
                and _opt_float_eq(prev["odds_home"], odds_h)
                and _opt_float_eq(prev["odds_away"], odds_a)
                and int(prev["is_suspended"]) == is_susp
            )
            if same_quote:
                gap_min = (
                    _parse_utc_dt(last_seen_iso) - _parse_utc_dt(prev["last_seen_utc"])
                ).total_seconds() / 60.0
                if 0.0 <= gap_min <= max_gap_min:
                    can_update = True

        if can_update:
            conn.execute(
                """
                UPDATE odds_snapshots
                   SET last_seen_utc = ?
                 WHERE snapshot_id   = ?
                """,
                (last_seen_iso, prev["snapshot_id"]),
            )
            prev["last_seen_utc"] = last_seen_iso
            updated += 1
        else:
            cur = conn.execute(
                """
                INSERT INTO odds_snapshots (
                    match_id, captured_utc, last_seen_utc, mins_to_tipoff,
                    bookmaker, book_tier, market_type, line_value,
                    odds_home, odds_away, is_suspended
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    snap["match_id"],
                    cap_iso,
                    last_seen_iso,
                    mtt,
                    snap["bookmaker"],
                    snap["book_tier"],
                    snap["market_type"],
                    line_val,
                    odds_h,
                    odds_a,
                    is_susp,
                ),
            )
            latest_cache[key] = {
                "snapshot_id": int(cur.lastrowid),
                "captured_utc": cap_iso,
                "last_seen_utc": last_seen_iso,
                "line_value": line_val,
                "odds_home": odds_h,
                "odds_away": odds_a,
                "is_suspended": is_susp,
            }
            inserted += 1

    return {"inserted": inserted, "updated": updated, "dropped_live": dropped_live}


def insert_odds_snapshots(
    conn: sqlite3.Connection,
    snapshots: Iterable[dict[str, Any]],
    *,
    strict_reject_live: bool = False,
) -> tuple[int, int]:
    """
    Direct bulk insert of pre-game odds snapshots into odds_snapshots
    (sets last_seen_utc = captured_utc if not explicitly provided).

    NON-NEGOTIABLE INVARIANT:
    Any snapshot with mins_to_tipoff <= 0 is NEVER inserted into odds_snapshots.
    """
    valid_rows: list[tuple[Any, ...]] = []
    dropped_live = 0

    for snap in snapshots:
        mtt = float(snap["mins_to_tipoff"])
        if mtt <= 0.0:
            if strict_reject_live:
                raise ValueError(
                    f"Live/in-play snapshot forbidden (mins_to_tipoff={mtt} <= 0) "
                    f"for match_id={snap.get('match_id')}"
                )
            dropped_live += 1
            continue

        cap_iso = str(snap["captured_utc"])
        last_seen_iso = str(snap.get("last_seen_utc") or cap_iso)
        valid_rows.append(
            (
                snap["match_id"],
                cap_iso,
                last_seen_iso,
                mtt,
                snap["bookmaker"],
                snap["book_tier"],
                snap["market_type"],
                snap.get("line_value"),
                float(snap["odds_home"]),
                float(snap["odds_away"]),
                int(snap.get("is_suspended", 0)),
            )
        )

    if valid_rows:
        conn.executemany(
            """
            INSERT INTO odds_snapshots (
                match_id, captured_utc, last_seen_utc, mins_to_tipoff,
                bookmaker, book_tier, market_type, line_value,
                odds_home, odds_away, is_suspended
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            valid_rows,
        )

    return len(valid_rows), dropped_live


def load_snapshots_df(
    conn: sqlite3.Connection,
    match_id: str | None = None,
    market_type: str | None = None,
    book_tiers: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Query odds_snapshots into a DataFrame with UTC-aware captured_utc & last_seen_utc."""
    clauses: list[str] = []
    params: list[Any] = []

    if match_id is not None:
        clauses.append("match_id = ?")
        params.append(match_id)
    if market_type is not None:
        clauses.append("market_type = ?")
        params.append(market_type)
    if book_tiers:
        placeholders = ",".join("?" for _ in book_tiers)
        clauses.append(f"book_tier IN ({placeholders})")
        params.extend(book_tiers)

    where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    sql = f"""
        SELECT snapshot_id, match_id, captured_utc, last_seen_utc, mins_to_tipoff,
               bookmaker, book_tier, market_type, line_value,
               odds_home, odds_away, is_suspended
          FROM odds_snapshots
          {where_sql}
         ORDER BY captured_utc ASC, snapshot_id ASC
    """
    df = pd.read_sql_query(sql, conn, params=params)
    if not df.empty:
        df["captured_utc"] = pd.to_datetime(df["captured_utc"], utc=True)
        df["last_seen_utc"] = pd.to_datetime(df["last_seen_utc"], utc=True)
    return df


def get_upcoming_matches(
    conn: sqlite3.Connection,
    now_utc_iso: str,
) -> list[dict[str, Any]]:
    """Return matches whose tipoff_utc is strictly after now_utc_iso."""
    rows = conn.execute(
        """
        SELECT match_id, league, season, tipoff_utc, home_team, away_team
          FROM matches
         WHERE tipoff_utc > ?
         ORDER BY tipoff_utc ASC
        """,
        (now_utc_iso,),
    ).fetchall()
    return [dict(r) for r in rows]
