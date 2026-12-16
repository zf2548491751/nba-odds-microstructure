"""
src/output/daily_digest.py — Daily 19:00 Beijing Panoramic Review & Schedule Digest.

Runs right after the daily UTC 11:07 (19:07 BJ) postgame_backfill.py settlement batch.
Strictly deduplicated by Beijing Date (YYYY-MM-DD) in SQLite system_kv_state
(`daily_digest_sent_date`) so it fires AT MOST ONCE per Beijing calendar day.
On Saturdays (default weekly_summary_bj_weekday=5), appends a 7-day cumulative summary.

Hard Red-Line Compliance:
- STRICTLY READ-ONLY aggregation across all canonical, shadow, sporttery & sandbox tables.
- NEVER writes to `paper_ledger`, `clv_settlements`, or affects drawdown/CLV circuit breakers.
- Zero external API calls; gracefully degrades when any optional/local table or sandbox DB is empty/missing.

CLI one-line preview push to WeChat PushPlus / Bark (does NOT modify daily_digest_sent_date):
    python -m src.output.daily_digest --test
"""
from __future__ import annotations

import argparse
import logging
import sqlite3
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.input.db_manager import DEFAULT_DB_PATH, DEFAULT_SETTINGS_PATH, get_connection, init_db, load_settings
from src.input.nba_schedule_sync import to_chinese_team_name
from src.input.odds_collector import parse_utc_iso, to_utc_iso
from src.output.ledger_and_risk import get_rolling_clv, get_rolling_drawdown
from src.output.notifier import dispatch_mobile_push
from src.output.shadow_ledger import ensure_shadow_tables, get_kv_state, set_kv_state

logger = logging.getLogger(__name__)
BJ_TZ = timezone(timedelta(hours=8))

DEFAULT_SANDBOX_DB_PATH = (
    ROOT_DIR / "experiments" / "simple_ensemble_predictor" / "outputs" / "entertainment_sandbox.db"
)
MAX_DIGEST_BODY_CHARS = 2600

TIER_EMOJI = {"GREEN": "🟢", "BLUE": "🔵", "PURPLE": "🟣"}


# ---------------------------------------------------------------------------
# Safe Read-Only Query & Formatting Helpers
# ---------------------------------------------------------------------------

def _utc_to_bj_date(ts_str: str | None) -> str:
    if not ts_str:
        return ""
    try:
        dt = parse_utc_iso(str(ts_str)).astimezone(BJ_TZ)
        return dt.strftime("%Y-%m-%d")
    except Exception:
        return ""


def _table_exists(conn: sqlite3.Connection, table_name: str) -> bool:
    try:
        row = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name=? LIMIT 1",
            (table_name,),
        ).fetchone()
        return row is not None
    except sqlite3.Error:
        return False


def _safe_read_df(
    conn: sqlite3.Connection,
    sql: str,
    params: tuple[Any, ...] = (),
) -> pd.DataFrame:
    try:
        return pd.read_sql_query(sql, conn, params=params)
    except Exception as exc:
        logger.debug("Read-only query degraded to empty DataFrame: %s", exc)
        return pd.DataFrame()


def _open_sandbox_readonly(sandbox_db_path: Path | None) -> sqlite3.Connection | None:
    path = sandbox_db_path if sandbox_db_path is not None else DEFAULT_SANDBOX_DB_PATH
    if not path or not Path(path).exists():
        return None
    try:
        conn = sqlite3.connect(f"file:{Path(path).as_posix()}?mode=ro", uri=True, timeout=5.0)
        conn.row_factory = sqlite3.Row
        return conn
    except sqlite3.Error as exc:
        logger.warning("Failed to open entertainment sandbox DB read-only (%s): %s", path, exc)
        return None


def _fmt_roi(pnl: float, staked: float) -> str:
    if staked <= 1e-9:
        return "0.0%"
    return f"{(pnl / staked) * 100.0:+.1f}%"


def _fmt_yuan(val: float) -> str:
    return f"{val:+.0f}元"


def _format_st_proxy_details(df: pd.DataFrame, max_rows: int = 5) -> list[str]:
    """Expand up to max_rows settled S/T simulation bets; appends truncation notice if > max_rows."""
    if df.empty:
        return []
    settled = df[df["status"].isin(["WON", "LOST", "PUSH"])].copy()
    if settled.empty:
        return []
    total_settled = len(settled)
    settled = settled.sort_values("tipoff_utc", ascending=False).head(max_rows)
    out: list[str] = []
    for r in settled.itertuples(index=False):
        h_zh = to_chinese_team_name(str(r.home_team))
        a_zh = to_chinese_team_name(str(r.away_team))
        mtype = str(r.market_type)
        side = str(r.side)
        line = float(r.soft_main_line)
        if mtype == "spreads":
            pick = f"让分主{line:+g}" if side == "home" else f"让分客{-line:+g}"
        else:
            pick = f"大分{line:g}" if side == "over" else f"小分{line:g}"
        st_tag = {"WON": "✅赢", "LOST": "❌输", "PUSH": "➖走"}.get(str(r.status), str(r.status))
        k_pnl = float(getattr(r, "kelly_pnl_amt", 0.0) or 0.0)
        f_pnl = float(getattr(r, "pnl_amt", 0.0) or 0.0)
        out.append(
            f"    · {a_zh}@{h_zh}｜{pick} @{float(r.odds_recorded):.2f}｜{st_tag}｜平推{f_pnl:+.0f}/凯利{k_pnl:+.0f}元"
        )
    if total_settled > max_rows:
        out.append(f"    （其余 {total_settled - max_rows} 条见看板）")
    return out


def _truncate_digest_sections(
    sections: list[str],
    max_chars: int = MAX_DIGEST_BODY_CHARS,
) -> str:
    """
    Join digest sections and enforce a safe length ceiling for PushPlus/Bark.
    Preserves top warning/overview and bottom health/weekly sections when trimming detail lines.
    """
    full_text = "\n".join(sections)
    if len(full_text) <= max_chars:
        return full_text

    # Trim detail bullet lines ("    · ") from the end of middle sections first
    lines = full_text.splitlines()
    trimmed_count = 0
    while len("\n".join(lines)) > max_chars - 30:
        bullet_idxs = [i for i, ln in enumerate(lines) if ln.startswith("    · ")]
        if not bullet_idxs:
            break
        lines.pop(bullet_idxs[-1])
        trimmed_count += 1

    if trimmed_count > 0:
        lines.append(f"（为防手机截断已精简 {trimmed_count} 条明细，完整记录见看板）")

    text = "\n".join(lines)
    if len(text) > max_chars:
        text = text[: max_chars - 24].rstrip() + "\n…（其余明细见看板）"
    return text


# ---------------------------------------------------------------------------
# Cloud Collector Health (Strictly 4-Line Summary Source)
# ---------------------------------------------------------------------------

def compute_collector_health_24h(
    conn: sqlite3.Connection,
    cfg: dict[str, Any],
    *,
    now_utc: datetime | None = None,
    window_hours: int = 24,
) -> dict[str, Any]:
    """
    Aggregate past-`window_hours` (default 24h) cloud collector & backfill health metrics and anomaly flags.
    """
    ensure_shadow_tables(conn)
    now_dt = (now_utc or datetime.now(timezone.utc)).astimezone(timezone.utc)
    now_iso = to_utc_iso(now_dt)
    since_iso = to_utc_iso(now_dt - timedelta(hours=window_hours))
    now_bj = now_dt.astimezone(BJ_TZ)
    today_bj = now_bj.strftime("%Y-%m-%d")
    window_days = max(1, (window_hours + 23) // 24)
    start_bj = (now_bj - timedelta(days=window_days - 1)).strftime("%Y-%m-%d")
    window_label = "7天" if window_hours >= 168 else f"{window_hours}h"

    run_rows = conn.execute(
        """
        SELECT status, COUNT(*) AS cnt
          FROM collector_runs
         WHERE run_utc >= ?
         GROUP BY status
        """,
        (since_iso,),
    ).fetchall()
    run_counts = {str(r["status"]): int(r["cnt"]) for r in run_rows}
    ok_runs_24h = run_counts.get("OK", 0)
    skip_runs_24h = run_counts.get("SKIP", 0)
    error_runs_24h = run_counts.get("ERROR", 0)

    total_snaps = int(conn.execute("SELECT COUNT(*) FROM odds_snapshots").fetchone()[0])
    new_snaps_24h = int(
        conn.execute(
            "SELECT COUNT(*) FROM odds_snapshots WHERE captured_utc >= ?",
            (since_iso,),
        ).fetchone()[0]
    )
    latest_cap_row = conn.execute("SELECT MAX(captured_utc) AS mx FROM odds_snapshots").fetchone()
    latest_cap_iso = latest_cap_row["mx"] if latest_cap_row and latest_cap_row["mx"] else None
    latest_bj_hm = (
        parse_utc_iso(str(latest_cap_iso)).astimezone(BJ_TZ).strftime("%m-%d %H:%M")
        if latest_cap_iso
        else "无"
    )

    cov_rows = conn.execute(
        """
        SELECT match_id,
               COUNT(DISTINCT bookmaker) AS n_books,
               MAX(CASE WHEN bookmaker = 'pinnacle' THEN 1 ELSE 0 END) AS has_pin
          FROM odds_snapshots
         WHERE captured_utc >= ? OR last_seen_utc >= ?
         GROUP BY match_id
        """,
        (since_iso, since_iso),
    ).fetchall()
    matches_24h = len(cov_rows)
    pin_matches_24h = sum(int(r["has_pin"]) for r in cov_rows)
    avg_books_24h = (
        sum(int(r["n_books"]) for r in cov_rows) / matches_24h if matches_24h > 0 else 0.0
    )

    all_matches = conn.execute(
        "SELECT match_id, tipoff_utc, home_win FROM matches WHERE tipoff_utc < ?",
        (now_iso,),
    ).fetchall()
    yest_total = 0
    yest_backfilled = 0
    for m in all_matches:
        m_bj = _utc_to_bj_date(str(m["tipoff_utc"]))
        if start_bj <= m_bj <= today_bj:
            yest_total += 1
            if m["home_win"] is not None:
                yest_backfilled += 1
    last_backfill_status = get_kv_state(conn, "last_backfill_status", "待运行")

    rem_row = conn.execute(
        """
        SELECT api_credits_remaining
          FROM collector_runs
         WHERE api_credits_remaining IS NOT NULL
         ORDER BY run_utc DESC, run_id DESC
         LIMIT 1
        """
    ).fetchone()
    api_rem_int: int | None = None
    if rem_row is not None and rem_row["api_credits_remaining"] is not None:
        api_rem_int = int(rem_row["api_credits_remaining"])
    else:
        kv_rem = get_kv_state(conn, "last_odds_api_remaining", "")
        if kv_rem:
            try:
                api_rem_int = int(float(kv_rem))
            except (TypeError, ValueError):
                api_rem_int = None

    anomalies: list[str] = []
    if new_snaps_24h == 0:
        anomalies.append(f"{window_label}新增快照为0")
    if error_runs_24h > 0:
        anomalies.append(f"采集报错{error_runs_24h}次")
    if matches_24h > 0 and pin_matches_24h < matches_24h:
        anomalies.append(f"Pinnacle缺失{matches_24h - pin_matches_24h}场")
    if api_rem_int is not None and api_rem_int <= 50:
        anomalies.append(f"API余量仅{api_rem_int}/500")

    return {
        "ok_runs_24h": ok_runs_24h,
        "skip_runs_24h": skip_runs_24h,
        "error_runs_24h": error_runs_24h,
        "matches_24h": matches_24h,
        "new_snaps_24h": new_snaps_24h,
        "total_snaps": total_snaps,
        "latest_bj_hm": latest_bj_hm,
        "pin_matches_24h": pin_matches_24h,
        "avg_books_24h": avg_books_24h,
        "yest_total": yest_total,
        "yest_backfilled": yest_backfilled,
        "last_backfill_status": last_backfill_status,
        "api_rem_int": api_rem_int,
        "anomalies": anomalies,
    }


# ---------------------------------------------------------------------------
# Independent Account Read-Only Aggregators
# ---------------------------------------------------------------------------

def _load_paper_ledger_df(conn: sqlite3.Connection) -> pd.DataFrame:
    if not _table_exists(conn, "paper_ledger"):
        return pd.DataFrame()
    has_clv = _table_exists(conn, "clv_settlements")
    if has_clv:
        sql = """
            SELECT p.*,
                   m.tipoff_utc,
                   c.clv_pct
              FROM paper_ledger p
              LEFT JOIN matches m ON p.match_id = m.match_id
              LEFT JOIN clv_settlements c ON p.bet_id = c.bet_id
             ORDER BY p.placed_utc ASC
        """
    else:
        sql = """
            SELECT p.*,
                   m.tipoff_utc,
                   NULL AS clv_pct
              FROM paper_ledger p
              LEFT JOIN matches m ON p.match_id = m.match_id
             ORDER BY p.placed_utc ASC
        """
    df = _safe_read_df(conn, sql)
    if not df.empty:
        df["bj_date"] = [
            _utc_to_bj_date(t) or _utc_to_bj_date(pl)
            for t, pl in zip(df["tipoff_utc"], df["placed_utc"])
        ]
    return df


def _summarize_paper_slice(df: pd.DataFrame) -> dict[str, Any]:
    if df.empty:
        return {"n": 0, "w": 0, "l": 0, "p": 0, "pnl": 0.0, "staked": 0.0, "clv": None}
    settled = df[df["status"].isin(["WON", "LOST", "PUSH"])]
    w = int((settled["status"] == "WON").sum())
    l = int((settled["status"] == "LOST").sum())
    p = int((settled["status"] == "PUSH").sum())
    pnl = float(settled["pnl_amt"].fillna(0.0).sum()) if not settled.empty else 0.0
    staked = float(settled["stake_amt"].fillna(0.0).sum()) if not settled.empty else 0.0
    clv_s = df["clv_pct"].dropna() if "clv_pct" in df.columns else pd.Series(dtype=float)
    clv_mean = float(clv_s.mean()) if not clv_s.empty else None
    return {"n": len(df), "w": w, "l": l, "p": p, "pnl": pnl, "staked": staked, "clv": clv_mean}


def _summarize_shadow_tiers_inline(df: pd.DataFrame) -> str:
    parts: list[str] = []
    for tier in ("GREEN", "BLUE", "PURPLE"):
        em = TIER_EMOJI[tier]
        sub = df[df["tier"] == tier] if not df.empty else pd.DataFrame()
        if sub.empty:
            parts.append(f"{em}0单")
            continue
        settled = sub[sub["status"].isin(["WON", "LOST"])]
        w = int((settled["status"] == "WON").sum())
        l = int((settled["status"] == "LOST").sum())
        pnl = float(settled["pnl_amt"].fillna(0.0).sum()) if not settled.empty else 0.0
        parts.append(f"{em}{len(sub)}单({w}胜{l}负 {pnl:+.0f}元)")
    return "｜".join(parts)


def _summarize_st_proxy_slice(df: pd.DataFrame) -> dict[str, Any]:
    if df.empty:
        return {
            "n": 0, "w": 0, "l": 0, "p": 0,
            "flat_pnl": 0.0, "flat_staked": 0.0,
            "kelly_pnl": 0.0, "kelly_staked": 0.0,
            "clv_mean": None, "n_clv": 0,
        }
    settled = df[df["status"].isin(["WON", "LOST", "PUSH"])]
    w = int((settled["status"] == "WON").sum())
    l = int((settled["status"] == "LOST").sum())
    p = int((settled["status"] == "PUSH").sum())
    flat_pnl = float(settled["pnl_amt"].fillna(0.0).sum()) if not settled.empty else 0.0
    flat_staked = float(settled["stake_amt"].fillna(0.0).sum()) if not settled.empty else 0.0
    kelly_pnl = (
        float(settled["kelly_pnl_amt"].fillna(0.0).sum())
        if (not settled.empty and "kelly_pnl_amt" in settled.columns)
        else 0.0
    )
    kelly_staked = (
        float(settled["kelly_stake_amt"].fillna(0.0).sum())
        if (not settled.empty and "kelly_stake_amt" in settled.columns)
        else 0.0
    )
    valid_clv = df["clv_pct"].dropna() if "clv_pct" in df.columns else pd.Series(dtype=float)
    n_clv = int(len(valid_clv))
    clv_mean = float(valid_clv.mean()) if n_clv > 0 else None
    return {
        "n": len(df), "w": w, "l": l, "p": p,
        "flat_pnl": flat_pnl, "flat_staked": flat_staked,
        "kelly_pnl": kelly_pnl, "kelly_staked": kelly_staked,
        "clv_mean": clv_mean, "n_clv": n_clv,
    }


def _summarize_sporttery_slice(df: pd.DataFrame) -> dict[str, Any]:
    if df.empty:
        return {"n": 0, "w": 0, "l": 0, "p": 0, "pnl": 0.0, "staked": 0.0, "mirror_n": 0}
    real = df[df["ticket_type"].isin(["SINGLE", "PARLAY_2X1"])]
    mirror = df[df["ticket_type"] == "MIRROR_BEST_2X1"]
    target = real if not real.empty else df
    settled = target[target["status"].isin(["WON", "LOST", "PUSH"])]
    w = int((settled["status"] == "WON").sum())
    l = int((settled["status"] == "LOST").sum())
    p = int((settled["status"] == "PUSH").sum())
    pnl = float(settled["pnl_amt"].fillna(0.0).sum()) if not settled.empty else 0.0
    staked = float(settled["stake_amt"].fillna(0.0).sum()) if not settled.empty else 0.0
    return {
        "n": len(real),
        "total_rows": len(df),
        "w": w,
        "l": l,
        "p": p,
        "pnl": pnl,
        "staked": staked,
        "mirror_n": len(mirror),
    }


def _load_entertainment_sandbox_data(
    sandbox_db_path: Path | None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Read live_daily_predictions and live_daily_ledger strictly read-only from sandbox DB."""
    sconn = _open_sandbox_readonly(sandbox_db_path)
    if sconn is None:
        return pd.DataFrame(), pd.DataFrame()
    try:
        preds = (
            _safe_read_df(sconn, "SELECT * FROM live_daily_predictions ORDER BY sale_date_bj ASC, pred_id ASC")
            if _table_exists(sconn, "live_daily_predictions")
            else pd.DataFrame()
        )
        ledger = (
            _safe_read_df(sconn, "SELECT * FROM live_daily_ledger ORDER BY sale_date_bj ASC, bet_id ASC")
            if _table_exists(sconn, "live_daily_ledger")
            else pd.DataFrame()
        )
        return preds, ledger
    finally:
        sconn.close()


def _resolve_pred_bj_date(row: Any) -> str:
    tip_bj = _utc_to_bj_date(getattr(row, "tipoff_utc", None))
    if tip_bj:
        return tip_bj
    return str(getattr(row, "sale_date_bj", "") or "")


# ---------------------------------------------------------------------------
# Main Panoramic Daily Digest Builder
# ---------------------------------------------------------------------------

def build_daily_digest(
    conn: sqlite3.Connection,
    cfg: dict[str, Any],
    *,
    now_utc: datetime | None = None,
    sandbox_db_path: Path | None = None,
) -> tuple[str, str]:
    """
    Build the plain-Chinese Daily 19:00 Beijing Panoramic Review Digest:
      [Top Warning Banner if halted / low quota / collector anomalies]
      【1. 昨日/最近一轮总览】
      【2. 核心模拟盘结算与收益】
      【3. 趣味交叉预测与赛事赛果】
      【4. 云端运行体检｜过去 24 小时】 (strictly 4 content lines)
      【5. 周度累计小结 (近7日)】 (appended ONLY on Saturday / weekly_summary_bj_weekday)
    """
    ensure_shadow_tables(conn)
    now_dt = (now_utc or datetime.now(timezone.utc)).astimezone(timezone.utc)
    now_iso = to_utc_iso(now_dt)
    now_bj = now_dt.astimezone(BJ_TZ)
    today_bj = now_bj.strftime("%Y-%m-%d")
    yesterday_bj = (now_bj - timedelta(days=1)).strftime("%Y-%m-%d")
    tomorrow_bj = (now_bj + timedelta(days=1)).strftime("%Y-%m-%d")
    week_start_bj = (now_bj - timedelta(days=6)).strftime("%Y-%m-%d")

    rc = cfg["risk_controls"]
    notif_cfg = cfg.get("notifications", {})
    weekly_weekday = int(notif_cfg.get("weekly_summary_bj_weekday", 5))
    is_saturday_summary = now_bj.weekday() == weekly_weekday
    bankroll = float(cfg.get("execution_safety", {}).get("bankroll_usd", 10000.0))

    rolling_dd = get_rolling_drawdown(conn, bankroll)
    rolling_clv = get_rolling_clv(conn, window=100, min_samples=100)
    is_halted = (rolling_dd >= float(rc["halt_max_drawdown"])) or (
        rolling_clv < float(rc["halt_rolling_100_clv"])
    )

    health = compute_collector_health_24h(conn, cfg, now_utc=now_dt, window_hours=24)
    api_rem_int = health["api_rem_int"]
    api_rem_str = f"{api_rem_int}/500" if api_rem_int is not None else "未知"
    api_low = api_rem_int is not None and api_rem_int <= int(
        cfg.get("api", {}).get("min_remaining_credits", 20)
    )

    # --- Load all tables strictly read-only ---
    matches_df = _safe_read_df(conn, "SELECT * FROM matches ORDER BY tipoff_utc ASC")
    if not matches_df.empty:
        matches_df["bj_date"] = matches_df["tipoff_utc"].apply(_utc_to_bj_date)

    paper_df = _load_paper_ledger_df(conn)

    shadow_df = (
        _safe_read_df(conn, "SELECT * FROM shadow_daily_ledger ORDER BY tipoff_utc ASC")
        if _table_exists(conn, "shadow_daily_ledger")
        else pd.DataFrame()
    )
    if not shadow_df.empty:
        shadow_df["bj_date"] = shadow_df["tipoff_utc"].apply(_utc_to_bj_date)

    st_proxy_df = (
        _safe_read_df(conn, "SELECT * FROM shadow_st_proxy_ledger ORDER BY tipoff_utc ASC")
        if _table_exists(conn, "shadow_st_proxy_ledger")
        else pd.DataFrame()
    )
    if not st_proxy_df.empty:
        st_proxy_df["bj_date"] = st_proxy_df["tipoff_utc"].apply(_utc_to_bj_date)

    sporttery_df = (
        _safe_read_df(conn, "SELECT * FROM shadow_sporttery_ledger ORDER BY sale_date_bj ASC, recorded_utc ASC")
        if _table_exists(conn, "shadow_sporttery_ledger")
        else pd.DataFrame()
    )

    live_preds_df, live_ledger_df = _load_entertainment_sandbox_data(sandbox_db_path)
    if not live_preds_df.empty:
        live_preds_df["bj_date"] = [
            _resolve_pred_bj_date(r) for r in live_preds_df.itertuples(index=False)
        ]
    if not live_ledger_df.empty:
        live_ledger_df["bj_date"] = [
            _resolve_pred_bj_date(r) for r in live_ledger_df.itertuples(index=False)
        ]

    # --- Determine latest completed round date (today_bj preferred if finished games exist, else yesterday_bj) ---
    finished_matches = (
        matches_df[matches_df["home_win"].notna()]
        if (not matches_df.empty and "home_win" in matches_df.columns)
        else pd.DataFrame()
    )
    has_today_activity = (
        (not finished_matches.empty and (finished_matches["bj_date"] == today_bj).any())
        or (not paper_df.empty and (paper_df["bj_date"] == today_bj).any())
        or (not shadow_df.empty and (shadow_df["bj_date"] == today_bj).any())
        or (not st_proxy_df.empty and (st_proxy_df["bj_date"] == today_bj).any())
        or (not live_preds_df.empty and ((live_preds_df["bj_date"] == today_bj) & (live_preds_df["status"] == "SETTLED")).any())
    )
    has_yest_activity = (
        (not finished_matches.empty and (finished_matches["bj_date"] == yesterday_bj).any())
        or (not paper_df.empty and (paper_df["bj_date"] == yesterday_bj).any())
        or (not shadow_df.empty and (shadow_df["bj_date"] == yesterday_bj).any())
        or (not st_proxy_df.empty and (st_proxy_df["bj_date"] == yesterday_bj).any())
        or (not live_preds_df.empty and ((live_preds_df["bj_date"] == yesterday_bj) & (live_preds_df["status"] == "SETTLED")).any())
    )
    review_bj_date = today_bj if (has_today_activity or not has_yest_activity) else yesterday_bj
    prev_review_bj_date = (
        datetime.strptime(review_bj_date, "%Y-%m-%d") - timedelta(days=1)
    ).strftime("%Y-%m-%d")

    finished_round_cnt = (
        int((finished_matches["bj_date"] == review_bj_date).sum())
        if not finished_matches.empty
        else 0
    )

    # --- Slice each account for review_bj_date & cumulative ---
    paper_day = paper_df[paper_df["bj_date"] == review_bj_date] if not paper_df.empty else pd.DataFrame()
    paper_day_stat = _summarize_paper_slice(paper_day)
    paper_cum_stat = _summarize_paper_slice(paper_df)

    shadow_day = shadow_df[shadow_df["bj_date"] == review_bj_date] if not shadow_df.empty else pd.DataFrame()

    st_day = st_proxy_df[st_proxy_df["bj_date"] == review_bj_date] if not st_proxy_df.empty else pd.DataFrame()
    st_day_stat = _summarize_st_proxy_slice(st_day)
    st_cum_stat = _summarize_st_proxy_slice(st_proxy_df)

    # Sporttery uses 22:00 BJ sale_date_bj (e.g., prev_review_bj_date for morning review_bj_date games)
    if not sporttery_df.empty:
        sp_cand = sporttery_df[sporttery_df["sale_date_bj"].isin([prev_review_bj_date, review_bj_date])]
        if not sp_cand.empty:
            latest_sp_date = str(sp_cand["sale_date_bj"].max())
            sp_day = sp_cand[sp_cand["sale_date_bj"] == latest_sp_date]
        else:
            sp_day = pd.DataFrame()
    else:
        sp_day = pd.DataFrame()
    sp_day_stat = _summarize_sporttery_slice(sp_day)
    sp_cum_stat = _summarize_sporttery_slice(sporttery_df)

    # Entertainment live sandbox (MODEL_D_MAIN as primary daily ledger view)
    if not live_ledger_df.empty:
        ent_main = live_ledger_df[live_ledger_df["strategy"] == "MODEL_D_MAIN"]
        if ent_main.empty:
            ent_main = live_ledger_df
        ent_day_mask = (
            (ent_main["bj_date"] == review_bj_date)
            | (
                (ent_main["sale_date_bj"] == prev_review_bj_date)
                & (ent_main["status"].isin(["WON", "LOST", "PUSH"]))
            )
        )
        ent_day = ent_main[ent_day_mask]
        ent_day_settled = ent_day[ent_day["status"].isin(["WON", "LOST", "PUSH"])]
        ent_cum_settled = ent_main[ent_main["status"].isin(["WON", "LOST", "PUSH"])]
        ent_day_pnl = float(ent_day_settled["pnl_amt"].fillna(0.0).sum()) if not ent_day_settled.empty else 0.0
        ent_cum_pnl = float(ent_cum_settled["pnl_amt"].fillna(0.0).sum()) if not ent_cum_settled.empty else 0.0
        ent_cum_staked = float(ent_cum_settled["stake_amt"].fillna(0.0).sum()) if not ent_cum_settled.empty else 0.0
        ent_day_n = len(ent_day_settled)
        ent_cum_n = len(ent_cum_settled)
    else:
        ent_main = pd.DataFrame()
        ent_day_settled = pd.DataFrame()
        ent_day_pnl = 0.0
        ent_cum_pnl = 0.0
        ent_cum_staked = 0.0
        ent_day_n = 0
        ent_cum_n = 0

    # --- Top Warning Banner & Title ---
    warn_lines: list[str] = []
    if is_halted:
        warn_lines.append("🔴【风控熔断预警】系统已触发 HALT_CIRCUIT_BREAKER 停机锁单！")
    if api_low:
        warn_lines.append(f"🔴【额度预警】The Odds API 剩余额度仅 {api_rem_str}（≤20 已休眠）！")
    if health["anomalies"]:
        warn_lines.append(f"🔴【云端抓取异常】{'；'.join(health['anomalies'])}，请及时检查！")

    sat_suffix = "+周小结" if is_saturday_summary else ""
    title = (
        f"🔴 NBA复盘预警｜{today_bj} 全景结算与赛程{sat_suffix}"
        if warn_lines
        else f"📊 NBA每日复盘｜{today_bj} 全景结算与赛程{sat_suffix}"
    )

    body_lines: list[str] = []
    if warn_lines:
        body_lines.extend(warn_lines)
        body_lines.append("")

    # =========================================================================
    # Section 1: 【1. 昨日/最近一轮总览】 (Independent per-account accounting)
    # =========================================================================
    body_lines.append(
        f"【1. 昨日/最近一轮总览 ({review_bj_date})】完赛 {finished_round_cnt} 场（各账户独立列账）"
    )
    p_day_txt = _fmt_yuan(paper_day_stat["pnl"]) if paper_day_stat["n"] > 0 else "今日无单"
    body_lines.append(
        f"  主账本：{p_day_txt}｜累计 {_fmt_yuan(paper_cum_stat['pnl'])} "
        f"(ROI {_fmt_roi(paper_cum_stat['pnl'], paper_cum_stat['staked'])})"
    )

    st_use_kelly = st_cum_stat["kelly_staked"] > 0 or st_day_stat["kelly_staked"] > 0
    st_day_pnl = st_day_stat["kelly_pnl"] if st_use_kelly else st_day_stat["flat_pnl"]
    st_cum_pnl = st_cum_stat["kelly_pnl"] if st_use_kelly else st_cum_stat["flat_pnl"]
    st_cum_stk = st_cum_stat["kelly_staked"] if st_use_kelly else st_cum_stat["flat_staked"]
    st_day_txt = _fmt_yuan(st_day_pnl) if st_day_stat["n"] > 0 else "今日无单"
    body_lines.append(
        f"  二号让分/大小分：{st_day_txt}｜累计 {_fmt_yuan(st_cum_pnl)} "
        f"(ROI {_fmt_roi(st_cum_pnl, st_cum_stk)})"
    )

    sp_day_txt = _fmt_yuan(sp_day_stat["pnl"]) if sp_day_stat["n"] > 0 else "今日无单"
    body_lines.append(
        f"  竞彩模拟盘：{sp_day_txt}｜累计 {_fmt_yuan(sp_cum_stat['pnl'])} "
        f"(ROI {_fmt_roi(sp_cum_stat['pnl'], sp_cum_stat['staked'])})"
    )

    ent_day_txt = _fmt_yuan(ent_day_pnl) if ent_day_n > 0 else "今日无结算"
    body_lines.append(
        f"  趣味交叉(模型D)：{ent_day_txt}｜累计 {_fmt_yuan(ent_cum_pnl)} "
        f"(ROI {_fmt_roi(ent_cum_pnl, ent_cum_staked)})"
    )

    # =========================================================================
    # Section 2: 【2. 核心模拟盘结算与收益】
    # =========================================================================
    body_lines.append("")
    body_lines.append("【2. 核心模拟盘结算与收益】")
    clv_cum_txt = (
        f"{paper_cum_stat['clv'] * 100:+.2f}%"
        if paper_cum_stat["clv"] is not None
        else "待结算"
    )
    risk_txt = "🔴熔断" if is_halted else "🟢NORMAL"
    body_lines.append(
        f"  主账本：今日 {paper_day_stat['n']}单({paper_day_stat['w']}胜{paper_day_stat['l']}负 "
        f"{paper_day_stat['pnl']:+.0f}元)｜累计 {paper_cum_stat['n']}单({paper_cum_stat['w']}胜"
        f"{paper_cum_stat['l']}负 {paper_cum_stat['pnl']:+.0f}元｜均CLV {clv_cum_txt})｜"
        f"回撤 {rolling_dd * 100:.1f}%｜风控 {risk_txt}"
    )

    body_lines.append(f"  三色影子：{_summarize_shadow_tiers_inline(shadow_day)}")

    if st_day_stat["n"] > 0:
        if st_day_stat["n_clv"] > 0 and st_day_stat["clv_mean"] is not None:
            st_clv_txt = f"有效CLV {st_day_stat['clv_mean'] * 100:+.2f}%({st_day_stat['n_clv']}/{st_day_stat['n']})"
        else:
            st_clv_txt = f"有效CLV 无独立收盘(0/{st_day_stat['n']})"
        body_lines.append(
            f"  📐 让分/大小分二号模拟盘：今日 {st_day_stat['n']}单({st_day_stat['w']}胜{st_day_stat['l']}负"
            f"{st_day_stat['p']}走｜平推 {st_day_stat['flat_pnl']:+.0f}元 / 凯利 {st_day_stat['kelly_pnl']:+.0f}元｜"
            f"{st_clv_txt})｜累计 {st_cum_stat['n']}单({st_cum_pnl:+.0f}元)"
        )
        body_lines.extend(_format_st_proxy_details(st_day, max_rows=5))
    else:
        body_lines.append(
            f"  📐 让分/大小分二号模拟盘：今日无单｜累计 {st_cum_stat['n']}单({st_cum_pnl:+.0f}元)"
        )

    if sp_day_stat["n"] > 0:
        mirror_note = f"｜含照妖镜{sp_day_stat['mirror_n']}单" if sp_day_stat["mirror_n"] > 0 else ""
        body_lines.append(
            f"  竞彩模拟盘：今日 {sp_day_stat['n']}单({sp_day_stat['w']}胜{sp_day_stat['l']}负"
            f" {sp_day_stat['pnl']:+.0f}元{mirror_note})｜累计 {sp_cum_stat['n']}单"
            f"({sp_cum_stat['w']}胜{sp_cum_stat['l']}负 {sp_cum_stat['pnl']:+.0f}元)"
        )
    else:
        body_lines.append(
            f"  竞彩模拟盘：今日无单｜累计 {sp_cum_stat['n']}单"
            f"({sp_cum_stat['w']}胜{sp_cum_stat['l']}负 {sp_cum_stat['pnl']:+.0f}元)"
        )

    # =========================================================================
    # Section 3: 【3. 趣味交叉预测与赛事赛果】
    # =========================================================================
    body_lines.append("")
    body_lines.append("【3. 趣味交叉预测与赛事赛果】")

    # 3a) Yesterday / latest round settled results
    settled_preds = pd.DataFrame()
    if not live_preds_df.empty:
        sp_mask = (live_preds_df["status"] == "SETTLED") & (
            (live_preds_df["bj_date"] == review_bj_date)
            | (live_preds_df["sale_date_bj"] == prev_review_bj_date)
        )
        settled_preds = live_preds_df[sp_mask].copy()

    if not settled_preds.empty:
        hit_cnt = 0
        result_rows: list[str] = []
        # Map per-match MODEL_D_MAIN settled pnl
        pnl_by_key: dict[tuple[str, str], float] = {}
        if not ent_day_settled.empty:
            for r in ent_day_settled.itertuples(index=False):
                k = (str(r.sale_date_bj), str(r.match_key))
                pnl_by_key[k] = pnl_by_key.get(k, 0.0) + float(r.pnl_amt or 0.0)

        for r in settled_preds.itertuples(index=False):
            h_zh = to_chinese_team_name(str(r.home_team))
            a_zh = to_chinese_team_name(str(r.away_team))
            p_h = float(r.p_h2h_D) if r.p_h2h_D is not None else 0.5
            pick_home = p_h >= 0.5
            cons = int(r.consensus_h2h or 2)
            cons_tag = "3/3" if cons >= 3 else "2/1"
            pick_txt = f"主胜({cons_tag})" if pick_home else f"客胜({cons_tag})"
            hs = int(r.home_score) if r.home_score is not None else 0
            aws = int(r.away_score) if r.away_score is not None else 0
            hit = (hs > aws) if pick_home else (aws > hs)
            if hit:
                hit_cnt += 1
            hit_icon = "✅" if hit else "❌"
            k = (str(r.sale_date_bj), str(r.match_key))
            m_pnl = pnl_by_key.get(k)
            pnl_txt = f"{m_pnl:+.0f}元" if m_pnl is not None else "未下注"
            result_rows.append(f"    · {a_zh}@{h_zh}｜{pick_txt}｜{aws}-{hs}｜{hit_icon}｜{pnl_txt}")

        tot_r = len(settled_preds)
        hit_rate = (hit_cnt / tot_r * 100.0) if tot_r > 0 else 0.0
        body_lines.append(
            f"  昨日赛果(命中 {hit_cnt}/{tot_r} = {hit_rate:.1f}%｜模型D模拟 {ent_day_pnl:+.0f}元｜累计 {ent_cum_pnl:+.0f}元)："
        )
        max_res = 8
        body_lines.extend(result_rows[:max_res])
        if len(result_rows) > max_res:
            body_lines.append(f"    （其余 {len(result_rows) - max_res} 场见看板）")
    else:
        body_lines.append(
            f"  昨日赛果：暂无已结算趣味交叉记录（累计 {ent_cum_n}单｜{ent_cum_pnl:+.0f}元）"
        )

    # 3b) Upcoming schedule predictions
    upcoming_preds = pd.DataFrame()
    if not live_preds_df.empty:
        up_mask = live_preds_df["status"] == "PENDING"
        cand_up = live_preds_df[up_mask].copy()
        if not cand_up.empty:
            keep_rows = []
            for idx, r in cand_up.iterrows():
                t_iso = r.get("tipoff_utc")
                if t_iso:
                    try:
                        if parse_utc_iso(str(t_iso)) > now_dt:
                            keep_rows.append(idx)
                            continue
                    except Exception:
                        pass
                if str(r.get("sale_date_bj", "")) >= today_bj:
                    keep_rows.append(idx)
            upcoming_preds = cand_up.loc[keep_rows] if keep_rows else pd.DataFrame()

    if not upcoming_preds.empty:
        stake_by_key: dict[tuple[str, str], float] = {}
        if not ent_main.empty:
            pend_l = ent_main[ent_main["status"] == "PENDING"]
            for r in pend_l.itertuples(index=False):
                k = (str(r.sale_date_bj), str(r.match_key))
                stake_by_key[k] = stake_by_key.get(k, 0.0) + float(r.stake_amt or 0.0)

        up_lines: list[str] = []
        for r in upcoming_preds.itertuples(index=False):
            h_zh = to_chinese_team_name(str(r.home_team))
            a_zh = to_chinese_team_name(str(r.away_team))
            p_h = float(r.p_h2h_D) if r.p_h2h_D is not None else 0.5
            cons = int(r.consensus_h2h or 2)
            cons_tag = "3/3" if cons >= 3 else "2/1"
            pick_txt = f"主胜({cons_tag})" if p_h >= 0.5 else f"客胜({cons_tag})"
            tip_hm = ""
            if r.tipoff_utc:
                try:
                    tip_hm = parse_utc_iso(str(r.tipoff_utc)).astimezone(BJ_TZ).strftime("%H:%M") + " "
                except Exception:
                    tip_hm = ""
            stk = stake_by_key.get((str(r.sale_date_bj), str(r.match_key)), 0.0)
            stk_txt = f"模拟 {stk:.0f}元" if stk > 0 else "观望"
            up_lines.append(f"    · {tip_hm}{a_zh}@{h_zh}｜预测{pick_txt}｜{stk_txt}")

        body_lines.append(f"  今日/明日赛程预测(已生成 {len(up_lines)} 场)：")
        max_up = 8
        body_lines.extend(up_lines[:max_up])
        if len(up_lines) > max_up:
            body_lines.append(f"    （其余 {len(up_lines) - max_up} 场见看板）")
    else:
        # Fallback: show upcoming count from canonical matches table
        upcoming_cnt = 0
        if not matches_df.empty:
            for m in matches_df.itertuples(index=False):
                try:
                    tip_dt = parse_utc_iso(str(m.tipoff_utc))
                except Exception:
                    continue
                if tip_dt > now_dt and tip_dt.astimezone(BJ_TZ).strftime("%Y-%m-%d") in (today_bj, tomorrow_bj):
                    upcoming_cnt += 1
        if upcoming_cnt > 0:
            body_lines.append(
                f"  今日/明日赛程预测：未来 {upcoming_cnt} 场 NBA（待 22:00 封盘前生成）"
            )
        else:
            body_lines.append("  今日/明日赛程预测：暂无未开赛场次（待 22:00 封盘前生成）")

    # =========================================================================
    # Section 4: 【4. 云端运行体检｜过去 24 小时】 (Strictly 4 content lines)
    # =========================================================================
    body_lines.append("")
    body_lines.append("【4. 云端运行体检｜过去 24 小时】")
    body_lines.append(
        f"  抓取量：成功 {health['ok_runs_24h']} 次｜覆盖 {health['matches_24h']} 场｜"
        f"新增 {health['new_snaps_24h']} 条（累计 {health['total_snaps']} 条）｜最新 {health['latest_bj_hm']}"
    )
    body_lines.append(
        f"  机构完整度：Pinnacle 到齐 {health['pin_matches_24h']}/{health['matches_24h']} 场｜"
        f"场均在线机构 {health['avg_books_24h']:.1f} 家"
    )
    body_lines.append(
        f"  赛后回补：近24h比分/封盘回补 {health['yest_backfilled']}/{health['yest_total']} 场"
        f"（最近回补：{health['last_backfill_status']}）"
    )
    if health["anomalies"]:
        body_lines.append(
            f"  🔴 额度与预警：API 剩余 {api_rem_str}｜异常：{'；'.join(health['anomalies'])}"
        )
    else:
        body_lines.append(
            f"  额度与预警：API 剩余 {api_rem_str}｜🟢 过去24小时运行正常"
        )

    # =========================================================================
    # Section 5 (Saturday Only): 【5. 周度累计小结 (近7日)】
    # =========================================================================
    if is_saturday_summary:
        wk_finished = (
            int(
                (
                    (finished_matches["bj_date"] >= week_start_bj)
                    & (finished_matches["bj_date"] <= today_bj)
                ).sum()
            )
            if not finished_matches.empty
            else 0
        )
        wk_paper = _summarize_paper_slice(
            paper_df[(paper_df["bj_date"] >= week_start_bj) & (paper_df["bj_date"] <= today_bj)]
            if not paper_df.empty
            else pd.DataFrame()
        )
        wk_st = _summarize_st_proxy_slice(
            st_proxy_df[(st_proxy_df["bj_date"] >= week_start_bj) & (st_proxy_df["bj_date"] <= today_bj)]
            if not st_proxy_df.empty
            else pd.DataFrame()
        )
        wk_st_pnl = wk_st["kelly_pnl"] if wk_st["kelly_staked"] > 0 else wk_st["flat_pnl"]

        wk_sh = (
            shadow_df[(shadow_df["bj_date"] >= week_start_bj) & (shadow_df["bj_date"] <= today_bj)]
            if not shadow_df.empty
            else pd.DataFrame()
        )
        wk_sh_parts: list[str] = []
        for t in ("GREEN", "BLUE", "PURPLE"):
            sub = wk_sh[(wk_sh["tier"] == t) & (wk_sh["status"].isin(["WON", "LOST"]))] if not wk_sh.empty else pd.DataFrame()
            tpnl = float(sub["pnl_amt"].fillna(0.0).sum()) if not sub.empty else 0.0
            wk_sh_parts.append(f"{TIER_EMOJI[t]}{tpnl:+.0f}元")

        wk_sp = _summarize_sporttery_slice(
            sporttery_df[
                (sporttery_df["sale_date_bj"] >= week_start_bj)
                & (sporttery_df["sale_date_bj"] <= today_bj)
            ]
            if not sporttery_df.empty
            else pd.DataFrame()
        )
        wk_ent_df = (
            ent_main[
                (ent_main["bj_date"] >= week_start_bj)
                & (ent_main["bj_date"] <= today_bj)
                & (ent_main["status"].isin(["WON", "LOST", "PUSH"]))
            ]
            if not ent_main.empty
            else pd.DataFrame()
        )
        wk_ent_pnl = float(wk_ent_df["pnl_amt"].fillna(0.0).sum()) if not wk_ent_df.empty else 0.0

        body_lines.append("")
        body_lines.append(f"【5. 近 7 日周度累计小结 ({week_start_bj[5:]} ~ {today_bj[5:]})】")
        body_lines.append(
            f"  完赛 {wk_finished} 场｜主账本 {wk_paper['n']}单({wk_paper['w']}胜{wk_paper['l']}负 "
            f"{wk_paper['pnl']:+.0f}元)｜二号盘 {wk_st['n']}单({wk_st['w']}胜{wk_st['l']}负 {wk_st_pnl:+.0f}元)"
        )
        body_lines.append(
            f"  三色影子：{'｜'.join(wk_sh_parts)}｜竞彩 {wk_sp['pnl']:+.0f}元｜趣味交叉 {wk_ent_pnl:+.0f}元"
        )

    body = _truncate_digest_sections(body_lines, max_chars=MAX_DIGEST_BODY_CHARS)
    return title, body


def maybe_send_daily_digest(
    conn: sqlite3.Connection,
    cfg: dict[str, Any],
    *,
    now_utc: datetime | None = None,
    force: bool = False,
    sandbox_db_path: Path | None = None,
) -> bool:
    """
    Send the Daily 19:00 Beijing panoramic digest on the first valid scan at or after
    daily_digest_bj_hour (default 19:00 BJ / 11:00 UTC).
    Strictly deduplicated by `daily_digest_sent_date` (YYYY-MM-DD in Beijing Time)
    so GitHub Actions cron delays never cause a missed digest and never cause duplicates.
    Returns True if sent in this call, False if skipped/already sent today.
    """
    notif_cfg = cfg.get("notifications", {})
    if not force and not notif_cfg.get("daily_digest_enabled", True):
        return False

    now_dt = (now_utc or datetime.now(timezone.utc)).astimezone(timezone.utc)
    now_bj = now_dt.astimezone(BJ_TZ)
    today_bj = now_bj.strftime("%Y-%m-%d")
    target_hour = int(notif_cfg.get("daily_digest_bj_hour", 19))
    raw_weekday = notif_cfg.get("daily_digest_bj_weekday", None)
    target_weekday = int(raw_weekday) if raw_weekday is not None else None

    if not force:
        if target_weekday is not None and now_bj.weekday() != target_weekday:
            return False
        if now_bj.hour < target_hour:
            return False
        last_sent = get_kv_state(conn, "daily_digest_sent_date", "")
        if last_sent == today_bj:
            return False

    title, body = build_daily_digest(conn, cfg, now_utc=now_dt, sandbox_db_path=sandbox_db_path)
    res = dispatch_mobile_push(title, body)
    if any(res.values()) or force:
        set_kv_state(conn, "daily_digest_sent_date", today_bj)
        logger.info("Sent daily digest for %s -> %s", today_bj, res)
        return True
    return False


def main() -> None:
    parser = argparse.ArgumentParser(description="NBA Daily 19:00 Beijing Panoramic Review Digest")
    parser.add_argument(
        "--test",
        action="store_true",
        help="Send a preview Daily Digest to your phone now (does NOT update daily_digest_sent_date)",
    )
    parser.add_argument("--db", default=str(DEFAULT_DB_PATH))
    parser.add_argument("--settings", default=str(DEFAULT_SETTINGS_PATH))
    parser.add_argument("--sandbox-db", default=None, help="Optional path to entertainment_sandbox.db")
    args = parser.parse_args()

    cfg = load_settings(args.settings)
    init_db(args.db)
    conn = get_connection(args.db)
    sb_path = Path(args.sandbox_db) if args.sandbox_db else None
    try:
        if args.test:
            title, body = build_daily_digest(conn, cfg, sandbox_db_path=sb_path)
            print("=== Daily Digest Preview ===\n" + title + "\n" + body + "\n============================")
            res = dispatch_mobile_push(title, body)
            print("Push result:", res)
        else:
            sent = maybe_send_daily_digest(conn, cfg, sandbox_db_path=sb_path)
            print("Daily digest sent:", sent)
    finally:
        conn.close()


if __name__ == "__main__":
    main()
