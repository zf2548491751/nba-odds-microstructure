"""
src/output/daily_digest.py — Mode 2 Weekly Saturday 19:00 Beijing 3-Tier Review & Slate Digest.

Strictly deduplicated by Beijing Date (YYYY-MM-DD) in SQLite system_kv_state
(`daily_digest_sent_date`) so it fires AT MOST ONCE per target Saturday.

CLI one-line preview push to WeChat PushPlus / Bark:
    python -m src.output.daily_digest --test
"""
from __future__ import annotations

import argparse
import logging
import math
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

TIER_EMOJI = {"GREEN": "🟢 绿灯", "BLUE": "🔵 蓝灯", "PURPLE": "🟣 紫灯"}


def _utc_to_bj_date(ts_str: str) -> str:
    dt = parse_utc_iso(ts_str).astimezone(BJ_TZ)
    return dt.strftime("%Y-%m-%d")


def _format_tier_summary(df: pd.DataFrame, tier: str) -> str:
    sub = df[df["tier"] == tier] if not df.empty else pd.DataFrame()
    if sub.empty:
        return f"  {TIER_EMOJI[tier]}：0 单"
    settled = sub[sub["status"].isin(["WON", "LOST"])]
    wins = int((settled["status"] == "WON").sum())
    losses = int((settled["status"] == "LOST").sum())
    pnl = float(settled["pnl_amt"].fillna(0.0).sum()) if not settled.empty else 0.0
    clv_s = sub["clv_pct"].dropna()
    clv_txt = f"{clv_s.mean()*100:+.2f}%" if not clv_s.empty else "待结算"
    return f"  {TIER_EMOJI[tier]}：{len(sub)} 单（{wins}胜{losses}负｜虚拟盈亏 {pnl:+.0f} 元｜均CLV {clv_txt}）"


def _format_st_proxy_summary(df: pd.DataFrame) -> str:
    if df.empty:
        return "  📐 让分/大小分二号模拟盘：0 单"
    settled = df[df["status"].isin(["WON", "LOST", "PUSH"])]
    wins = int((settled["status"] == "WON").sum())
    losses = int((settled["status"] == "LOST").sum())
    pushes = int((settled["status"] == "PUSH").sum())
    flat_pnl = float(settled["pnl_amt"].fillna(0.0).sum()) if not settled.empty else 0.0
    kelly_pnl = (
        float(settled["kelly_pnl_amt"].fillna(0.0).sum())
        if (not settled.empty and "kelly_pnl_amt" in settled.columns)
        else 0.0
    )
    valid_clv = df["clv_pct"].dropna()
    n_clv = int(len(valid_clv))
    if n_clv > 0:
        clv_txt = f"有效CLV {valid_clv.mean()*100:+.2f}%({n_clv}/{len(df)})"
    else:
        clv_txt = f"有效CLV 无独立收盘(0/{len(df)})"
    return (
        f"  📐 让分/大小分二号模拟盘：{len(df)} 单（{wins}胜{losses}负{pushes}走｜"
        f"平推 {flat_pnl:+.0f}元 / 凯利 {kelly_pnl:+.0f}元｜{clv_txt}）"
    )


def _format_st_proxy_details(df: pd.DataFrame, max_rows: int = 5) -> list[str]:
    """Expand up to max_rows settled S/T simulation bets; returns empty list if none settled."""
    if df.empty:
        return []
    settled = df[df["status"].isin(["WON", "LOST", "PUSH"])].copy()
    if settled.empty:
        return []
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
    return out


def compute_collector_health_24h(
    conn: sqlite3.Connection,
    cfg: dict[str, Any],
    *,
    now_utc: datetime | None = None,
    window_hours: int = 24,
) -> dict[str, Any]:
    """
    Aggregate past-`window_hours` (24h or 168h/7d) cloud collector & backfill health metrics and anomaly flags.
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

    # 1. Collector run counts in past window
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

    # 2. Snapshot volume & latest snapshot time (Beijing HH:MM)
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
        if (latest_cap_iso and window_hours >= 168)
        else (
            parse_utc_iso(str(latest_cap_iso)).astimezone(BJ_TZ).strftime("%H:%M")
            if latest_cap_iso
            else "无"
        )
    )

    # 3. Bookmaker completeness over active snapshots in window (captured or last_seen)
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

    # 4. Finished-game score/closing-line backfill progress over [start_bj, today_bj]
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

    # 5. Latest The Odds API remaining credits (collector_runs preferred, fallback to kv_state)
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

    # 6. Anomaly rules (any triggers 🔴 in top banner AND health section)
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


def build_daily_digest(
    conn: sqlite3.Connection,
    cfg: dict[str, Any],
    *,
    now_utc: datetime | None = None,
) -> tuple[str, str]:
    """
    Build the plain-Chinese 3-part Weekly Saturday 19:00 Beijing Digest:
      (a) 【近7日结算复盘】 (past 7 Beijing days inclusive: today-6d .. today)
      (b) 【明日赛程与三色状态】 (tomorrow's upcoming NBA slate in Beijing date)
      (c) 【☁️ 云端抓取体检｜过去 7 天】 (4 plain-Chinese lines)
    """
    ensure_shadow_tables(conn)
    now_dt = (now_utc or datetime.now(timezone.utc)).astimezone(timezone.utc)
    now_bj = now_dt.astimezone(BJ_TZ)
    today_bj = now_bj.strftime("%Y-%m-%d")
    week_start_bj = (now_bj - timedelta(days=6)).strftime("%Y-%m-%d")
    tomorrow_bj = (now_bj + timedelta(days=1)).strftime("%Y-%m-%d")

    rc = cfg["risk_controls"]
    lv = cfg["channel_execution"]["low_vig_params"]
    min_ev = float(lv.get("min_ev", 0.03))
    bankroll = float(cfg.get("execution_safety", {}).get("bankroll_usd", 10000.0))

    rolling_dd = get_rolling_drawdown(conn, bankroll)
    rolling_clv = get_rolling_clv(conn, window=100, min_samples=100)
    is_halted = (rolling_dd >= float(rc["halt_max_drawdown"])) or (rolling_clv < float(rc["halt_rolling_100_clv"]))

    health = compute_collector_health_24h(conn, cfg, now_utc=now_dt, window_hours=168)
    api_rem_int = health["api_rem_int"]
    api_rem_str = f"{api_rem_int}/500" if api_rem_int is not None else "未知"
    api_low = api_rem_int is not None and api_rem_int <= int(cfg.get("api", {}).get("min_remaining_credits", 20))

    shadow_df = pd.read_sql_query("SELECT * FROM shadow_daily_ledger ORDER BY tipoff_utc ASC", conn)
    if not shadow_df.empty:
        shadow_df["bj_date"] = shadow_df["tipoff_utc"].apply(_utc_to_bj_date)

    review_df = (
        shadow_df[(shadow_df["bj_date"] >= week_start_bj) & (shadow_df["bj_date"] <= today_bj)]
        if not shadow_df.empty
        else pd.DataFrame()
    )
    review_games = int(review_df["match_id"].nunique()) if not review_df.empty else 0

    st_proxy_df = pd.read_sql_query("SELECT * FROM shadow_st_proxy_ledger ORDER BY tipoff_utc ASC", conn)
    if not st_proxy_df.empty:
        st_proxy_df["bj_date"] = st_proxy_df["tipoff_utc"].apply(_utc_to_bj_date)
    st_proxy_review = (
        st_proxy_df[(st_proxy_df["bj_date"] >= week_start_bj) & (st_proxy_df["bj_date"] <= today_bj)]
        if not st_proxy_df.empty
        else pd.DataFrame()
    )

    # Cumulative GREEN record
    cum_green = shadow_df[(shadow_df["tier"] == "GREEN") & (shadow_df["status"].isin(["WON", "LOST"]))] if not shadow_df.empty else pd.DataFrame()
    cg_w = int((cum_green["status"] == "WON").sum()) if not cum_green.empty else 0
    cg_l = int((cum_green["status"] == "LOST").sum()) if not cum_green.empty else 0
    cg_pnl = float(cum_green["pnl_amt"].fillna(0.0).sum()) if not cum_green.empty else 0.0

    # Tomorrow's upcoming slate (Beijing date = tomorrow_bj, plus any rare unstarted late-night today_bj games)
    all_matches = pd.read_sql_query("SELECT * FROM matches ORDER BY tipoff_utc ASC", conn)
    upcoming_lines: list[str] = []

    shadow_tomorrow = shadow_df[shadow_df["bj_date"] == tomorrow_bj] if not shadow_df.empty else pd.DataFrame()
    if not all_matches.empty:
        for m in all_matches.itertuples(index=False):
            tip_dt = parse_utc_iso(str(m.tipoff_utc))
            tip_bj_date = tip_dt.astimezone(BJ_TZ).strftime("%Y-%m-%d")
            if tip_bj_date != tomorrow_bj:
                continue
            if tip_dt <= now_dt:
                continue

            h_zh = to_chinese_team_name(m.home_team)
            a_zh = to_chinese_team_name(m.away_team)
            tip_hm = tip_dt.astimezone(BJ_TZ).strftime("%H:%M")

            m_sh = shadow_tomorrow[shadow_tomorrow["match_id"] == m.match_id] if not shadow_tomorrow.empty else pd.DataFrame()
            if not m_sh.empty:
                # Pick highest priority tier recorded (GREEN > BLUE > PURPLE)
                prio = {"GREEN": 0, "BLUE": 1, "PURPLE": 2}
                best_r = m_sh.assign(_p=m_sh["tier"].map(prio)).sort_values("_p").iloc[0]
                t_name = best_r["tier"]
                pick_zh = h_zh if best_r["side"] == "home" else a_zh
                floor_o = math.ceil(((1.0 + min_ev) / max(float(best_r["p_sharp"]), 1e-6)) * 100.0) / 100.0
                if t_name == "GREEN":
                    upcoming_lines.append(
                        f"  🟢 {tip_hm} {a_zh}@{h_zh}｜买{pick_zh}@{best_r['target_book'].upper()} "
                        f"{float(best_r['odds_recorded']):.2f}(底线{floor_o:.2f})｜建议{float(best_r['stake_amt']):.0f}元"
                    )
                else:
                    tag = "🔵蓝灯观察" if t_name == "BLUE" else "🟣紫灯全量"
                    upcoming_lines.append(
                        f"  {tag} {tip_hm} {a_zh}@{h_zh}｜看好{pick_zh}@{best_r['target_book'].upper()} "
                        f"{float(best_r['odds_recorded']):.2f}（已自动虚拟记账）"
                    )
            else:
                upcoming_lines.append(f"  ⏳ {tip_hm} {a_zh}@{h_zh}（待进入赛前3小时窗口自动记账）")

    # Assemble title & top warning banner
    warn_lines: list[str] = []
    if is_halted:
        warn_lines.append("🔴【风控熔断预警】系统已触发 HALT_CIRCUIT_BREAKER 停机锁单！")
    if api_low:
        warn_lines.append(f"🔴【额度预警】The Odds API 剩余额度仅 {api_rem_str}（≤20 已休眠）！")
    if health["anomalies"]:
        warn_lines.append(f"🔴【云端抓取异常】{'；'.join(health['anomalies'])}，请及时检查！")

    title = (
        f"🔴 NBA周报预警｜{today_bj} 近7日复盘与赛程"
        if warn_lines
        else f"📊 NBA周报｜{today_bj} 近7日三色复盘与明日赛程"
    )

    body_lines: list[str] = []
    if warn_lines:
        body_lines.extend(warn_lines)
        body_lines.append("")

    body_lines.append(f"【近7日结算复盘 ({week_start_bj} ~ {today_bj})】共 {review_games} 场")
    body_lines.append(_format_tier_summary(review_df, "GREEN"))
    body_lines.append(_format_tier_summary(review_df, "BLUE"))
    body_lines.append(_format_tier_summary(review_df, "PURPLE"))
    body_lines.append(_format_st_proxy_summary(st_proxy_review))
    body_lines.extend(_format_st_proxy_details(st_proxy_review, max_rows=5))
    risk_txt = "🔴熔断" if is_halted else "🟢NORMAL"
    body_lines.append(
        f"  累计绿灯：{cg_w}胜{cg_l}负（{cg_pnl:+.0f}元）｜风控：{risk_txt}｜API余量：{api_rem_str}"
    )

    body_lines.append("")
    body_lines.append(f"【明日赛程与三色状态 ({tomorrow_bj})】")
    if upcoming_lines:
        body_lines.extend(upcoming_lines[:12])
    else:
        body_lines.append("  明日暂无未开赛 NBA 场次。")

    # Section 3: Strictly 4 plain-Chinese lines of 7-day Cloud Collector Health
    body_lines.append("")
    body_lines.append("【☁️ 云端抓取体检｜过去 7 天】")
    body_lines.append(
        f"  抓取量：成功 {health['ok_runs_24h']} 次｜覆盖 {health['matches_24h']} 场｜"
        f"新增 {health['new_snaps_24h']} 条（累计 {health['total_snaps']} 条）｜最新 {health['latest_bj_hm']}"
    )
    body_lines.append(
        f"  机构完整度：Pinnacle 到齐 {health['pin_matches_24h']}/{health['matches_24h']} 场｜"
        f"场均在线机构 {health['avg_books_24h']:.1f} 家"
    )
    body_lines.append(
        f"  赛后回补与备份：近7日比分/封盘回补 {health['yest_backfilled']}/{health['yest_total']} 场"
        f"（最近回补：{health['last_backfill_status']}）"
    )
    if health["anomalies"]:
        body_lines.append(
            f"  🔴 剩余额度与预警：API 剩余 {api_rem_str}｜异常：{'；'.join(health['anomalies'])}"
        )
    else:
        body_lines.append(
            f"  剩余额度与预警：API 剩余 {api_rem_str}｜🟢 过去7天运行正常"
        )

    return title, "\n".join(body_lines)


def maybe_send_daily_digest(
    conn: sqlite3.Connection,
    cfg: dict[str, Any],
    *,
    now_utc: datetime | None = None,
    force: bool = False,
) -> bool:
    """
    Send weekly digest once per target weekday (default Saturday=5) on the first valid scan
    at or after daily_digest_bj_hour (default 19:00 BJ / 11:00 UTC).
    Strictly deduplicated by `daily_digest_sent_date` so GitHub Actions cron delays
    never cause a missed digest and never cause duplicate sends.
    Returns True if sent in this call, False if skipped/already sent on this target date.
    """
    notif_cfg = cfg.get("notifications", {})
    if not force and not notif_cfg.get("daily_digest_enabled", True):
        return False

    now_dt = (now_utc or datetime.now(timezone.utc)).astimezone(timezone.utc)
    now_bj = now_dt.astimezone(BJ_TZ)
    today_bj = now_bj.strftime("%Y-%m-%d")
    target_hour = int(notif_cfg.get("daily_digest_bj_hour", 19))
    raw_weekday = notif_cfg.get("daily_digest_bj_weekday", 5)
    target_weekday = int(raw_weekday) if raw_weekday is not None else None

    if not force:
        if target_weekday is not None and now_bj.weekday() != target_weekday:
            return False
        if now_bj.hour < target_hour:
            return False
        last_sent = get_kv_state(conn, "daily_digest_sent_date", "")
        if last_sent == today_bj:
            return False

    title, body = build_daily_digest(conn, cfg, now_utc=now_dt)
    res = dispatch_mobile_push(title, body)
    if any(res.values()) or force:
        set_kv_state(conn, "daily_digest_sent_date", today_bj)
        logger.info("Sent daily digest for %s -> %s", today_bj, res)
        return True
    return False


def main() -> None:
    parser = argparse.ArgumentParser(description="NBA Weekly Saturday 19:00 Beijing Digest")
    parser.add_argument("--test", action="store_true", help="Send a preview Daily Digest to your phone now")
    parser.add_argument("--db", default=str(DEFAULT_DB_PATH))
    parser.add_argument("--settings", default=str(DEFAULT_SETTINGS_PATH))
    args = parser.parse_args()

    cfg = load_settings(args.settings)
    init_db(args.db)
    conn = get_connection(args.db)
    try:
        if args.test:
            title, body = build_daily_digest(conn, cfg)
            print("=== Daily Digest Preview ===\n" + title + "\n" + body + "\n============================")
            res = dispatch_mobile_push(title, body)
            print("Push result:", res)
        else:
            sent = maybe_send_daily_digest(conn, cfg)
            print("Daily digest sent:", sent)
    finally:
        conn.close()


if __name__ == "__main__":
    main()
