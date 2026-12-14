"""
src/output/daily_digest.py — Mode 2 Daily 09:00 AM Beijing 3-Tier Review & Slate Digest.

Strictly deduplicated by Beijing Date (YYYY-MM-DD) in SQLite system_kv_state
(`daily_digest_sent_date`) so it fires AT MOST ONCE per Beijing day.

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
from src.input.odds_collector import parse_utc_iso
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


def build_daily_digest(
    conn: sqlite3.Connection,
    cfg: dict[str, Any],
    *,
    now_utc: datetime | None = None,
) -> tuple[str, str]:
    """
    Build the plain-Chinese 2-part 09:00 AM Beijing Daily Digest:
      (a) 【昨日结算复盘】
      (b) 【今日赛程与三色状态】
    """
    ensure_shadow_tables(conn)
    now_dt = (now_utc or datetime.now(timezone.utc)).astimezone(timezone.utc)
    now_bj = now_dt.astimezone(BJ_TZ)
    today_bj = now_bj.strftime("%Y-%m-%d")
    yesterday_bj = (now_bj - timedelta(days=1)).strftime("%Y-%m-%d")

    rc = cfg["risk_controls"]
    lv = cfg["channel_execution"]["low_vig_params"]
    min_ev = float(lv.get("min_ev", 0.03))
    bankroll = float(cfg.get("execution_safety", {}).get("bankroll_usd", 10000.0))

    rolling_dd = get_rolling_drawdown(conn, bankroll)
    rolling_clv = get_rolling_clv(conn, window=100, min_samples=100)
    is_halted = (rolling_dd >= float(rc["halt_max_drawdown"])) or (rolling_clv < float(rc["halt_rolling_100_clv"]))

    api_rem_str = get_kv_state(conn, "last_odds_api_remaining", "未知")
    api_low = False
    try:
        api_low = int(float(api_rem_str)) <= int(cfg.get("api", {}).get("min_remaining_credits", 20))
    except (TypeError, ValueError):
        pass

    shadow_df = pd.read_sql_query("SELECT * FROM shadow_daily_ledger ORDER BY tipoff_utc ASC", conn)
    if not shadow_df.empty:
        shadow_df["bj_date"] = shadow_df["tipoff_utc"].apply(_utc_to_bj_date)

    yest_df = shadow_df[shadow_df["bj_date"] == yesterday_bj] if not shadow_df.empty else pd.DataFrame()
    yest_games = int(yest_df["match_id"].nunique()) if not yest_df.empty else 0

    # Cumulative GREEN record
    cum_green = shadow_df[(shadow_df["tier"] == "GREEN") & (shadow_df["status"].isin(["WON", "LOST"]))] if not shadow_df.empty else pd.DataFrame()
    cg_w = int((cum_green["status"] == "WON").sum()) if not cum_green.empty else 0
    cg_l = int((cum_green["status"] == "LOST").sum()) if not cum_green.empty else 0
    cg_pnl = float(cum_green["pnl_amt"].fillna(0.0).sum()) if not cum_green.empty else 0.0

    # Today's slate (upcoming vs already started)
    today_matches = pd.read_sql_query("SELECT * FROM matches ORDER BY tipoff_utc ASC", conn)
    today_upcoming: list[str] = []
    today_started_cnt = 0

    shadow_today = shadow_df[shadow_df["bj_date"] == today_bj] if not shadow_df.empty else pd.DataFrame()
    if not today_matches.empty:
        for m in today_matches.itertuples(index=False):
            tip_dt = parse_utc_iso(str(m.tipoff_utc))
            if tip_dt.astimezone(BJ_TZ).strftime("%Y-%m-%d") != today_bj:
                continue
            if tip_dt <= now_dt:
                today_started_cnt += 1
                continue

            h_zh = to_chinese_team_name(m.home_team)
            a_zh = to_chinese_team_name(m.away_team)
            tip_hm = tip_dt.astimezone(BJ_TZ).strftime("%H:%M")

            m_sh = shadow_today[shadow_today["match_id"] == m.match_id] if not shadow_today.empty else pd.DataFrame()
            if not m_sh.empty:
                # Pick highest priority tier recorded (GREEN > BLUE > PURPLE)
                prio = {"GREEN": 0, "BLUE": 1, "PURPLE": 2}
                best_r = m_sh.assign(_p=m_sh["tier"].map(prio)).sort_values("_p").iloc[0]
                t_name = best_r["tier"]
                pick_zh = h_zh if best_r["side"] == "home" else a_zh
                floor_o = math.ceil(((1.0 + min_ev) / max(float(best_r["p_sharp"]), 1e-6)) * 100.0) / 100.0
                if t_name == "GREEN":
                    today_upcoming.append(
                        f"  🟢 {tip_hm} {a_zh}@{h_zh}｜买{pick_zh}@{best_r['target_book'].upper()} "
                        f"{float(best_r['odds_recorded']):.2f}(底线{floor_o:.2f})｜建议{float(best_r['stake_amt']):.0f}元"
                    )
                else:
                    tag = "🔵蓝灯观察" if t_name == "BLUE" else "🟣紫灯全量"
                    today_upcoming.append(
                        f"  {tag} {tip_hm} {a_zh}@{h_zh}｜看好{pick_zh}@{best_r['target_book'].upper()} "
                        f"{float(best_r['odds_recorded']):.2f}（已自动虚拟记账）"
                    )
            else:
                today_upcoming.append(f"  ⏳ {tip_hm} {a_zh}@{h_zh}（待进入赛前3小时窗口自动记账）")

    # Assemble title & body
    warn_lines: list[str] = []
    if is_halted:
        warn_lines.append("🔴【风控熔断预警】系统已触发 HALT_CIRCUIT_BREAKER 停机锁单！")
    if api_low:
        warn_lines.append(f"🔴【额度预警】The Odds API 剩余额度仅 {api_rem_str}（≤20 已休眠）！")

    title = (
        f"🔴 NBA早报预警｜{today_bj} 复盘与赛程"
        if warn_lines
        else f"☀️ NBA早报｜{today_bj} 三色复盘与今日赛程"
    )

    body_lines: list[str] = []
    if warn_lines:
        body_lines.extend(warn_lines)
        body_lines.append("")

    body_lines.append(f"【昨日结算复盘 ({yesterday_bj})】共 {yest_games} 场")
    body_lines.append(_format_tier_summary(yest_df, "GREEN"))
    body_lines.append(_format_tier_summary(yest_df, "BLUE"))
    body_lines.append(_format_tier_summary(yest_df, "PURPLE"))
    risk_txt = "🔴熔断" if is_halted else "🟢NORMAL"
    body_lines.append(
        f"  累计绿灯：{cg_w}胜{cg_l}负（{cg_pnl:+.0f}元）｜风控：{risk_txt}｜API余量：{api_rem_str}"
    )

    body_lines.append("")
    body_lines.append(f"【今日赛程与三色状态 ({today_bj})】")
    if today_upcoming:
        body_lines.extend(today_upcoming[:12])
    else:
        body_lines.append("  今日暂无未开赛 NBA 场次。")
    if today_started_cnt > 0:
        body_lines.append(f"  （另有 {today_started_cnt} 场今日早场已开赛，均已自动录账留待明日结算）")

    return title, "\n".join(body_lines)


def maybe_send_daily_digest(
    conn: sqlite3.Connection,
    cfg: dict[str, Any],
    *,
    now_utc: datetime | None = None,
    force: bool = False,
) -> bool:
    """
    Send daily digest once per Beijing day at/after daily_digest_bj_hour (default 09:00 BJ).
    Returns True if sent in this call, False if skipped/already sent today.
    """
    notif_cfg = cfg.get("notifications", {})
    if not force and not notif_cfg.get("daily_digest_enabled", True):
        return False

    now_dt = (now_utc or datetime.now(timezone.utc)).astimezone(timezone.utc)
    now_bj = now_dt.astimezone(BJ_TZ)
    today_bj = now_bj.strftime("%Y-%m-%d")
    target_hour = int(notif_cfg.get("daily_digest_bj_hour", 9))

    if not force:
        if now_bj.hour < target_hour or now_bj.hour >= target_hour + 3:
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
    parser = argparse.ArgumentParser(description="NBA Daily 09:00 AM Beijing Digest")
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
