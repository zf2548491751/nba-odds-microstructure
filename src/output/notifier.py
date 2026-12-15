"""
src/output/notifier.py — Mobile Push Notifier (Bark / PushPlus) & Anti-Spam Dedup.

Features:
- Supports BARK_PUSH_URL (POST JSON: title / body / group="NBA信号")
- Supports PUSHPLUS_TOKEN (POST JSON to https://www.pushplus.plus/send: token / title / content / template="txt")
- Silently skips without error if neither env var is configured.
- Ultra-clean 4-line plain-Chinese Green Card template + Red Risk/Quota alert template.
- SQLite anti-spam deduplication on (match_id, side, bookmaker):
  Only re-notifies if odds improved AND EV increased by >= +1.5% (0.015).

CLI one-line test:
    python -m src.output.notifier --test
"""
from __future__ import annotations

import argparse
import json
import logging
import math
import sqlite3
from datetime import datetime, timezone
from typing import Any, Sequence

import requests

from src.input.db_manager import _get_env_with_windows_registry_fallback
from src.input.nba_schedule_sync import to_chinese_team_name

logger = logging.getLogger(__name__)

PUSHPLUS_API_URL = "https://www.pushplus.plus/send"


# ---------------------------------------------------------------------------
# SQLite Anti-Spam Deduplication Table
# ---------------------------------------------------------------------------

def ensure_notification_table(conn: sqlite3.Connection) -> None:
    """Create notification_log table for anti-spam deduplication (isolated from canonical tables)."""
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS notification_log (
            notif_id    INTEGER PRIMARY KEY AUTOINCREMENT,
            match_id    TEXT NOT NULL,
            side        TEXT NOT NULL,
            bookmaker   TEXT NOT NULL,
            odds_sent   REAL NOT NULL,
            ev_sent     REAL NOT NULL,
            sent_utc    TEXT NOT NULL
        );
        """
    )
    conn.commit()


def should_send_green_card(
    conn: sqlite3.Connection,
    match_id: str,
    side: str,
    bookmaker: str,
    current_odds: float,
    current_ev: float,
    *,
    min_ev_upgrade: float = 0.015,
) -> bool:
    """
    Anti-spam guard:
    - First time for (match_id, side, bookmaker) -> True.
    - Already sent -> True ONLY if current_odds > prev_odds AND current_ev >= prev_ev + 0.015.
    """
    ensure_notification_table(conn)
    row = conn.execute(
        """
        SELECT odds_sent, ev_sent
          FROM notification_log
         WHERE match_id = ?
           AND side = ?
           AND bookmaker = ?
         ORDER BY notif_id DESC
         LIMIT 1
        """,
        (match_id, side, bookmaker.lower()),
    ).fetchone()
    if row is None:
        return True
    prev_odds = float(row["odds_sent"])
    prev_ev = float(row["ev_sent"])
    return bool(float(current_odds) > prev_odds and float(current_ev) >= prev_ev + float(min_ev_upgrade))


def record_sent_notification(
    conn: sqlite3.Connection,
    match_id: str,
    side: str,
    bookmaker: str,
    odds_sent: float,
    ev_sent: float,
) -> None:
    ensure_notification_table(conn)
    now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    with conn:
        conn.execute(
            """
            INSERT INTO notification_log (match_id, side, bookmaker, odds_sent, ev_sent, sent_utc)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (match_id, side, bookmaker.lower(), float(odds_sent), float(ev_sent), now_iso),
        )


def should_send_daily_system_alert(conn: sqlite3.Connection, alert_key: str) -> bool:
    """Deduplicate system risk/quota alerts to at most once per UTC calendar day."""
    ensure_notification_table(conn)
    today_prefix = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    row = conn.execute(
        """
        SELECT 1
          FROM notification_log
         WHERE match_id = ?
           AND sent_utc LIKE ?
         LIMIT 1
        """,
        (f"SYS_ALERT:{alert_key}", f"{today_prefix}%"),
    ).fetchone()
    return row is None


def record_system_alert(conn: sqlite3.Connection, alert_key: str) -> None:
    record_sent_notification(conn, f"SYS_ALERT:{alert_key}", "system", "system", 0.0, 0.0)


def should_send_st_proxy_card(
    conn: sqlite3.Connection,
    match_id: str,
    market_type: str,
) -> bool:
    """Strictly deduplicate Account #2 spreads/totals push by (match_id, market_type): at most once."""
    ensure_notification_table(conn)
    row = conn.execute(
        """
        SELECT 1
          FROM notification_log
         WHERE match_id = ?
           AND side = ?
         LIMIT 1
        """,
        (f"ST_PROXY:{match_id}", str(market_type).lower()),
    ).fetchone()
    return row is None


def record_sent_st_proxy_card(
    conn: sqlite3.Connection,
    match_id: str,
    market_type: str,
    bookmaker: str,
    odds_sent: float,
    ev_sent: float,
) -> None:
    record_sent_notification(
        conn,
        f"ST_PROXY:{match_id}",
        str(market_type).lower(),
        bookmaker.lower(),
        odds_sent,
        ev_sent,
    )


def format_st_proxy_card_message(
    *,
    market_type: str,
    home_team: str,
    away_team: str,
    side: str,
    soft_main_line: float,
    pin_main_line: float,
    target_book: str,
    mins_to_tipoff: float,
    alert_odds: float,
    ev: float,
    kelly_stake_amt: float,
    kelly_stake_pct: float,
) -> tuple[str, str]:
    """
    Build exact 4-line plain-Chinese Account #2 (Spreads/Totals Proxy) simulation alert.
    Clearly distinguished from H2H 🟢 Green Card by 【📐 让分模拟】 / 【📐 大小分模拟】 prefix.
    """
    home_zh = to_chinese_team_name(home_team)
    away_zh = to_chinese_team_name(away_team)
    mins_int = max(1, int(round(float(mins_to_tipoff))))
    if market_type == "spreads":
        tag = "📐 让分模拟"
        if side == "home":
            pick_desc = f"主队 {home_zh} {soft_main_line:+g}"
        else:
            pick_desc = f"客队 {away_zh} {-soft_main_line:+g}"
    else:
        tag = "📐 大小分模拟"
        pick_desc = f"全场{'大分' if side == 'over' else '小分'} {soft_main_line:g}"

    title = f"【{tag}】{away_zh} @ {home_zh}｜{pick_desc} @{target_book.upper()}"
    lines = [
        f"比赛：{away_zh} @ {home_zh}（距开赛 {mins_int} 分钟｜二号模拟盘）",
        f"方向：{pick_desc}（Pinnacle主线 {pin_main_line:+g}）",
        f"平台：{target_book.upper()} 赔率 {alert_odds:.2f}（代理EV {ev*100:+.2f}%）",
        f"注码：1/8凯利 {kelly_stake_amt:,.0f} 元（{kelly_stake_pct*100:.2f}%）｜平推对照 100 元",
    ]
    return title, "\n".join(lines)


def should_send_sporttery_alert(
    conn: sqlite3.Connection,
    sale_date_bj: str,
    ticket_id: str,
) -> bool:
    """Deduplicate Sporttery 21:42 pre-close alert strictly by ticket_id (at most once)."""
    ensure_notification_table(conn)
    row = conn.execute(
        """
        SELECT 1
          FROM notification_log
         WHERE match_id = ?
           AND side = ?
         LIMIT 1
        """,
        (f"SPORTTERY:{sale_date_bj}", str(ticket_id)),
    ).fetchone()
    return row is None


def record_sent_sporttery_alert(
    conn: sqlite3.Connection,
    sale_date_bj: str,
    ticket_id: str,
    odds_sent: float,
    ev_sent: float,
) -> None:
    record_sent_notification(
        conn,
        f"SPORTTERY:{sale_date_bj}",
        str(ticket_id),
        "sporttery",
        odds_sent,
        ev_sent,
    )


def format_sporttery_card_message(ticket: dict[str, Any]) -> tuple[str, str]:
    """
    Build exact 4-line plain-Chinese Sporttery 22:00 pre-close alert.
    Only invoked for positive-EV SINGLE (>=2%) or PARLAY_2X1 (>=3%); NEVER for MIRROR_BEST_2X1.
    """
    ttype = str(ticket.get("ticket_type") or "SINGLE")
    legs = ticket.get("legs") or json.loads(str(ticket.get("legs_json") or "[]"))
    tag = "🎟️ 竞彩单固模拟" if ttype == "SINGLE" else "🎟️ 竞彩2串1模拟"
    v_flag = ticket.get("verify_flag")
    warn_suffix = " ⚠️请复核伤停/错盘" if v_flag else ""

    leg_descs: list[str] = []
    for lg in legs:
        h_zh = to_chinese_team_name(str(lg["home_team"]))
        a_zh = to_chinese_team_name(str(lg["away_team"]))
        mtype = str(lg["market_type"])
        side = str(lg["side"])
        if mtype == "h2h":
            pick = f"{h_zh}胜" if side == "home" else f"{a_zh}胜"
        elif mtype == "spreads":
            ln = float(lg["sporttery_line"])
            pick = f"主{ln:+g}" if side == "home" else f"客{-ln:+g}"
        else:
            ln = float(lg["sporttery_line"])
            pick = f"大分{ln:g}" if side == "over" else f"小分{ln:g}"
        leg_descs.append(f"{a_zh}@{h_zh}({pick} @{float(lg['sporttery_odds']):.2f})")

    title = f"【{tag}】{ticket.get('sale_date_bj', '')} 22:00封盘前提醒{warn_suffix}"
    lines = [
        f"组合：{' + '.join(leg_descs)}",
        f"综合赔率：{float(ticket['combined_odds']):.2f}｜代理胜率 {float(ticket['combined_prob'])*100:.1f}%",
        f"估算优势：EV {float(ticket['ticket_ev'])*100:+.2f}%{warn_suffix}",
        f"建议注码：{float(ticket['stake_amt']):.0f} 元（2元整数倍向下取整｜独立竞彩模拟盘）",
    ]
    return title, "\n".join(lines)


# ---------------------------------------------------------------------------
# Ultra-Simple Plain-Chinese Message Templates
# ---------------------------------------------------------------------------

def format_green_card_message(
    *,
    home_team: str,
    away_team: str,
    side: str,
    target_book: str,
    mins_to_tipoff: float,
    alert_odds: float,
    p_final: float,
    min_ev: float,
    stake_amt: float,
    stake_pct: float,
    ev: float,
    paper_trading: bool = True,
) -> tuple[str, str]:
    """
    Build exact 4-line plain-Chinese Green Card notification (zero jargon).
    Returns (title, body).
    """
    home_zh = to_chinese_team_name(home_team)
    away_zh = to_chinese_team_name(away_team)
    pick_team = home_zh if side == "home" else away_zh
    mode_tag = "模拟盘" if paper_trading else "实盘"
    mins_int = max(1, int(round(float(mins_to_tipoff))))
    floor_odds = math.ceil(((1.0 + float(min_ev)) / max(float(p_final), 1e-6)) * 100.0) / 100.0
    book_disp = str(target_book).upper()

    title = f"🟢 NBA信号｜{pick_team} 胜（{mode_tag}）"
    lines = [
        f"比赛：{away_zh} @ {home_zh}（距开赛约 {mins_int} 分钟）",
        f"怎么买：在 {book_disp} 买 {pick_team} 胜（全场独赢含加时）",
        f"看赔率：当前 {float(alert_odds):.2f}（底线 {floor_odds:.2f}，低于底线放弃）",
        f"买多少：建议 {float(stake_amt):.0f} 元（占本金 {float(stake_pct) * 100:.2f}%，优势 +{float(ev) * 100:.1f}%）",
    ]
    return title, "\n".join(lines)


def format_risk_alert_message(alert_type: str, detail: str) -> tuple[str, str]:
    """Build red alert message for HALT_CIRCUIT_BREAKER or low API quota sleep."""
    if alert_type == "HALT_CIRCUIT_BREAKER":
        title = "🔴 风控熔断提醒｜NBA 系统已自动停机"
    else:
        title = "🔴 额度提醒｜免费 API 余额不足已自动休眠"
    return title, detail


# ---------------------------------------------------------------------------
# Multi-Channel Mobile Push Dispatcher (Bark + PushPlus)
# ---------------------------------------------------------------------------

def dispatch_mobile_push(
    title: str,
    body: str,
    *,
    bark_url: str | None = None,
    pushplus_token: str | None = None,
    timeout: int = 12,
) -> dict[str, bool]:
    """
    Send mobile push to any configured channel (BARK_PUSH_URL and/or PUSHPLUS_TOKEN).
    If neither is configured, silently skips and returns {}.
    """
    eff_bark = (
        bark_url
        if bark_url is not None
        else _get_env_with_windows_registry_fallback("BARK_PUSH_URL")
    ).strip()
    eff_pp = (
        pushplus_token
        if pushplus_token is not None
        else _get_env_with_windows_registry_fallback("PUSHPLUS_TOKEN")
    ).strip()

    results: dict[str, bool] = {}

    if eff_bark:
        try:
            resp = requests.post(
                eff_bark,
                json={"title": title, "body": body, "group": "NBA信号"},
                timeout=timeout,
            )
            ok = 200 <= resp.status_code < 300
            results["bark"] = ok
            if not ok:
                logger.warning("Bark push HTTP %d: %s", resp.status_code, resp.text[:150])
        except requests.RequestException as exc:
            logger.warning("Bark push failed: %s", exc)
            results["bark"] = False

    if eff_pp:
        try:
            resp = requests.post(
                PUSHPLUS_API_URL,
                json={
                    "token": eff_pp,
                    "title": title,
                    "content": body,
                    "template": "txt",
                },
                timeout=timeout,
            )
            ok = 200 <= resp.status_code < 300
            if ok:
                try:
                    j = resp.json()
                    ok = int(j.get("code", 200)) == 200
                except ValueError:
                    pass
            results["pushplus"] = ok
            if not ok:
                logger.warning("PushPlus push HTTP %d: %s", resp.status_code, resp.text[:150])
        except requests.RequestException as exc:
            logger.warning("PushPlus push failed: %s", exc)
            results["pushplus"] = False

    return results


# ---------------------------------------------------------------------------
# Existing Standard JSON Payload Builder & Generic Webhook (Preserved)
# ---------------------------------------------------------------------------

def build_signal_payload(
    *,
    match_id: str,
    home_team: str,
    away_team: str,
    side: str,
    market_type: str,
    target_book: str,
    p_sharp: float,
    p_final: float,
    residual_logit: float,
    odds_target: float,
    ev: float,
    stake_pct: float,
    stake_amt: float,
    action: str,
    top_3_shap_reasons: Sequence[dict[str, Any]] | None = None,
    paper_trading: bool = True,
) -> dict[str, Any]:
    """Construct canonical alert payload for logging and webhook delivery."""
    return {
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "paper_trading": bool(paper_trading),
        "action": action,
        "match_id": match_id,
        "matchup": f"{away_team} @ {home_team}",
        "market_type": market_type,
        "target_book": target_book,
        "side": side,
        "p_sharp": round(float(p_sharp), 5),
        "p_final": round(float(p_final), 5),
        "residual_logit": round(float(residual_logit), 5),
        "odds_target": round(float(odds_target), 4),
        "ev": round(float(ev), 4),
        "stake_pct": round(float(stake_pct), 5),
        "stake_amt": round(float(stake_amt), 2),
        "top_3_shap_reasons": list(top_3_shap_reasons or []),
    }


def send_webhook_alert(
    payload: dict[str, Any],
    webhook_url: str | None = None,
    timeout: int = 10,
) -> bool:
    """Dispatch JSON payload to configured generic webhook; logs locally if URL is unset."""
    if not webhook_url:
        logger.info("SIGNAL_ALERT (local log): %s", json.dumps(payload, ensure_ascii=False))
        return True
    try:
        resp = requests.post(webhook_url, json=payload, timeout=timeout)
        if 200 <= resp.status_code < 300:
            return True
        logger.warning("Webhook returned HTTP %d: %s", resp.status_code, resp.text[:200])
        return False
    except requests.RequestException as exc:
        logger.warning("Webhook dispatch failed: %s", exc)
        return False


def main() -> None:
    parser = argparse.ArgumentParser(description="NBA Mobile Push Notifier CLI Test")
    parser.add_argument("--test", action="store_true", help="Send a sample Green Card test push to your phone")
    args = parser.parse_args()
    if args.test:
        title, body = format_green_card_message(
            home_team="Boston Celtics",
            away_team="Los Angeles Lakers",
            side="home",
            target_book="bet365",
            mins_to_tipoff=30,
            alert_odds=1.88,
            p_final=0.56,
            min_ev=0.03,
            stake_amt=120.0,
            stake_pct=0.012,
            ev=0.0528,
            paper_trading=True,
        )
        print("Sending test push:\n" + title + "\n" + body)
        res = dispatch_mobile_push(title, body)
        print("Push dispatch result:", res)


if __name__ == "__main__":
    main()
