"""
src/input/sporttery_client.py — Lightweight China Sports Lottery (竞彩篮球) Target-Book Client.

Design & Compliance Rules:
- Low-frequency polite GET to public Sporttery basketball endpoint with standard browser UA
  (in-memory TTL cache >= 300s; NEVER high-frequency polling).
- Maps official NBA Moneyline (mnl: 胜负) & Spread (hdc: 让分胜负) fixed payouts into
  target execution-book records for side-by-side comparison ONLY (NEVER used for model training).
- If Sporttery gateway returns HTTP 567 / HTML verification gate, stops cleanly and reports
  status='BLOCKED_VERIFICATION' without attempting any anti-bot bypass.
"""
from __future__ import annotations

import logging
import time
from datetime import datetime, timedelta, timezone
from typing import Any

import requests

from src.input.nba_schedule_sync import NBA_TEAM_ZH_MAP, normalize_nba_team

logger = logging.getLogger(__name__)

SPORTTERY_NBA_URL = (
    "https://webapi.sporttery.cn/gateway/jc/basketball/getMatchListV1.qry"
    "?clientCode=3001&leagueId=1"
)

DEFAULT_HEADERS: dict[str, str] = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/131.0.0.0 Safari/537.36"
    ),
    "Accept": "application/json, text/plain, */*",
    "Referer": "https://www.sporttery.cn/",
}

# Sporttery Chinese short/full NBA team names -> Canonical English NBA team name
SPORTTERY_ZH_TO_CANON: dict[str, str] = {
    # Short names commonly used by Sporttery
    "老鹰": "Atlanta Hawks",
    "凯尔特人": "Boston Celtics",
    "篮网": "Brooklyn Nets",
    "黄蜂": "Charlotte Hornets",
    "公牛": "Chicago Bulls",
    "骑士": "Cleveland Cavaliers",
    "独行侠": "Dallas Mavericks",
    "小牛": "Dallas Mavericks",
    "掘金": "Denver Nuggets",
    "活塞": "Detroit Pistons",
    "勇士": "Golden State Warriors",
    "火箭": "Houston Rockets",
    "步行者": "Indiana Pacers",
    "快船": "Los Angeles Clippers",
    "湖人": "Los Angeles Lakers",
    "灰熊": "Memphis Grizzlies",
    "热火": "Miami Heat",
    "雄鹿": "Milwaukee Bucks",
    "森林狼": "Minnesota Timberwolves",
    "鹈鹕": "New Orleans Pelicans",
    "尼克斯": "New York Knicks",
    "雷霆": "Oklahoma City Thunder",
    "魔术": "Orlando Magic",
    "76人": "Philadelphia 76ers",
    "太阳": "Phoenix Suns",
    "开拓者": "Portland Trail Blazers",
    "国王": "Sacramento Kings",
    "马刺": "San Antonio Spurs",
    "猛龙": "Toronto Raptors",
    "爵士": "Utah Jazz",
    "奇才": "Washington Wizards",
}
# Also include full Chinese names from NBA_TEAM_ZH_MAP
for _canon, _zh in NBA_TEAM_ZH_MAP.items():
    SPORTTERY_ZH_TO_CANON[_zh] = _canon


# Simple in-memory low-frequency TTL cache (default 10 minutes)
_CACHE: dict[str, Any] = {"ts": 0.0, "result": None}


def map_sporttery_team_to_canon(raw_name: str) -> str:
    """Map Sporttery Chinese team abbreviation/full name to canonical English NBA team name."""
    s = str(raw_name or "").strip()
    if not s:
        return ""
    if s in SPORTTERY_ZH_TO_CANON:
        return SPORTTERY_ZH_TO_CANON[s]
    for zh_short, canon in SPORTTERY_ZH_TO_CANON.items():
        if zh_short in s:
            return canon
    return normalize_nba_team(s)


def _safe_float(val: Any) -> float | None:
    try:
        f = float(str(val).replace("+", "").strip())
        return f if f == f else None
    except (TypeError, ValueError):
        return None


def parse_sporttery_payload(payload: dict[str, Any]) -> list[dict[str, Any]]:
    """
    Parse official Sporttery getMatchListV1 JSON payload into standardized target-book records.
    Extracts NBA Moneyline (mnl: 胜负) and Spread (hdc: 让分胜负).
    """
    val = payload.get("value") or {}
    groups = val.get("matchInfoList") or []
    records: list[dict[str, Any]] = []

    for grp in groups:
        for m in grp.get("subMatchList") or []:
            league_abb = str(m.get("leagueAbbName") or m.get("leagueAllName") or "").upper()
            if league_abb and "NBA" not in league_abb and "美职篮" not in league_abb:
                continue

            home_raw = str(m.get("homeTeamAbbName") or m.get("homeTeamAllName") or "")
            away_raw = str(m.get("awayTeamAbbName") or m.get("awayTeamAllName") or "")
            home_canon = map_sporttery_team_to_canon(home_raw)
            away_canon = map_sporttery_team_to_canon(away_raw)

            mnl = m.get("mnl") or {}
            hdc = m.get("hdc") or {}

            ml_home = _safe_float(mnl.get("h"))
            ml_away = _safe_float(mnl.get("a"))
            hdc_line = _safe_float(hdc.get("goalLine"))
            hdc_home = _safe_float(hdc.get("h"))
            hdc_away = _safe_float(hdc.get("a"))

            if ml_home is None and hdc_home is None:
                continue

            records.append(
                {
                    "sporttery_match_num": str(m.get("matchNumStr") or m.get("matchId") or ""),
                    "match_date_bj": f"{m.get('matchDate', '')} {m.get('matchTime', '')}".strip(),
                    "home_team": home_canon,
                    "away_team": away_canon,
                    "home_team_zh": home_raw,
                    "away_team_zh": away_raw,
                    "bookmaker": "sporttery",
                    "book_tier": "target",
                    "ml_home": ml_home,
                    "ml_away": ml_away,
                    "hdc_line_home": hdc_line,
                    "hdc_home": hdc_home,
                    "hdc_away": hdc_away,
                }
            )
    return records


def evaluate_sporttery_signal(
    p_sharp_side: float,
    sporttery_odds: float,
    sharp_recent_dp: float = 0.0,
    *,
    trap_ev_threshold: float = -0.05,
    sniper_ev_threshold: float = 0.03,
    sniper_min_sharp_dp: float = 0.03,
) -> dict[str, Any]:
    """
    Evaluate Sporttery official odds against Pinnacle de-vigged p_sharp:
      - EV = p_sharp_side * sporttery_odds - 1
      - EV < -5%  -> 🔴 散户/高抽水陷阱 (RETAIL_TRAP)
      - EV > +3% AND |sharp_recent_dp| >= 3% -> 🟢 滞后狙击机会 (LAG_SNIPER)
      - Otherwise -> 🟡 常规抽水观望 (NEUTRAL)
    """
    ev = float(p_sharp_side) * float(sporttery_odds) - 1.0
    if ev < trap_ev_threshold:
        status = "RETAIL_TRAP"
        badge = "🔴 散户/高抽水陷阱"
    elif ev > sniper_ev_threshold and abs(float(sharp_recent_dp)) >= sniper_min_sharp_dp:
        status = "LAG_SNIPER"
        badge = "🟢 滞后狙击机会"
    elif ev > sniper_ev_threshold:
        status = "POSITIVE_EV_WATCH"
        badge = "🟡 正 EV（待确认基准盘异动）"
    else:
        status = "NEUTRAL"
        badge = "⚪ 常规抽水观望"

    return {
        "ev": round(ev, 4),
        "ev_pct_str": f"{ev * 100:+.2f}%",
        "status": status,
        "badge": badge,
    }


def fetch_sporttery_nba_matches(
    *,
    cache_ttl_seconds: int = 600,
    timeout: int = 12,
    force_refresh: bool = False,
) -> dict[str, Any]:
    """
    Low-frequency polite fetch of official Sporttery NBA matches.
    Uses a 10-minute in-memory TTL cache to avoid hitting the public endpoint frequently.
    Never attempts to bypass HTTP 567 / HTML verification challenges.
    """
    now = time.time()
    if (
        not force_refresh
        and _CACHE["result"] is not None
        and (now - float(_CACHE["ts"])) < max(60, int(cache_ttl_seconds))
    ):
        return _CACHE["result"]

    fetched_bj = datetime.now(timezone(timedelta(hours=8))).strftime("%Y-%m-%d %H:%M:%S")
    sess = requests.Session()
    sess.trust_env = False  # direct connection to CN public endpoint

    try:
        resp = sess.get(SPORTTERY_NBA_URL, headers=DEFAULT_HEADERS, timeout=timeout)
    except requests.RequestException as exc:
        res = {
            "status": "NETWORK_ERROR",
            "message": f"无法连接体彩网接口：{type(exc).__name__}",
            "fetched_bj": fetched_bj,
            "matches": [],
        }
        _CACHE.update({"ts": now, "result": res})
        return res

    ctype = (resp.headers.get("Content-Type") or "").lower()
    if resp.status_code == 567 or "text/html" in ctype:
        res = {
            "status": "BLOCKED_VERIFICATION",
            "message": (
                f"体彩网接口当前返回 HTTP {resp.status_code} 网页人机校验（按规范不绕过）。"
                "可在下方直接输入你在体彩官网/App 看到的竞彩赔率，系统立即用 Pinnacle 去水胜率帮你算 EV 与避坑！"
            ),
            "fetched_bj": fetched_bj,
            "matches": [],
        }
        _CACHE.update({"ts": now, "result": res})
        return res

    if resp.status_code != 200:
        res = {
            "status": "HTTP_ERROR",
            "message": f"体彩网接口返回 HTTP {resp.status_code}",
            "fetched_bj": fetched_bj,
            "matches": [],
        }
        _CACHE.update({"ts": now, "result": res})
        return res

    try:
        payload = resp.json()
    except ValueError:
        res = {
            "status": "PARSE_ERROR",
            "message": "体彩网返回非 JSON 内容",
            "fetched_bj": fetched_bj,
            "matches": [],
        }
        _CACHE.update({"ts": now, "result": res})
        return res

    matches = parse_sporttery_payload(payload)
    res = {
        "status": "OK",
        "message": f"已获取 {len(matches)} 场竞彩官方在售 NBA 赛事（低频缓存 10 分钟）",
        "fetched_bj": fetched_bj,
        "matches": matches,
    }
    _CACHE.update({"ts": now, "result": res})
    return res
