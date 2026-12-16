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

from src.input.euroleague_client import normalize_euroleague_team
from src.input.nba_schedule_sync import NBA_TEAM_ZH_MAP, normalize_nba_team

logger = logging.getLogger(__name__)

SPORTTERY_NBA_URL = (
    "https://webapi.sporttery.cn/gateway/jc/basketball/getMatchListV1.qry"
    "?clientCode=3001&leagueId=1"
)
SPORTTERY_ALL_BASKETBALL_URL = (
    "https://webapi.sporttery.cn/gateway/jc/basketball/getMatchListV1.qry"
    "?clientCode=3001"
)

EUROLEAGUE_LEAGUE_KEYWORDS: tuple[str, ...] = (
    "欧篮联",
    "欧冠",
    "欧冠男篮",
    "欧洲篮球",
    "EUROLEAGUE",
    "EURO LEAGUE",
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


# Simple in-memory low-frequency TTL cache keyed by league (default 10 minutes)
_CACHE: dict[str, Any] = {"ts": 0.0, "result": None}
_CACHE_BY_LEAGUE: dict[str, dict[str, Any]] = {}


def _detect_sporttery_league(league_name: str) -> str:
    s = str(league_name or "").strip()
    su = s.upper()
    if any(k in s or k in su for k in EUROLEAGUE_LEAGUE_KEYWORDS):
        return "EUROLEAGUE"
    if not s or "NBA" in su or "美职篮" in s:
        return "NBA"
    return "OTHER"


def map_sporttery_team_to_canon(raw_name: str, *, league: str = "NBA") -> str:
    """Map Sporttery Chinese team abbreviation/full name to canonical English team name."""
    s = str(raw_name or "").strip()
    if not s:
        return ""
    if str(league).upper() == "EUROLEAGUE":
        return normalize_euroleague_team(s)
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


def _parse_single_flag(mkt_obj: dict[str, Any], pool_map: dict[str, bool], pool_code: str) -> bool:
    """Parse Sporttery single-game (单固) availability flag from market object or poolList."""
    if pool_code in pool_map:
        return bool(pool_map[pool_code])
    raw = mkt_obj.get("single")
    if raw is None:
        raw = mkt_obj.get("isSingle")
    if isinstance(raw, bool):
        return raw
    if raw is None:
        return False
    return str(raw).strip().lower() in ("1", "true", "yes", "y")


def _infer_sell_end_bj(m: dict[str, Any]) -> str:
    """Extract official stop-sell time (Beijing) or infer standard 22:00 (Mon-Fri) / 23:00 (Sat-Sun)."""
    for k in ("sellEndTime", "stopSellTime", "betEndTime"):
        v = str(m.get(k) or "").strip()
        if v:
            return v
    bdate = str(m.get("businessDate") or m.get("matchDate") or "").strip()[:10]
    if bdate:
        try:
            dt = datetime.strptime(bdate, "%Y-%m-%d")
            cutoff = "23:00" if dt.weekday() in (5, 6) else "22:00"
            return f"{bdate} {cutoff}"
        except ValueError:
            pass
    return ""


def parse_sporttery_payload(
    payload: dict[str, Any],
    *,
    league: str = "NBA",
) -> list[dict[str, Any]]:
    """
    Parse official Sporttery getMatchListV1 JSON payload into standardized target-book records.
    Extracts Moneyline (mnl: 胜负), Spread (hdc: 让分胜负), and Totals (hilo: 大小分),
    along with per-market single_allowed (单固) flags and stop-sell cutoff time.

    Args:
        league: "NBA" (default, backward-compatible), "EUROLEAGUE", or "ALL".

    Convention note:
    - Sporttery displays Away @ Home (客队在前、主队在后).
    - hdc.goalLine is ALWAYS from the Home team perspective (e.g., -4.5 means Home gives 4.5 pts).
    """
    target_league = str(league or "NBA").upper()
    val = payload.get("value") or {}
    groups = val.get("matchInfoList") or []
    records: list[dict[str, Any]] = []

    for grp in groups:
        for m in grp.get("subMatchList") or []:
            league_raw = str(m.get("leagueAbbName") or m.get("leagueAllName") or "")
            detected = _detect_sporttery_league(league_raw)
            if target_league != "ALL" and detected != target_league:
                continue
            if target_league == "ALL" and detected == "OTHER":
                continue

            home_raw = str(m.get("homeTeamAbbName") or m.get("homeTeamAllName") or "")
            away_raw = str(m.get("awayTeamAbbName") or m.get("awayTeamAllName") or "")
            home_canon = map_sporttery_team_to_canon(home_raw, league=detected)
            away_canon = map_sporttery_team_to_canon(away_raw, league=detected)

            # Parse poolList single-game flags if present
            pool_single_map: dict[str, bool] = {}
            for p in m.get("poolList") or []:
                pcode = str(p.get("poolCode") or "").upper()
                if pcode:
                    pool_single_map[pcode] = str(p.get("single", "0")).strip().lower() in ("1", "true")

            mnl = m.get("mnl") or {}
            hdc = m.get("hdc") or {}
            hilo = m.get("hilo") or {}

            ml_home = _safe_float(mnl.get("h"))
            ml_away = _safe_float(mnl.get("a"))
            hdc_line = _safe_float(hdc.get("goalLine"))
            hdc_home = _safe_float(hdc.get("h"))
            hdc_away = _safe_float(hdc.get("a"))
            hilo_line = _safe_float(hilo.get("goalLine"))
            hilo_over = _safe_float(hilo.get("h"))
            hilo_under = _safe_float(hilo.get("l") if hilo.get("l") is not None else hilo.get("a"))

            if ml_home is None and hdc_home is None and hilo_over is None:
                continue

            mnl_single = _parse_single_flag(mnl, pool_single_map, "MNL")
            hdc_single = _parse_single_flag(hdc, pool_single_map, "HDC")
            hilo_single = _parse_single_flag(hilo, pool_single_map, "HILO")

            records.append(
                {
                    "league": detected,
                    "sporttery_match_num": str(m.get("matchNumStr") or m.get("matchId") or ""),
                    "match_date_bj": f"{m.get('matchDate', '')} {m.get('matchTime', '')}".strip(),
                    "sell_end_bj": _infer_sell_end_bj(m),
                    "home_team": home_canon,
                    "away_team": away_canon,
                    "home_team_zh": home_raw,
                    "away_team_zh": away_raw,
                    "bookmaker": "sporttery",
                    "book_tier": "target",
                    "ml_home": ml_home,
                    "ml_away": ml_away,
                    "mnl_single": mnl_single,
                    "hdc_line_home": hdc_line,
                    "hdc_home": hdc_home,
                    "hdc_away": hdc_away,
                    "hdc_single": hdc_single,
                    "hilo_line": hilo_line,
                    "hilo_over": hilo_over,
                    "hilo_under": hilo_under,
                    "hilo_single": hilo_single,
                    "single_allowed": bool(mnl_single or hdc_single or hilo_single),
                }
            )
    return records


def build_manual_sporttery_match(
    *,
    away_team: str,
    home_team: str,
    sale_date_bj: str,
    league: str = "NBA",
    sporttery_match_num: str = "MANUAL",
    ml_home: float | None = None,
    ml_away: float | None = None,
    mnl_single: bool = False,
    hdc_line_home: float | None = None,
    hdc_home: float | None = None,
    hdc_away: float | None = None,
    hdc_single: bool = False,
    hilo_line: float | None = None,
    hilo_over: float | None = None,
    hilo_under: float | None = None,
    hilo_single: bool = False,
    sell_end_bj: str = "",
) -> dict[str, Any]:
    """
    Construct a canonical Sporttery match record (NBA or EUROLEAGUE) from manual UI/CLI input
    (fallback when Sporttery gateway returns HTTP 567 / SSL block).

    Explicit convention: away_team first (客队), home_team second (主队),
    hdc_line_home is Home perspective (negative = Home favored).
    """
    lg = str(league or "NBA").upper()
    home_canon = map_sporttery_team_to_canon(home_team, league=lg)
    away_canon = map_sporttery_team_to_canon(away_team, league=lg)
    return {
        "league": lg,
        "sporttery_match_num": sporttery_match_num,
        "match_date_bj": sale_date_bj,
        "sell_end_bj": sell_end_bj or f"{sale_date_bj[:10]} 22:00",
        "home_team": home_canon,
        "away_team": away_canon,
        "home_team_zh": home_team,
        "away_team_zh": away_team,
        "bookmaker": "sporttery",
        "book_tier": "target",
        "ml_home": _safe_float(ml_home),
        "ml_away": _safe_float(ml_away),
        "mnl_single": bool(mnl_single),
        "hdc_line_home": _safe_float(hdc_line_home),
        "hdc_home": _safe_float(hdc_home),
        "hdc_away": _safe_float(hdc_away),
        "hdc_single": bool(hdc_single),
        "hilo_line": _safe_float(hilo_line),
        "hilo_over": _safe_float(hilo_over),
        "hilo_under": _safe_float(hilo_under),
        "hilo_single": bool(hilo_single),
        "single_allowed": bool(mnl_single or hdc_single or hilo_single),
    }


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


def fetch_sporttery_matches(
    *,
    league: str = "NBA",
    cache_ttl_seconds: int = 600,
    timeout: int = 12,
    force_refresh: bool = False,
) -> dict[str, Any]:
    """
    Low-frequency polite fetch of official Sporttery basketball matches for NBA / EUROLEAGUE / ALL.
    Uses a 10-minute per-league in-memory TTL cache.
    Never attempts to bypass HTTP 567 / HTML verification challenges.
    """
    lg = str(league or "NBA").upper()
    now = time.time()
    cached = _CACHE_BY_LEAGUE.get(lg)
    if (
        not force_refresh
        and cached is not None
        and cached.get("result") is not None
        and (now - float(cached.get("ts", 0.0))) < max(60, int(cache_ttl_seconds))
    ):
        return cached["result"]

    fetched_bj = datetime.now(timezone(timedelta(hours=8))).strftime("%Y-%m-%d %H:%M:%S")
    url = SPORTTERY_NBA_URL if lg == "NBA" else SPORTTERY_ALL_BASKETBALL_URL
    sess = requests.Session()
    sess.trust_env = False  # direct connection to CN public endpoint

    try:
        resp = sess.get(url, headers=DEFAULT_HEADERS, timeout=timeout)
    except requests.RequestException as exc:
        res = {
            "status": "NETWORK_ERROR",
            "message": f"无法连接体彩网接口：{type(exc).__name__}",
            "fetched_bj": fetched_bj,
            "matches": [],
        }
        _CACHE_BY_LEAGUE[lg] = {"ts": now, "result": res}
        return res

    ctype = (resp.headers.get("Content-Type") or "").lower()
    if resp.status_code == 567 or "text/html" in ctype:
        res = {
            "status": "BLOCKED_VERIFICATION",
            "message": (
                f"体彩网接口当前返回 HTTP {resp.status_code} 网页人机校验（按规范不绕过）。"
                "可在下方直接输入你在体彩官网/App 看到的竞彩赔率或使用免费官方赛程兜底。"
            ),
            "fetched_bj": fetched_bj,
            "matches": [],
        }
        _CACHE_BY_LEAGUE[lg] = {"ts": now, "result": res}
        return res

    if resp.status_code != 200:
        res = {
            "status": "HTTP_ERROR",
            "message": f"体彩网接口返回 HTTP {resp.status_code}",
            "fetched_bj": fetched_bj,
            "matches": [],
        }
        _CACHE_BY_LEAGUE[lg] = {"ts": now, "result": res}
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
        _CACHE_BY_LEAGUE[lg] = {"ts": now, "result": res}
        return res

    matches = parse_sporttery_payload(payload, league=lg)
    lg_zh = "欧篮联" if lg == "EUROLEAGUE" else ("NBA" if lg == "NBA" else "篮球")
    res = {
        "status": "OK",
        "message": f"已获取 {len(matches)} 场竞彩官方在售 {lg_zh} 赛事（低频缓存 10 分钟）",
        "fetched_bj": fetched_bj,
        "matches": matches,
    }
    _CACHE_BY_LEAGUE[lg] = {"ts": now, "result": res}
    if lg == "NBA":
        _CACHE.update({"ts": now, "result": res})
    return res


def fetch_sporttery_euroleague_matches(
    *,
    cache_ttl_seconds: int = 600,
    timeout: int = 12,
    force_refresh: bool = False,
) -> dict[str, Any]:
    """Convenience wrapper for fetching Sporttery EuroLeague matches."""
    return fetch_sporttery_matches(
        league="EUROLEAGUE",
        cache_ttl_seconds=cache_ttl_seconds,
        timeout=timeout,
        force_refresh=force_refresh,
    )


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
    return fetch_sporttery_matches(
        league="NBA",
        cache_ttl_seconds=cache_ttl_seconds,
        timeout=timeout,
        force_refresh=force_refresh,
    )
