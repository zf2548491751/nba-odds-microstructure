"""
src/input/euroleague_client.py — Free Official EuroLeague Public JSON Client & Team Normalizer.

Hard Red-Line Compliance:
- 100% FREE public official EuroLeague JSON API (zero API key, zero The Odds API / OddsPapi credits).
- Primary endpoint: https://api-live.euroleague.net/v2/competitions/E/seasons/{season_code}/games
- Graceful fallback: https://feeds.incrowdsports.com/provider/euroleague-feeds/v2/competitions/E/seasons/{season_code}/games
- Polite rate limiting (>= 1.0s between requests) + local JSON disk cache under `data/cache/`.
  Completed historical seasons are cached persistently; current season refreshes on TTL (default 30 min).
"""
from __future__ import annotations

import difflib
import json
import logging
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import requests

logger = logging.getLogger(__name__)

ROOT_DIR = Path(__file__).resolve().parents[2]
DEFAULT_CACHE_DIR = ROOT_DIR / "data" / "cache"

EUROLEAGUE_PRIMARY_URL = (
    "https://api-live.euroleague.net/v2/competitions/E/seasons/{season_code}/games"
)
EUROLEAGUE_FALLBACK_URL = (
    "https://feeds.incrowdsports.com/provider/euroleague-feeds/v2/competitions/E/seasons/{season_code}/games"
)

DEFAULT_HEADERS: dict[str, str] = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/131.0.0.0 Safari/537.36"
    ),
    "Accept": "application/json",
}

_LAST_REQ_TS: float = 0.0
MIN_REQUEST_INTERVAL_SEC: float = 1.0

# Stable canonical English names keyed by official 3-letter EuroLeague club code
# (immune to cross-season title-sponsor renames like Beko -> Tarfin or Segafredo -> Virtus)
EUROLEAGUE_CODE_TO_CANON: dict[str, str] = {
    "ASV": "ASVEL Villeurbanne",
    "BAR": "FC Barcelona",
    "BAS": "Baskonia Vitoria-Gasteiz",
    "BER": "ALBA Berlin",
    "BES": "Besiktas Istanbul",
    "DUB": "Dubai Basketball",
    "HTA": "Hapoel Tel Aviv",
    "IST": "Anadolu Efes Istanbul",
    "MAD": "Real Madrid",
    "MCO": "AS Monaco",
    "MIL": "Olimpia Milan",
    "MUN": "FC Bayern Munich",
    "OLY": "Olympiacos Piraeus",
    "PAM": "Valencia Basket",
    "PAN": "Panathinaikos Athens",
    "PAR": "Partizan Belgrade",
    "PRS": "Paris Basketball",
    "RED": "Crvena Zvezda Belgrade",
    "TEL": "Maccabi Tel Aviv",
    "ULK": "Fenerbahce Istanbul",
    "VIR": "Virtus Bologna",
    "ZAL": "Zalgiris Kaunas",
}

# Canonical English name -> Chinese display name (used in dashboard & attribution)
EUROLEAGUE_TEAM_ZH_MAP: dict[str, str] = {
    "ASVEL Villeurbanne": "里昂维勒班",
    "FC Barcelona": "巴塞罗那",
    "Baskonia Vitoria-Gasteiz": "巴斯克尼亚",
    "ALBA Berlin": "柏林阿尔巴",
    "Besiktas Istanbul": "贝西克塔斯",
    "Dubai Basketball": "迪拜男篮",
    "Hapoel Tel Aviv": "特拉维夫夏普尔",
    "Anadolu Efes Istanbul": "阿纳多卢艾菲斯",
    "Real Madrid": "皇家马德里",
    "AS Monaco": "摩纳哥",
    "Olimpia Milan": "米兰奥林匹亚",
    "FC Bayern Munich": "拜仁慕尼黑",
    "Olympiacos Piraeus": "奥林匹亚科斯",
    "Valencia Basket": "瓦伦西亚",
    "Panathinaikos Athens": "帕纳辛纳科斯",
    "Partizan Belgrade": "贝尔格莱德游击队",
    "Paris Basketball": "巴黎男篮",
    "Crvena Zvezda Belgrade": "贝尔格莱德红星",
    "Maccabi Tel Aviv": "特拉维夫马卡比",
    "Fenerbahce Istanbul": "费内巴切",
    "Virtus Bologna": "博洛尼亚维图斯",
    "Zalgiris Kaunas": "萨拉基利斯",
}

# Sporttery Chinese short/full aliases & common English/TV-code aliases -> Canonical English name
EUROLEAGUE_ALIAS_TO_CANON: dict[str, str] = {
    # 3-letter codes & TV codes
    **{k.lower(): v for k, v in EUROLEAGUE_CODE_TO_CANON.items()},
    "rmb": "Real Madrid",
    "fcb": "FC Barcelona",
    "efes": "Anadolu Efes Istanbul",
    "fener": "Fenerbahce Istanbul",
    "pao": "Panathinaikos Athens",
    "czv": "Crvena Zvezda Belgrade",
    "zvezda": "Crvena Zvezda Belgrade",
    "red star": "Crvena Zvezda Belgrade",
    "crvena zvezda": "Crvena Zvezda Belgrade",
    "asvel": "ASVEL Villeurbanne",
    "ldlc asvel": "ASVEL Villeurbanne",
    "ldlc asvel villeurbanne": "ASVEL Villeurbanne",
    "barcelona": "FC Barcelona",
    "baskonia": "Baskonia Vitoria-Gasteiz",
    "kosner baskonia vitoria-gasteiz": "Baskonia Vitoria-Gasteiz",
    "alba": "ALBA Berlin",
    "alba berlin": "ALBA Berlin",
    "besiktas": "Besiktas Istanbul",
    "besiktas fuzul istanbul": "Besiktas Istanbul",
    "dubai": "Dubai Basketball",
    "hapoel": "Hapoel Tel Aviv",
    "hapoel ibi tel aviv": "Hapoel Tel Aviv",
    "anadolu efes": "Anadolu Efes Istanbul",
    "real": "Real Madrid",
    "real madrid": "Real Madrid",
    "monaco": "AS Monaco",
    "ea7 emporio armani milan": "Olimpia Milan",
    "armani olimpia milan": "Olimpia Milan",
    "olimpia milano": "Olimpia Milan",
    "milan": "Olimpia Milan",
    "bayern": "FC Bayern Munich",
    "bayern munich": "FC Bayern Munich",
    "olympiacos": "Olympiacos Piraeus",
    "valencia": "Valencia Basket",
    "panathinaikos": "Panathinaikos Athens",
    "panathinaikos aktor athens": "Panathinaikos Athens",
    "partizan": "Partizan Belgrade",
    "partizan mozzart bet belgrade": "Partizan Belgrade",
    "paris": "Paris Basketball",
    "crvena zvezda meridianbet belgrade": "Crvena Zvezda Belgrade",
    "maccabi": "Maccabi Tel Aviv",
    "maccabi playtika tel aviv": "Maccabi Tel Aviv",
    "maccabi rapyd tel aviv": "Maccabi Tel Aviv",
    "fenerbahce": "Fenerbahce Istanbul",
    "fenerbahce beko istanbul": "Fenerbahce Istanbul",
    "fenerbahce tarfin istanbul": "Fenerbahce Istanbul",
    "virtus": "Virtus Bologna",
    "virtus segafredo bologna": "Virtus Bologna",
    "zalgiris": "Zalgiris Kaunas",
    # Chinese Sporttery / common aliases
    "里昂": "ASVEL Villeurbanne",
    "维勒班": "ASVEL Villeurbanne",
    "里昂维勒班": "ASVEL Villeurbanne",
    "阿斯维尔": "ASVEL Villeurbanne",
    "巴萨": "FC Barcelona",
    "巴塞罗那": "FC Barcelona",
    "巴斯克": "Baskonia Vitoria-Gasteiz",
    "巴斯克尼亚": "Baskonia Vitoria-Gasteiz",
    "塔乌": "Baskonia Vitoria-Gasteiz",
    "阿尔巴": "ALBA Berlin",
    "柏林": "ALBA Berlin",
    "柏林阿尔巴": "ALBA Berlin",
    "贝西克塔斯": "Besiktas Istanbul",
    "迪拜": "Dubai Basketball",
    "迪拜男篮": "Dubai Basketball",
    "夏普尔": "Hapoel Tel Aviv",
    "特拉维夫夏普尔": "Hapoel Tel Aviv",
    "艾菲斯": "Anadolu Efes Istanbul",
    "埃菲斯": "Anadolu Efes Istanbul",
    "阿纳多卢艾菲斯": "Anadolu Efes Istanbul",
    "皇马": "Real Madrid",
    "皇家马德里": "Real Madrid",
    "摩纳哥": "AS Monaco",
    "米兰": "Olimpia Milan",
    "米兰奥林匹亚": "Olimpia Milan",
    "米兰阿玛尼": "Olimpia Milan",
    "拜仁": "FC Bayern Munich",
    "拜仁慕尼黑": "FC Bayern Munich",
    "奥林匹亚科斯": "Olympiacos Piraeus",
    "奥林匹亚": "Olympiacos Piraeus",
    "瓦伦西亚": "Valencia Basket",
    "巴伦西亚": "Valencia Basket",
    "帕纳辛": "Panathinaikos Athens",
    "帕纳辛纳科斯": "Panathinaikos Athens",
    "帕纳辛奈科斯": "Panathinaikos Athens",
    "游击队": "Partizan Belgrade",
    "贝尔格莱德游击": "Partizan Belgrade",
    "贝尔格莱德游击队": "Partizan Belgrade",
    "游击": "Partizan Belgrade",
    "巴黎": "Paris Basketball",
    "巴黎男篮": "Paris Basketball",
    "红星": "Crvena Zvezda Belgrade",
    "贝尔格莱德红星": "Crvena Zvezda Belgrade",
    "马卡比": "Maccabi Tel Aviv",
    "特拉维夫马卡比": "Maccabi Tel Aviv",
    "费内巴切": "Fenerbahce Istanbul",
    "博洛尼亚": "Virtus Bologna",
    "博洛尼亚维图斯": "Virtus Bologna",
    "维图斯": "Virtus Bologna",
    "萨拉基利斯": "Zalgiris Kaunas",
    "考纳斯": "Zalgiris Kaunas",
    "萨基利斯": "Zalgiris Kaunas",
    "扎尔吉里斯": "Zalgiris Kaunas",
}
for _canon, _zh in EUROLEAGUE_TEAM_ZH_MAP.items():
    EUROLEAGUE_ALIAS_TO_CANON[_canon.lower()] = _canon
    EUROLEAGUE_ALIAS_TO_CANON[_zh] = _canon


def normalize_euroleague_team(raw_name: str, *, club_code: str | None = None) -> str:
    """
    Normalize a EuroLeague club code, English name, or Sporttery Chinese name
    to a stable cross-season canonical English name.
    Supports exact match, substring match, and fuzzy fallback with warning log on miss.
    """
    if club_code:
        cc = str(club_code).strip().upper()
        if cc in EUROLEAGUE_CODE_TO_CANON:
            return EUROLEAGUE_CODE_TO_CANON[cc]

    s = str(raw_name or "").strip()
    if not s:
        return ""
    s_low = s.lower()

    if s in EUROLEAGUE_ALIAS_TO_CANON:
        return EUROLEAGUE_ALIAS_TO_CANON[s]
    if s_low in EUROLEAGUE_ALIAS_TO_CANON:
        return EUROLEAGUE_ALIAS_TO_CANON[s_low]

    # Longest-alias substring match (handles Sporttery suffixes like "皇家马德里(主)" or sponsor names)
    for alias in sorted(EUROLEAGUE_ALIAS_TO_CANON.keys(), key=len, reverse=True):
        if len(alias) >= 2 and (alias in s or alias in s_low):
            return EUROLEAGUE_ALIAS_TO_CANON[alias]

    # Fuzzy match over English/Chinese keys
    close = difflib.get_close_matches(s_low, list(EUROLEAGUE_ALIAS_TO_CANON.keys()), n=1, cutoff=0.72)
    if close:
        return EUROLEAGUE_ALIAS_TO_CANON[close[0]]

    logger.warning("Unmapped EuroLeague team name: raw='%s' (code='%s')", s, club_code or "")
    return s


def to_chinese_euroleague_team_name(name: str) -> str:
    """Return Chinese display name for a EuroLeague team (falls back to normalized name)."""
    canon = normalize_euroleague_team(name)
    return EUROLEAGUE_TEAM_ZH_MAP.get(canon, canon or str(name))


def infer_euroleague_season_code(dt: datetime | None = None) -> str:
    """
    Infer EuroLeague season code (e.g., 'E2026' for 2026-27 season).
    EuroLeague seasons start in late September / October and end in May.
    """
    ref = (dt or datetime.now(timezone.utc)).astimezone(timezone.utc)
    start_year = ref.year if ref.month >= 8 else (ref.year - 1)
    return f"E{start_year}"


def default_warmup_season_codes(now_utc: datetime | None = None) -> list[str]:
    """Return [prev-2, prev-1, current] EuroLeague season codes (e.g., ['E2024', 'E2025', 'E2026'])."""
    cur = infer_euroleague_season_code(now_utc)
    cur_yr = int(cur[1:])
    return [f"E{cur_yr - 2}", f"E{cur_yr - 1}", cur]


def _polite_sleep() -> None:
    global _LAST_REQ_TS
    now = time.monotonic()
    elapsed = now - _LAST_REQ_TS
    if _LAST_REQ_TS > 0.0 and elapsed < MIN_REQUEST_INTERVAL_SEC:
        time.sleep(MIN_REQUEST_INTERVAL_SEC - elapsed)
    _LAST_REQ_TS = time.monotonic()


def parse_euroleague_games_payload(payload: dict[str, Any] | list[dict[str, Any]], season_code: str) -> list[dict[str, Any]]:
    """
    Parse official EuroLeague v2 games JSON payload into standardized game records.
    """
    items = payload.get("data", []) if isinstance(payload, dict) else list(payload or [])
    rows: list[dict[str, Any]] = []
    for g in items:
        local = g.get("local") or {}
        road = g.get("road") or {}
        l_club = local.get("club") or {}
        r_club = road.get("club") or {}
        l_code = str(l_club.get("code") or "").strip().upper()
        r_code = str(r_club.get("code") or "").strip().upper()
        l_raw = str(l_club.get("name") or l_club.get("editorialName") or l_code)
        r_raw = str(r_club.get("name") or r_club.get("editorialName") or r_code)
        if not l_raw or not r_raw:
            continue

        utc_date = str(g.get("utcDate") or "").strip()
        if not utc_date:
            raw_d = str(g.get("date") or "").strip()
            if raw_d:
                utc_date = raw_d if raw_d.endswith("Z") else (raw_d + "Z")
        if not utc_date:
            continue

        played = bool(g.get("played", False))
        hs_raw = local.get("score")
        as_raw = road.get("score")
        home_score = int(hs_raw) if (played and hs_raw is not None) else None
        away_score = int(as_raw) if (played and as_raw is not None) else None
        # Guard against unplayed 0-0 placeholders
        if played and (home_score == 0 and away_score == 0):
            played = False
            home_score = None
            away_score = None

        game_id = str(g.get("identifier") or g.get("id") or f"{season_code}_{g.get('gameCode', '')}")
        rows.append(
            {
                "match_id": game_id,
                "season": season_code,
                "round": int(g.get("round") or 0),
                "tipoff_utc": utc_date,
                "home_code": l_code,
                "away_code": r_code,
                "home_team": normalize_euroleague_team(l_raw, club_code=l_code),
                "away_team": normalize_euroleague_team(r_raw, club_code=r_code),
                "played": played,
                "home_score": home_score,
                "away_score": away_score,
                "is_neutral_venue": bool(g.get("isNeutralVenue", False)),
            }
        )
    return rows


def fetch_euroleague_season_games(
    season_code: str,
    *,
    cache_dir: Path = DEFAULT_CACHE_DIR,
    cache_ttl_seconds: int = 1800,
    timeout: int = 15,
    force_refresh: bool = False,
) -> list[dict[str, Any]]:
    """
    Fetch one EuroLeague season's games via free official public JSON API with disk cache
    and automatic fallback from api-live.euroleague.net -> feeds.incrowdsports.com.
    Completed past seasons are served from local cache without re-fetching.
    """
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_file = cache_dir / f"euroleague_{season_code}.json"
    cur_season = infer_euroleague_season_code()
    is_historical = season_code < cur_season

    if not force_refresh and cache_file.exists():
        age = time.time() - cache_file.stat().st_mtime
        if is_historical or age < max(60, int(cache_ttl_seconds)):
            try:
                cached = json.loads(cache_file.read_text(encoding="utf-8"))
                return parse_euroleague_games_payload(cached, season_code)
            except Exception as exc:
                logger.warning("Corrupt EuroLeague cache %s, refetching: %s", cache_file, exc)

    urls = [
        EUROLEAGUE_PRIMARY_URL.format(season_code=season_code),
        EUROLEAGUE_FALLBACK_URL.format(season_code=season_code),
    ]
    payload: dict[str, Any] | None = None
    last_err: str = ""
    for url in urls:
        _polite_sleep()
        try:
            resp = requests.get(url, headers=DEFAULT_HEADERS, timeout=timeout)
            if resp.status_code == 200:
                payload = resp.json()
                break
            last_err = f"HTTP {resp.status_code} from {url}"
        except Exception as exc:
            last_err = f"{type(exc).__name__} from {url}: {exc}"
            logger.warning("EuroLeague fetch failed (%s), trying fallback if available.", last_err)

    if payload is None:
        # Fallback to stale cache if present
        if cache_file.exists():
            logger.warning("Using stale EuroLeague cache for %s after network error: %s", season_code, last_err)
            cached = json.loads(cache_file.read_text(encoding="utf-8"))
            return parse_euroleague_games_payload(cached, season_code)
        logger.warning("EuroLeague fetch unavailable for %s: %s", season_code, last_err)
        return []

    try:
        cache_file.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    except OSError as exc:
        logger.warning("Could not write EuroLeague cache %s: %s", cache_file, exc)

    return parse_euroleague_games_payload(payload, season_code)


def load_euroleague_games_df(
    season_codes: list[str] | None = None,
    *,
    cache_dir: Path = DEFAULT_CACHE_DIR,
    force_refresh_current: bool = False,
) -> pd.DataFrame:
    """
    Load multiple EuroLeague seasons into a chronologically sorted DataFrame.
    """
    codes = season_codes or default_warmup_season_codes()
    cur_season = infer_euroleague_season_code()
    all_rows: list[dict[str, Any]] = []
    for code in codes:
        rows = fetch_euroleague_season_games(
            code,
            cache_dir=cache_dir,
            force_refresh=(force_refresh_current and code == cur_season),
        )
        all_rows.extend(rows)

    cols = [
        "match_id", "season", "round", "tipoff_utc", "tipoff_ts",
        "home_code", "away_code", "home_team", "away_team",
        "played", "home_score", "away_score", "is_neutral_venue",
    ]
    if not all_rows:
        return pd.DataFrame(columns=cols)

    df = pd.DataFrame(all_rows)
    df["tipoff_ts"] = pd.to_datetime(df["tipoff_utc"], utc=True, errors="coerce")
    df = df[df["tipoff_ts"].notna()].copy()
    df = df.drop_duplicates(subset=["match_id"], keep="last")
    df = df.sort_values(["tipoff_ts", "match_id"], kind="mergesort").reset_index(drop=True)
    return df
