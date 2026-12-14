"""
src/input/nba_schedule_sync.py — Canonical NBA 30-Team Normalization & Score Backfill.

REPO_REUSE_MANIFEST Compliance:
- ONLY borrows canonical 30-team normalization mapping concepts inspired by
  reference_repos/NBA-Machine-Learning-Sports-Betting/src/Utils/Dictionaries.py.
- STRICTLY FORBIDDEN: Does NOT import or reuse any team-stats features,
  XGBoost/NN scripts, or training logic from kyleskom.
"""
from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from typing import Any, Iterable

from src.input.db_manager import update_match_result

# Canonical 30 current NBA franchises
CANONICAL_NBA_TEAMS: tuple[str, ...] = (
    "Atlanta Hawks",
    "Boston Celtics",
    "Brooklyn Nets",
    "Charlotte Hornets",
    "Chicago Bulls",
    "Cleveland Cavaliers",
    "Dallas Mavericks",
    "Denver Nuggets",
    "Detroit Pistons",
    "Golden State Warriors",
    "Houston Rockets",
    "Indiana Pacers",
    "Los Angeles Clippers",
    "Los Angeles Lakers",
    "Memphis Grizzlies",
    "Miami Heat",
    "Milwaukee Bucks",
    "Minnesota Timberwolves",
    "New Orleans Pelicans",
    "New York Knicks",
    "Oklahoma City Thunder",
    "Orlando Magic",
    "Philadelphia 76ers",
    "Phoenix Suns",
    "Portland Trail Blazers",
    "Sacramento Kings",
    "San Antonio Spurs",
    "Toronto Raptors",
    "Utah Jazz",
    "Washington Wizards",
)

# Canonical English NBA team name -> Standard Chinese display name (for UI/reports)
NBA_TEAM_ZH_MAP: dict[str, str] = {
    "Atlanta Hawks": "亚特兰大老鹰",
    "Boston Celtics": "波士顿凯尔特人",
    "Brooklyn Nets": "布鲁克林篮网",
    "Charlotte Hornets": "夏洛特黄蜂",
    "Chicago Bulls": "芝加哥公牛",
    "Cleveland Cavaliers": "克利夫兰骑士",
    "Dallas Mavericks": "达拉斯独行侠",
    "Denver Nuggets": "丹佛掘金",
    "Detroit Pistons": "底特律活塞",
    "Golden State Warriors": "金州勇士",
    "Houston Rockets": "休斯顿火箭",
    "Indiana Pacers": "印第安纳步行者",
    "Los Angeles Clippers": "洛杉矶快船",
    "Los Angeles Lakers": "洛杉矶湖人",
    "Memphis Grizzlies": "孟菲斯灰熊",
    "Miami Heat": "迈阿密热火",
    "Milwaukee Bucks": "密尔沃基雄鹿",
    "Minnesota Timberwolves": "明尼苏达森林狼",
    "New Orleans Pelicans": "新奥尔良鹈鹕",
    "New York Knicks": "纽约尼克斯",
    "Oklahoma City Thunder": "俄克拉荷马雷霆",
    "Orlando Magic": "奥兰多魔术",
    "Philadelphia 76ers": "费城76人",
    "Phoenix Suns": "菲尼克斯太阳",
    "Portland Trail Blazers": "波特兰开拓者",
    "Sacramento Kings": "萨克拉门托国王",
    "San Antonio Spurs": "圣安东尼奥马刺",
    "Toronto Raptors": "多伦多猛龙",
    "Utah Jazz": "犹他爵士",
    "Washington Wizards": "华盛顿奇才",
}

# Mapping from abbreviations, compact codes, and common bookmaker aliases -> canonical full name
NBA_TEAM_ALIAS_MAP: dict[str, str] = {
    # Atlanta Hawks
    "atl": "Atlanta Hawks",
    "atlanta": "Atlanta Hawks",
    "atlanta hawks": "Atlanta Hawks",
    "hawks": "Atlanta Hawks",
    # Boston Celtics
    "bos": "Boston Celtics",
    "boston": "Boston Celtics",
    "boston celtics": "Boston Celtics",
    "celtics": "Boston Celtics",
    # Brooklyn Nets
    "bkn": "Brooklyn Nets",
    "brk": "Brooklyn Nets",
    "brooklyn": "Brooklyn Nets",
    "brooklyn nets": "Brooklyn Nets",
    "newjersey": "Brooklyn Nets",
    "new jersey nets": "Brooklyn Nets",
    "nets": "Brooklyn Nets",
    # Charlotte Hornets
    "cha": "Charlotte Hornets",
    "cho": "Charlotte Hornets",
    "charlotte": "Charlotte Hornets",
    "charlotte hornets": "Charlotte Hornets",
    "charlotte bobcats": "Charlotte Hornets",
    "hornets": "Charlotte Hornets",
    # Chicago Bulls
    "chi": "Chicago Bulls",
    "chicago": "Chicago Bulls",
    "chicago bulls": "Chicago Bulls",
    "bulls": "Chicago Bulls",
    # Cleveland Cavaliers
    "cle": "Cleveland Cavaliers",
    "cleveland": "Cleveland Cavaliers",
    "cleveland cavaliers": "Cleveland Cavaliers",
    "cavaliers": "Cleveland Cavaliers",
    "cavs": "Cleveland Cavaliers",
    # Dallas Mavericks
    "dal": "Dallas Mavericks",
    "dallas": "Dallas Mavericks",
    "dallas mavericks": "Dallas Mavericks",
    "mavericks": "Dallas Mavericks",
    "mavs": "Dallas Mavericks",
    # Denver Nuggets
    "den": "Denver Nuggets",
    "denver": "Denver Nuggets",
    "denver nuggets": "Denver Nuggets",
    "nuggets": "Denver Nuggets",
    # Detroit Pistons
    "det": "Detroit Pistons",
    "detroit": "Detroit Pistons",
    "detroit pistons": "Detroit Pistons",
    "pistons": "Detroit Pistons",
    # Golden State Warriors
    "gsw": "Golden State Warriors",
    "gs": "Golden State Warriors",
    "goldenstate": "Golden State Warriors",
    "golden state": "Golden State Warriors",
    "golden state warriors": "Golden State Warriors",
    "warriors": "Golden State Warriors",
    # Houston Rockets
    "hou": "Houston Rockets",
    "houston": "Houston Rockets",
    "houston rockets": "Houston Rockets",
    "rockets": "Houston Rockets",
    # Indiana Pacers
    "ind": "Indiana Pacers",
    "indiana": "Indiana Pacers",
    "indiana pacers": "Indiana Pacers",
    "pacers": "Indiana Pacers",
    # Los Angeles Clippers
    "lac": "Los Angeles Clippers",
    "laclippers": "Los Angeles Clippers",
    "la clippers": "Los Angeles Clippers",
    "l.a. clippers": "Los Angeles Clippers",
    "los angeles clippers": "Los Angeles Clippers",
    "clippers": "Los Angeles Clippers",
    # Los Angeles Lakers
    "lal": "Los Angeles Lakers",
    "lalakers": "Los Angeles Lakers",
    "la lakers": "Los Angeles Lakers",
    "l.a. lakers": "Los Angeles Lakers",
    "los angeles lakers": "Los Angeles Lakers",
    "lakers": "Los Angeles Lakers",
    # Memphis Grizzlies
    "mem": "Memphis Grizzlies",
    "memphis": "Memphis Grizzlies",
    "memphis grizzlies": "Memphis Grizzlies",
    "grizzlies": "Memphis Grizzlies",
    # Miami Heat
    "mia": "Miami Heat",
    "miami": "Miami Heat",
    "miami heat": "Miami Heat",
    "heat": "Miami Heat",
    # Milwaukee Bucks
    "mil": "Milwaukee Bucks",
    "milwaukee": "Milwaukee Bucks",
    "milwaukee bucks": "Milwaukee Bucks",
    "bucks": "Milwaukee Bucks",
    # Minnesota Timberwolves
    "min": "Minnesota Timberwolves",
    "minnesota": "Minnesota Timberwolves",
    "minnesota timberwolves": "Minnesota Timberwolves",
    "timberwolves": "Minnesota Timberwolves",
    "wolves": "Minnesota Timberwolves",
    # New Orleans Pelicans
    "nop": "New Orleans Pelicans",
    "no": "New Orleans Pelicans",
    "neworleans": "New Orleans Pelicans",
    "new orleans": "New Orleans Pelicans",
    "new orleans pelicans": "New Orleans Pelicans",
    "pelicans": "New Orleans Pelicans",
    # New York Knicks
    "nyk": "New York Knicks",
    "ny": "New York Knicks",
    "newyork": "New York Knicks",
    "new york": "New York Knicks",
    "new york knicks": "New York Knicks",
    "knicks": "New York Knicks",
    # Oklahoma City Thunder
    "okc": "Oklahoma City Thunder",
    "oklahomacity": "Oklahoma City Thunder",
    "oklahoma city": "Oklahoma City Thunder",
    "oklahoma city thunder": "Oklahoma City Thunder",
    "seattle": "Oklahoma City Thunder",
    "seattle supersonics": "Oklahoma City Thunder",
    "thunder": "Oklahoma City Thunder",
    # Orlando Magic
    "orl": "Orlando Magic",
    "orlando": "Orlando Magic",
    "orlando magic": "Orlando Magic",
    "magic": "Orlando Magic",
    # Philadelphia 76ers
    "phi": "Philadelphia 76ers",
    "philadelphia": "Philadelphia 76ers",
    "philadelphia 76ers": "Philadelphia 76ers",
    "76ers": "Philadelphia 76ers",
    "sixers": "Philadelphia 76ers",
    # Phoenix Suns
    "phx": "Phoenix Suns",
    "pho": "Phoenix Suns",
    "phoenix": "Phoenix Suns",
    "phoenix suns": "Phoenix Suns",
    "suns": "Phoenix Suns",
    # Portland Trail Blazers
    "por": "Portland Trail Blazers",
    "portland": "Portland Trail Blazers",
    "portland trail blazers": "Portland Trail Blazers",
    "trail blazers": "Portland Trail Blazers",
    "blazers": "Portland Trail Blazers",
    # Sacramento Kings
    "sac": "Sacramento Kings",
    "sacramento": "Sacramento Kings",
    "sacramento kings": "Sacramento Kings",
    "kings": "Sacramento Kings",
    # San Antonio Spurs
    "sas": "San Antonio Spurs",
    "sa": "San Antonio Spurs",
    "sanantonio": "San Antonio Spurs",
    "san antonio": "San Antonio Spurs",
    "san antonio spurs": "San Antonio Spurs",
    "spurs": "San Antonio Spurs",
    # Toronto Raptors
    "tor": "Toronto Raptors",
    "toronto": "Toronto Raptors",
    "toronto raptors": "Toronto Raptors",
    "raptors": "Toronto Raptors",
    # Utah Jazz
    "uta": "Utah Jazz",
    "utah": "Utah Jazz",
    "utah jazz": "Utah Jazz",
    "jazz": "Utah Jazz",
    # Washington Wizards
    "was": "Washington Wizards",
    "wsh": "Washington Wizards",
    "washington": "Washington Wizards",
    "washington wizards": "Washington Wizards",
    "wizards": "Washington Wizards",
}


def normalize_nba_team(raw_name: str, *, strict: bool = False) -> str:
    """
    Normalize any NBA team name, abbreviation, or compact code to its canonical 30-team name.
    Falls back to stripped raw_name if unknown (unless strict=True).
    """
    cleaned = " ".join(str(raw_name).strip().split())
    key = cleaned.lower()
    if key in NBA_TEAM_ALIAS_MAP:
        return NBA_TEAM_ALIAS_MAP[key]
    compact_key = key.replace(" ", "").replace(".", "")
    if compact_key in NBA_TEAM_ALIAS_MAP:
        return NBA_TEAM_ALIAS_MAP[compact_key]
    if strict:
        raise ValueError(f"Unknown NBA team name: {raw_name!r}")
    return cleaned


def to_chinese_team_name(raw_name: str) -> str:
    """Convert any NBA team name/abbreviation into its standard Chinese display name."""
    if not raw_name:
        return "未知球队"
    canon = normalize_nba_team(str(raw_name))
    return NBA_TEAM_ZH_MAP.get(canon, canon)


def infer_nba_season(tipoff_utc: str | datetime) -> str:
    """
    Infer NBA season string (e.g., '2026-27') from tipoff UTC timestamp.
    NBA seasons run roughly October through June.
    """
    if isinstance(tipoff_utc, str):
        dt = datetime.fromisoformat(tipoff_utc.replace("Z", "+00:00"))
    else:
        dt = tipoff_utc
    dt = dt.astimezone(timezone.utc)
    start_year = dt.year if dt.month >= 8 else dt.year - 1
    end_yy = (start_year + 1) % 100
    return f"{start_year}-{end_yy:02d}"


def backfill_completed_scores(
    conn: sqlite3.Connection,
    score_events: Iterable[dict[str, Any]],
) -> int:
    """
    Backfill final scores into `matches` from The Odds API `/scores` payload.

    Expected event schema:
      {
        "id": "<match_id>",
        "completed": True,
        "home_team": "Boston Celtics",
        "away_team": "Los Angeles Lakers",
        "scores": [{"name": "Boston Celtics", "score": "114"}, ...]
      }
    """
    updated = 0
    for ev in score_events:
        if not ev.get("completed"):
            continue
        scores_list = ev.get("scores") or []
        if len(scores_list) < 2:
            continue

        home_canon = normalize_nba_team(ev["home_team"])
        away_canon = normalize_nba_team(ev["away_team"])
        score_map: dict[str, int] = {}
        for item in scores_list:
            if item.get("score") is None:
                continue
            team_canon = normalize_nba_team(item["name"])
            score_map[team_canon] = int(item["score"])

        if home_canon in score_map and away_canon in score_map:
            updated += update_match_result(
                conn,
                match_id=str(ev["id"]),
                home_score=score_map[home_canon],
                away_score=score_map[away_canon],
            )
    conn.commit()
    return updated
