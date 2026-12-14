"""
scripts/backfill_oddspapi_history.py — OddsPapi v4 Zero-Quota-Score Real NBA High-Frequency Backfill.

Upgraded Production Rules:
1. Base URL: https://api.oddspapi.io/v4; auth strictly via ?apiKey=... query param.
2. Zero-Quota Final Scores (avoids hitting 250/month regular quota):
   - Tier 1 (2025-26 season): Local data/raw/nba_2025_26_closing_lines_ats.csv matched via
     normalized home/away + merge_asof(direction="nearest", tolerance=2h) (0 API calls).
   - Tier 2 (2026-27 season, Oct 2026+): Free public ESPN NBA scoreboard API (cached locally,
     0 OddsPapi calls), matched via normalized home/away + merge_asof(tolerance=2h).
   - Tier 3 (rare fallback): /v4/scores ONLY if both Tier 1 & Tier 2 miss, protected by a
     HARD CAP of max_regular_quota=30 calls per run (exceeding skips fixture cleanly).
3. Free GET /v4/historical-odds in 2 batches of <=3 verified bookmaker slugs:
     Batch 1: pinnacle,bet365,fanduel
     Batch 2: draftkings,betmgm,unibet
4. Mandatory >= 3.2s delay + HTTP 429 exponential backoff + per-match SQLite WAL persistence
   in isolated data/oddspapi_nba_history.db (resumable; NEVER touches live DB).
5. Progress + elapsed + ETA printed every 50 matches. Optional --auto-train triggers
   scripts/train_oddspapi_model.py upon completion.
"""
from __future__ import annotations

import argparse
import gc
import json
import logging
import math
import subprocess
import sys
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.input.db_manager import (
    DEFAULT_DB_PATH,
    _get_env_with_windows_registry_fallback,
    get_connection,
    init_db,
    insert_odds_snapshots,
    load_snapshots_df,
    upsert_match,
)
from src.input.nba_schedule_sync import infer_nba_season, normalize_nba_team
from src.input.odds_collector import parse_utc_iso, to_utc_iso
from src.process.microstructure import FEATURE_COLUMNS, build_features

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("backfill_oddspapi")

ODDSPAPI_BASE = "https://api.oddspapi.io/v4"
CACHE_DIR = ROOT_DIR / "data" / "raw" / "oddspapi_cache"
DEFAULT_HISTORY_DB = ROOT_DIR / "data" / "oddspapi_nba_history.db"
LOCAL_2025_26_CSV = ROOT_DIR / "data" / "raw" / "nba_2025_26_closing_lines_ats.csv"

BOOKMAKER_BATCHES: tuple[tuple[str, ...], ...] = (
    ("pinnacle", "bet365", "fanduel"),
    ("draftkings", "betmgm", "unibet"),
)
SHARP_SLUGS = {"pinnacle"}


class RateLimitedOddsPapiClient:
    """Polite OddsPapi v4 client enforcing >=3.2s delay, 429 backoff & hard regular-quota cap."""

    def __init__(
        self,
        api_key: str,
        min_delay_sec: float = 3.2,
        max_retries: int = 5,
        max_regular_quota: int = 30,
    ) -> None:
        if not api_key:
            raise ValueError("ODDSPAPI_API_KEY is empty. Set ODDSPAPI_API_KEY in environment.")
        self.api_key = api_key.strip()
        self.min_delay = max(3.2, float(min_delay_sec))
        self.max_retries = int(max_retries)
        self.max_regular_quota = int(max_regular_quota)
        self._last_req_ts = 0.0
        self.session = requests.Session()
        self.regular_calls = 0
        self.free_historical_calls = 0

    def can_use_regular_quota(self) -> bool:
        return self.regular_calls < self.max_regular_quota

    def _sleep_if_needed(self) -> None:
        elapsed = time.monotonic() - self._last_req_ts
        if self._last_req_ts > 0.0 and elapsed < self.min_delay:
            time.sleep(self.min_delay - elapsed)

    def get_json(
        self,
        endpoint: str,
        params: dict[str, Any] | None = None,
        *,
        is_free_historical: bool = False,
        allow_404: bool = False,
        timeout: int = 90,
    ) -> Any:
        if not is_free_historical and not self.can_use_regular_quota():
            logger.warning(
                "Regular quota hard cap reached (%d/%d); refusing regular call to %s",
                self.regular_calls, self.max_regular_quota, endpoint,
            )
            return None

        url = f"{ODDSPAPI_BASE}{endpoint}"
        q = {"apiKey": self.api_key}
        if params:
            q.update(params)

        backoff = 6.0
        for attempt in range(1, self.max_retries + 1):
            self._sleep_if_needed()
            self._last_req_ts = time.monotonic()
            try:
                resp = self.session.get(url, params=q, timeout=timeout)
            except requests.RequestException as exc:
                if attempt == self.max_retries:
                    raise
                logger.warning("Request error on %s (%d/%d): %s; sleeping %.1fs", endpoint, attempt, self.max_retries, exc, backoff)
                time.sleep(backoff)
                backoff = min(backoff * 2.0, 90.0)
                continue

            if is_free_historical:
                self.free_historical_calls += 1
            else:
                self.regular_calls += 1

            if resp.status_code == 429:
                wait_s = max(backoff, float(resp.headers.get("Retry-After", 0) or 0))
                logger.warning("HTTP 429 on %s (attempt %d/%d); backing off %.1fs", endpoint, attempt, self.max_retries, wait_s)
                time.sleep(wait_s)
                backoff = min(backoff * 2.0, 120.0)
                continue

            if resp.status_code == 404 and allow_404:
                return None

            if resp.status_code != 200:
                raise RuntimeError(f"GET {endpoint} failed with HTTP {resp.status_code}: {resp.text[:250]}")

            return resp.json()

        raise RuntimeError(f"GET {endpoint} exhausted {self.max_retries} retries after HTTP 429.")


def load_or_fetch_bookmakers(client: RateLimitedOddsPapiClient) -> set[str]:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_file = CACHE_DIR / "bookmakers.json"
    if cache_file.exists():
        data = json.loads(cache_file.read_text(encoding="utf-8"))
    else:
        data = client.get_json("/bookmakers", is_free_historical=False) or []
        cache_file.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    return {str(b["slug"]).strip().lower() for b in data if isinstance(b, dict) and b.get("slug")}


def load_or_fetch_nba_markets(
    client: RateLimitedOddsPapiClient,
) -> tuple[tuple[str, str, str], dict[str, tuple[float, str, str]]]:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_file = CACHE_DIR / "markets_sport11.json"
    if cache_file.exists():
        markets = json.loads(cache_file.read_text(encoding="utf-8"))
    else:
        markets = client.get_json("/markets", {"sportId": 11}, is_free_historical=False) or []
        cache_file.write_text(json.dumps(markets, ensure_ascii=False, indent=2), encoding="utf-8")

    ml_info: tuple[str, str, str] | None = None
    spread_map: dict[str, tuple[float, str, str]] = {}

    for m in markets:
        if m.get("sportId") != 11 or m.get("playerProp") or m.get("period") != "result":
            continue
        mtype = str(m.get("marketType") or "").lower()
        outcomes = m.get("outcomes") or []
        if len(outcomes) != 2:
            continue
        o_home = next((o for o in outcomes if str(o.get("outcomeName")) == "1"), None)
        o_away = next((o for o in outcomes if str(o.get("outcomeName")) == "2"), None)
        if not o_home or not o_away:
            continue

        mid_str = str(m["marketId"])
        oh_id, oa_id = str(o_home["outcomeId"]), str(o_away["outcomeId"])
        if mtype == "moneyline" and ml_info is None:
            ml_info = (mid_str, oh_id, oa_id)
        elif mtype == "spreads" and m.get("handicap") is not None:
            spread_map[mid_str] = (float(m["handicap"]), oh_id, oa_id)

    if ml_info is None:
        raise RuntimeError("Could not auto-detect NBA moneyline marketId from /v4/markets!")
    return ml_info, spread_map


def load_or_fetch_finished_fixtures(
    client: RateLimitedOddsPapiClient,
    *,
    refresh: bool = False,
) -> list[dict[str, Any]]:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_file = CACHE_DIR / "fixtures_nba_finished.json"
    if cache_file.exists() and not refresh:
        return json.loads(cache_file.read_text(encoding="utf-8"))
    fx = client.get_json(
        "/fixtures",
        {"sportId": 11, "tournamentId": 132, "statusId": 2},
        is_free_historical=False,
        allow_404=True,
    ) or []
    cache_file.write_text(json.dumps(fx, ensure_ascii=False), encoding="utf-8")
    return fx


# ---------------------------------------------------------------------------
# Zero-Quota Final Score Resolvers (Local 2025-26 CSV + Free ESPN 2026-27 API)
# ---------------------------------------------------------------------------

def _load_espn_2026_27_scores(start_date: date, end_date: date) -> pd.DataFrame:
    """Fetch & cache free ESPN NBA final scores for 2026-27 season (0 OddsPapi quota)."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_file = CACHE_DIR / "espn_scores_2026_27.json"
    cached_by_day: dict[str, list[dict[str, Any]]] = {}
    if cache_file.exists():
        cached_by_day = json.loads(cache_file.read_text(encoding="utf-8"))

    sess = requests.Session()
    cur = start_date
    fetched_days = 0
    while cur <= end_date:
        ds = cur.strftime("%Y%m%d")
        if ds not in cached_by_day:
            try:
                r = sess.get(
                    "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/scoreboard",
                    params={"dates": ds},
                    timeout=15,
                )
                day_rows: list[dict[str, Any]] = []
                if r.status_code == 200:
                    for ev in r.json().get("events") or []:
                        comp = (ev.get("competitions") or [{}])[0]
                        if not comp.get("status", {}).get("type", {}).get("completed"):
                            continue
                        comps = comp.get("competitors") or []
                        hc = next((c for c in comps if c.get("homeAway") == "home"), None)
                        ac = next((c for c in comps if c.get("homeAway") == "away"), None)
                        if not hc or not ac or hc.get("score") is None or ac.get("score") is None:
                            continue
                        day_rows.append(
                            {
                                "start_ts": ev.get("date"),
                                "home_canon": normalize_nba_team(hc["team"]["displayName"]),
                                "away_canon": normalize_nba_team(ac["team"]["displayName"]),
                                "home_score": int(hc["score"]),
                                "away_score": int(ac["score"]),
                            }
                        )
                cached_by_day[ds] = day_rows
                fetched_days += 1
            except requests.RequestException as exc:
                logger.warning("ESPN fetch failed for %s: %s", ds, exc)
        cur += timedelta(days=1)

    if fetched_days > 0:
        cache_file.write_text(json.dumps(cached_by_day, ensure_ascii=False, indent=2), encoding="utf-8")
        logger.info("Cached %d new days of free ESPN 2026-27 NBA scores.", fetched_days)

    all_rows = [row for rows in cached_by_day.values() for row in rows]
    if not all_rows:
        return pd.DataFrame(columns=["start_ts", "home_canon", "away_canon", "home_score", "away_score"])
    df = pd.DataFrame(all_rows)
    df["start_ts"] = pd.to_datetime(df["start_ts"], utc=True)
    return df.drop_duplicates(subset=["start_ts", "home_canon", "away_canon"])


def build_zero_quota_score_lookup(
    target_fixtures: list[dict[str, Any]],
) -> dict[str, tuple[int, int, int, str]]:
    """
    Build {fixtureId: (home_score, away_score, home_win, source)} using:
      1. Local data/raw/nba_2025_26_closing_lines_ats.csv (merge_asof tolerance=2h)
      2. Free ESPN NBA scoreboard API for 2026-27 games (merge_asof tolerance=2h)
    """
    if not target_fixtures:
        return {}

    fx_df = pd.DataFrame(
        [
            {
                "fixtureId": str(f["fixtureId"]),
                "start_ts": pd.Timestamp(parse_utc_iso(f["startTime"])),
                "home_canon": normalize_nba_team(f["participant1Name"]),
                "away_canon": normalize_nba_team(f["participant2Name"]),
            }
            for f in target_fixtures
        ]
    )

    score_sources: list[tuple[str, pd.DataFrame]] = []

    if LOCAL_2025_26_CSV.exists():
        c1 = pd.read_csv(LOCAL_2025_26_CSV)
        c1_clean = pd.DataFrame(
            {
                "start_ts": pd.to_datetime(c1["start_time_utc"], utc=True),
                "home_canon": c1["home_team"].apply(normalize_nba_team),
                "away_canon": c1["away_team"].apply(normalize_nba_team),
                "home_score": c1["home_score"].astype(int),
                "away_score": c1["away_score"].astype(int),
            }
        )
        score_sources.append(("local_csv_2025_26", c1_clean))

    # Fetch ESPN scores covering any fixtures on/after 2026-10-01
    fx_2627 = fx_df[fx_df["start_ts"] >= pd.Timestamp("2026-10-01T00:00:00Z")]
    if not fx_2627.empty:
        d_min = (fx_2627["start_ts"].min() - pd.Timedelta(days=1)).date()
        d_max = (fx_2627["start_ts"].max() + pd.Timedelta(days=1)).date()
        espn_df = _load_espn_2026_27_scores(d_min, d_max)
        if not espn_df.empty:
            score_sources.append(("espn_free_api", espn_df))

    lookup: dict[str, tuple[int, int, int, str]] = {}
    for src_name, src_df in score_sources:
        unmatched = fx_df[~fx_df["fixtureId"].isin(lookup.keys())]
        if unmatched.empty:
            break
        m = pd.merge_asof(
            unmatched.sort_values("start_ts", kind="mergesort"),
            src_df.sort_values("start_ts", kind="mergesort"),
            on="start_ts",
            by=["home_canon", "away_canon"],
            direction="nearest",
            tolerance=pd.Timedelta(hours=2),
        )
        hit = m[m["home_score"].notna()]
        for r in hit.itertuples(index=False):
            hs, aws = int(r.home_score), int(r.away_score)
            if hs != aws:
                lookup[str(r.fixtureId)] = (hs, aws, 1 if hs > aws else 0, src_name)

    logger.info(
        "Zero-quota score lookup matched %d / %d fixtures (remaining for /v4/scores fallback: %d)",
        len(lookup), len(fx_df), len(fx_df) - len(lookup),
    )
    return lookup


# ---------------------------------------------------------------------------
# Tick Pairing & Historical Extraction
# ---------------------------------------------------------------------------

def _parse_outcome_ticks(
    market_obj: dict[str, Any],
    outcome_id: str,
    tip_dt: datetime,
) -> list[tuple[datetime, float, bool]]:
    outcomes = market_obj.get("outcomes") or {}
    raw_ticks = ((outcomes.get(outcome_id) or {}).get("players") or {}).get("0") or []
    ticks: list[tuple[datetime, float, bool]] = []
    for t in raw_ticks:
        ts_str, price = t.get("createdAt"), t.get("price")
        if not ts_str or price is None:
            continue
        try:
            dt = parse_utc_iso(ts_str)
            p = float(price)
        except (ValueError, TypeError):
            continue
        if dt >= tip_dt or not (1.01 < p < 50.0):
            continue
        ticks.append((dt, p, bool(t.get("active", True))))
    ticks.sort(key=lambda x: x[0])
    return ticks


def _pair_two_way_ticks(
    home_ticks: list[tuple[datetime, float, bool]],
    away_ticks: list[tuple[datetime, float, bool]],
    match_id: str,
    tip_dt: datetime,
    bookmaker: str,
    book_tier: str,
    market_type: str,
    line_value: float | None,
) -> list[dict[str, Any]]:
    if not home_ticks or not away_ticks:
        return []
    raw_ts = sorted({t[0] for t in home_ticks} | {t[0] for t in away_ticks})
    merged_ts: list[datetime] = []
    for ts in raw_ts:
        if merged_ts and (ts - merged_ts[-1]).total_seconds() <= 2.0:
            merged_ts[-1] = ts
        else:
            merged_ts.append(ts)

    hi, ai = 0, 0
    cur_h = cur_a = None
    states: list[tuple[datetime, float, float, int]] = []
    for ts in merged_ts:
        while hi < len(home_ticks) and home_ticks[hi][0] <= ts:
            cur_h = home_ticks[hi]
            hi += 1
        while ai < len(away_ticks) and away_ticks[ai][0] <= ts:
            cur_a = away_ticks[ai]
            ai += 1
        if cur_h is None or cur_a is None:
            continue
        oh, oa = cur_h[1], cur_a[1]
        is_susp = 0 if (cur_h[2] and cur_a[2]) else 1
        if states:
            _, p_oh, p_oa, p_susp = states[-1]
            if math.isclose(p_oh, oh, abs_tol=1e-6) and math.isclose(p_oa, oa, abs_tol=1e-6) and p_susp == is_susp:
                continue
        states.append((ts, oh, oa, is_susp))

    snaps: list[dict[str, Any]] = []
    n_s = len(states)
    tip_minus_1s = tip_dt - pd.Timedelta(seconds=1)
    for idx, (ts, oh, oa, is_susp) in enumerate(states):
        mtt = (tip_dt - ts).total_seconds() / 60.0
        if mtt <= 0.0:
            continue
        ls_dt = max(ts, states[idx + 1][0] - pd.Timedelta(seconds=1)) if idx + 1 < n_s else max(ts, tip_minus_1s)
        ls_dt = min(ls_dt, tip_minus_1s)
        snaps.append(
            {
                "match_id": match_id,
                "captured_utc": to_utc_iso(ts),
                "last_seen_utc": to_utc_iso(ls_dt),
                "mins_to_tipoff": mtt,
                "bookmaker": bookmaker,
                "book_tier": book_tier,
                "market_type": market_type,
                "line_value": line_value,
                "odds_home": oh,
                "odds_away": oa,
                "is_suspended": is_susp,
            }
        )
    return snaps


def _extract_fixture_snapshots(
    hist_payload: dict[str, Any],
    match_id: str,
    tip_dt: datetime,
    ml_info: tuple[str, str, str],
    spread_map: dict[str, tuple[float, str, str]],
) -> list[dict[str, Any]]:
    ml_mid, ml_oh_id, ml_oa_id = ml_info
    bookmakers_dict = hist_payload.get("bookmakers") or {}
    all_snaps: list[dict[str, Any]] = []

    for bm_slug, bm_obj in bookmakers_dict.items():
        bm = str(bm_slug).strip().lower()
        tier = "sharp" if bm in SHARP_SLUGS else "soft"
        mkts = bm_obj.get("markets") or {}

        if ml_mid in mkts:
            ht = _parse_outcome_ticks(mkts[ml_mid], ml_oh_id, tip_dt)
            at = _parse_outcome_ticks(mkts[ml_mid], ml_oa_id, tip_dt)
            all_snaps.extend(_pair_two_way_ticks(ht, at, match_id, tip_dt, bm, tier, "h2h", None))

        spread_candidates: list[tuple[int, float, list[dict[str, Any]]]] = []
        for s_mid, (line_val, s_oh_id, s_oa_id) in spread_map.items():
            if s_mid not in mkts:
                continue
            ht = _parse_outcome_ticks(mkts[s_mid], s_oh_id, tip_dt)
            at = _parse_outcome_ticks(mkts[s_mid], s_oa_id, tip_dt)
            if not ht or not at:
                continue
            paired = _pair_two_way_ticks(ht, at, match_id, tip_dt, bm, tier, "spreads", line_val)
            if paired:
                last_p = paired[-1]
                spread_candidates.append((len(paired), -abs(last_p["odds_home"] - last_p["odds_away"]), paired))

        if spread_candidates:
            spread_candidates.sort(key=lambda x: (x[1] > -0.35, x[0], x[1]), reverse=True)
            all_snaps.extend(spread_candidates[0][2])

    return all_snaps


def _extract_final_score(scores_payload: dict[str, Any] | None) -> tuple[int | None, int | None, int | None]:
    if not scores_payload:
        return None, None, None
    periods = (scores_payload.get("scores") or {}).get("periods") or {}
    fin = periods.get("result") or periods.get("fulltime")
    if not fin:
        return None, None, None
    s1, s2 = fin.get("participant1Score"), fin.get("participant2Score")
    if s1 is None or s2 is None:
        return None, None, None
    hs, aws = int(s1), int(s2)
    return hs, aws, (1 if hs > aws else (0 if aws > hs else None))


def backfill_nba_history(
    *,
    db_path: Path = DEFAULT_HISTORY_DB,
    limit: int = 1000,
    min_date: str = "2026-02-01",
    min_delay: float = 3.2,
    max_regular_quota: int = 30,
    refresh_fixtures: bool = False,
) -> dict[str, Any]:
    if str(db_path.resolve()).lower() == str(Path(DEFAULT_DB_PATH).resolve()).lower():
        raise ValueError("Refusing to write OddsPapi historical backfill into live DB data/nba_odds_market.db!")

    api_key = _get_env_with_windows_registry_fallback("ODDSPAPI_API_KEY")
    client = RateLimitedOddsPapiClient(
        api_key=api_key,
        min_delay_sec=min_delay,
        max_regular_quota=max_regular_quota,
    )
    init_db(db_path)

    valid_slugs = load_or_fetch_bookmakers(client)
    verified_batches = [[s for s in batch if s in valid_slugs] for batch in BOOKMAKER_BATCHES]
    verified_batches = [b for b in verified_batches if b]
    ml_info, spread_map = load_or_fetch_nba_markets(client)

    fixtures = load_or_fetch_finished_fixtures(client, refresh=refresh_fixtures)
    finished = [
        f for f in fixtures
        if f.get("statusId") == 2
        and f.get("startTime")
        and str(f["startTime"]) >= min_date
        and f.get("participant1Name")
        and f.get("participant2Name")
    ]
    finished.sort(key=lambda x: str(x["startTime"]), reverse=True)
    target_fixtures = finished[:limit] if limit > 0 else finished

    # Pre-resolve final scores with 0 OddsPapi quota (CSV + ESPN)
    zero_quota_scores = build_zero_quota_score_lookup(target_fixtures)

    conn = get_connection(db_path)
    t_start = time.monotonic()
    processed = 0
    skipped_resume = 0
    skipped_no_score_cap = 0
    skipped_no_snaps = 0
    total_inserted = 0

    try:
        already_done = {
            r[0]
            for r in conn.execute("SELECT DISTINCT match_id FROM odds_snapshots").fetchall()
        }
        to_process_total = sum(1 for f in target_fixtures if str(f["fixtureId"]) not in already_done)
        logger.info(
            "Backfill plan: target=%d (min_date=%s) | already_done=%d | remaining=%d | regular_quota_cap=%d",
            len(target_fixtures), min_date, len(target_fixtures) - to_process_total, to_process_total, max_regular_quota,
        )

        for idx, fx in enumerate(target_fixtures, 1):
            fid = str(fx["fixtureId"])
            if fid in already_done:
                skipped_resume += 1
                continue

            tip_dt = parse_utc_iso(fx["startTime"])
            tip_iso = to_utc_iso(tip_dt)
            home_team = normalize_nba_team(fx["participant1Name"])
            away_team = normalize_nba_team(fx["participant2Name"])
            season = infer_nba_season(tip_dt)

            # Resolve final score (0-quota CSV/ESPN first, /v4/scores fallback with hard cap)
            if fid in zero_quota_scores:
                hs, aws, hw, score_src = zero_quota_scores[fid]
            else:
                if not client.can_use_regular_quota():
                    skipped_no_score_cap += 1
                    logger.warning(
                        "[%d/%d] Skipping %s (no CSV/ESPN score & regular quota cap %d reached)",
                        idx, len(target_fixtures), fid, max_regular_quota,
                    )
                    continue
                sc_payload = client.get_json(
                    "/scores",
                    {"fixtureId": fid},
                    is_free_historical=False,
                    allow_404=True,
                    timeout=20,
                )
                hs, aws, hw = _extract_final_score(sc_payload)
                score_src = "oddspapi_scores_fallback"
                if hw is None:
                    skipped_no_score_cap += 1
                    continue

            # Fetch FREE /v4/historical-odds in 2 batches of <=3 bookmakers
            fx_snaps: list[dict[str, Any]] = []
            for batch in verified_batches:
                try:
                    hist = client.get_json(
                        "/historical-odds",
                        {"fixtureId": fid, "bookmakers": ",".join(batch)},
                        is_free_historical=True,
                        allow_404=True,
                        timeout=90,
                    )
                except Exception as exc:
                    logger.warning("Historical batch %s failed for %s: %s", batch, fid, exc)
                    hist = None
                if isinstance(hist, dict):
                    fx_snaps.extend(_extract_fixture_snapshots(hist, fid, tip_dt, ml_info, spread_map))
                del hist
                gc.collect()

            if not fx_snaps:
                skipped_no_snaps += 1
                continue

            upsert_match(
                conn,
                {
                    "match_id": fid,
                    "league": "basketball_nba",
                    "season": season,
                    "tipoff_utc": tip_iso,
                    "home_team": home_team,
                    "away_team": away_team,
                    "home_score": hs,
                    "away_score": aws,
                    "home_win": hw,
                },
            )
            ins, _ = insert_odds_snapshots(conn, fx_snaps)
            conn.commit()

            processed += 1
            total_inserted += ins

            # Every 50 matches (and first 5), print detailed progress + elapsed + ETA
            if processed <= 5 or processed % 50 == 0 or processed == to_process_total:
                elapsed_s = time.monotonic() - t_start
                rate = elapsed_s / max(processed, 1)
                rem_matches = max(0, to_process_total - processed - skipped_no_snaps - skipped_no_score_cap)
                eta_min = (rem_matches * rate) / 60.0
                logger.info(
                    "PROGRESS [%d/%d new | %d total] %s (%s @ %s, %s, src=%s, snaps=%d) | "
                    "elapsed=%.1fmin | ETA=%.1fmin | reg_quota=%d/%d | free_hist=%d",
                    processed, to_process_total, processed + skipped_resume,
                    fid, away_team, home_team, tip_iso[:10], score_src, ins,
                    elapsed_s / 60.0, eta_min,
                    client.regular_calls, max_regular_quota, client.free_historical_calls,
                )
    finally:
        conn.close()

    return {
        "db_path": str(db_path),
        "target_fixtures": len(target_fixtures),
        "processed_now": processed,
        "skipped_resume": skipped_resume,
        "skipped_no_snaps": skipped_no_snaps,
        "skipped_no_score_cap": skipped_no_score_cap,
        "snapshots_inserted_now": total_inserted,
        "regular_quota_calls_used": client.regular_calls,
        "free_historical_calls_used": client.free_historical_calls,
        "elapsed_minutes": round((time.monotonic() - t_start) / 60.0, 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="OddsPapi v4 Zero-Quota-Score NBA Historical Backfill")
    parser.add_argument("--db", default=str(DEFAULT_HISTORY_DB), help="Isolated target SQLite DB")
    parser.add_argument("--limit", type=int, default=1000, help="Max finished NBA matches to backfill")
    parser.add_argument("--min-date", default="2026-02-01", help="Earliest ISO date with Pinnacle coverage")
    parser.add_argument("--min-delay", type=float, default=3.2, help="Min seconds between API requests")
    parser.add_argument("--max-regular-quota", type=int, default=30, help="Hard cap on regular quota calls")
    parser.add_argument("--refresh-fixtures", action="store_true", help="Refresh cached /v4/fixtures list")
    parser.add_argument("--auto-train", action="store_true", help="Automatically run train_oddspapi_model.py when done")
    args = parser.parse_args()

    res = backfill_nba_history(
        db_path=Path(args.db),
        limit=args.limit,
        min_date=args.min_date,
        min_delay=args.min_delay,
        max_regular_quota=args.max_regular_quota,
        refresh_fixtures=args.refresh_fixtures,
    )
    print("\nBackfill summary:", json.dumps(res, indent=2, ensure_ascii=False))

    if args.auto_train:
        logger.info("Launching formal Walk-Forward training & GATE_PASS exam (scripts/train_oddspapi_model.py)...")
        subprocess.run(
            [sys.executable, str(ROOT_DIR / "scripts" / "train_oddspapi_model.py"), "--db", args.db],
            cwd=str(ROOT_DIR),
            check=True,
        )


if __name__ == "__main__":
    main()
