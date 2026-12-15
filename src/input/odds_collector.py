"""
src/input/odds_collector.py — NBA Adaptive Tiered Odds Collector (Zero-Paid Testing Patch).

Implements AI_AGENT_SPEC v2.0 Section 1.1 [IN-1] + Testing-Phase Patch:
- Disables regions="eu,us"; uses bookmakers param (<=10 cross-region books = 1 region)
- Default markets=["h2h"] (1 Credit/call); supports ["h2h", "spreads", "totals"]
- Pre-flight FREE /events check before calling paid /odds endpoint
- Parses x-requests-remaining header; auto-sleeps/halts /odds when remaining <= 20
- No-change deduplicated DB writes via in-memory cache + last_seen_utc (gap <= 1.8 * poll_interval)
- Reserves BaseOddsProvider & OddsPapiAdapter interface for Phase 2 migration
"""
from __future__ import annotations

import json
import logging
import time
from abc import ABC, abstractmethod
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import requests

from src.input.db_manager import (
    DEFAULT_DB_PATH,
    DEFAULT_SETTINGS_PATH,
    get_connection,
    get_upcoming_matches,
    init_db,
    load_latest_snapshot_cache,
    load_settings,
    upsert_match,
    upsert_odds_snapshots_dedup,
)
from src.input.nba_schedule_sync import (
    backfill_completed_scores,
    infer_nba_season,
    normalize_nba_team,
)

logger = logging.getLogger(__name__)


class OddsAPIError(RuntimeError):
    """Raised on unrecoverable odds provider API errors."""


class BaseOddsProvider(ABC):
    """Abstract odds provider interface (The Odds API / OddsPapi / future feeds)."""

    @abstractmethod
    def fetch_events(self, sport_key: str) -> tuple[list[dict[str, Any]], dict[str, str | None]]:
        """Fetch upcoming events list (used for free pre-flight checks)."""

    @abstractmethod
    def fetch_odds(self, sport_key: str) -> tuple[list[dict[str, Any]], dict[str, str | None]]:
        """Fetch live pre-game odds for configured bookmakers and markets."""

    @abstractmethod
    def fetch_scores(
        self, sport_key: str, days_from: int = 3
    ) -> tuple[list[dict[str, Any]], dict[str, str | None]]:
        """Fetch recent completed scores for result backfill."""


class OddsPapiAdapter(BaseOddsProvider):
    """
    Reserved Phase-2 adapter interface for OddsPapi (https://oddspapi.io).
    Normalizes OddsPapi payloads into the same canonical event/bookmaker/market structure
    expected by parse_odds_api_events().
    """

    def __init__(self, api_key: str = "", api_base: str = "https://api.oddspapi.io/v1") -> None:
        self.api_key = api_key
        self.api_base = api_base.rstrip("/")

    def fetch_events(self, sport_key: str) -> tuple[list[dict[str, Any]], dict[str, str | None]]:
        raise NotImplementedError(
            "OddsPapiAdapter.fetch_events() is reserved for Phase 2. "
            "Configure ODDSPAPI_API_KEY and implement endpoint mapping when activating OddsPapi."
        )

    def fetch_odds(self, sport_key: str) -> tuple[list[dict[str, Any]], dict[str, str | None]]:
        raise NotImplementedError(
            "OddsPapiAdapter.fetch_odds() is reserved for Phase 2."
        )

    def fetch_scores(
        self, sport_key: str, days_from: int = 3
    ) -> tuple[list[dict[str, Any]], dict[str, str | None]]:
        raise NotImplementedError(
            "OddsPapiAdapter.fetch_scores() is reserved for Phase 2."
        )


def to_utc_iso(dt: datetime) -> str:
    """Format a datetime strictly as ISO-8601 UTC 'YYYY-MM-DDTHH:MM:SSZ'."""
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    else:
        dt = dt.astimezone(timezone.utc)
    return dt.strftime("%Y-%m-%dT%H:%M:%SZ")


def parse_utc_iso(ts: str) -> datetime:
    """Parse an ISO-8601 timestamp string into a timezone-aware UTC datetime."""
    dt = datetime.fromisoformat(ts.replace("Z", "+00:00"))
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def to_decimal_odds(price: float, odds_format: str = "decimal") -> float:
    """Convert decimal, American, or Hong Kong odds into global Decimal Odds."""
    val = float(price)
    fmt = odds_format.lower()
    if fmt == "decimal":
        return val
    if fmt == "american":
        if val > 0:
            return 1.0 + val / 100.0
        if val < 0:
            return 1.0 + 100.0 / abs(val)
        raise ValueError("American odds cannot be 0.")
    if fmt in ("hk", "hongkong", "hong_kong"):
        return 1.0 + val
    raise ValueError(f"Unsupported odds_format: {odds_format!r}")


def get_configured_bookmakers(cfg: dict[str, Any]) -> list[str]:
    """
    Collect unique configured bookmakers in priority order (sharp -> soft -> target).
    Enforces max_bookmakers_per_call (default <=10 so The Odds API bills only 1 region).
    """
    books_cfg = cfg.get("bookmakers", {})
    max_books = int(cfg.get("league", {}).get("max_bookmakers_per_call", 10))
    seen: set[str] = set()
    ordered: list[str] = []
    for tier in ("sharp", "soft", "target"):
        for b in books_cfg.get(tier, []):
            key = str(b).strip().lower()
            if key and key not in seen:
                seen.add(key)
                ordered.append(key)
    if len(ordered) > max_books:
        raise ValueError(
            f"Configured {len(ordered)} unique bookmakers exceeds max_bookmakers_per_call={max_books} "
            f"(<=10 required to bill as 1 region on The Odds API)."
        )
    return ordered


def classify_book_tier(bookmaker_key: str, cfg: dict[str, Any]) -> str | None:
    """
    Map a bookmaker key to its configured tier ('sharp', 'soft', or 'target').
    Sharp takes precedence if a sharp anchor (e.g. pinnacle) is also listed as target.
    Returns None if the bookmaker is not tracked in config.
    """
    key = bookmaker_key.strip().lower()
    books_cfg = cfg.get("bookmakers", {})
    sharp = {b.lower() for b in books_cfg.get("sharp", [])}
    soft = {b.lower() for b in books_cfg.get("soft", [])}
    target = {b.lower() for b in books_cfg.get("target", [])}

    if key in sharp:
        return "sharp"
    if key in soft:
        return "soft"
    if key in target:
        return "target"
    return None


def determine_polling_interval_minutes(
    upcoming_tipoffs_utc: Sequence[str | datetime],
    now_utc: datetime,
    cfg: dict[str, Any],
) -> int:
    """
    Adaptive tiered polling state machine based on min(mins_to_tipoff) among
    active upcoming (pre-game, mins_to_tipoff > 0) matches.
    """
    tiers = cfg.get("polling_tiers_minutes", {})
    early_min = int(tiers.get("early_gt_24h", 180))
    mid_min = int(tiers.get("mid_2h_to_24h", 45))
    late_min = int(tiers.get("late_0_to_2h", 5))
    closing_min = int(tiers.get("closing_snap", 2))
    live_excl = float(tiers.get("live_exclude", 0))

    now_dt = now_utc.astimezone(timezone.utc) if now_utc.tzinfo else now_utc.replace(tzinfo=timezone.utc)
    pregame_mtts: list[float] = []
    for tip in upcoming_tipoffs_utc:
        tip_dt = parse_utc_iso(tip) if isinstance(tip, str) else tip.astimezone(timezone.utc)
        mtt = (tip_dt - now_dt).total_seconds() / 60.0
        if mtt > live_excl:
            pregame_mtts.append(mtt)

    if not pregame_mtts:
        return early_min

    min_mtt = min(pregame_mtts)
    if min_mtt <= closing_min:
        return closing_min
    if min_mtt <= 120.0:
        return late_min
    if min_mtt <= 1440.0:
        return mid_min
    return early_min


def _extract_two_way_market(
    market: dict[str, Any],
    home_team_canon: str,
    away_team_canon: str,
    odds_format: str = "decimal",
) -> tuple[float | None, float, float] | None:
    """
    Parse one The Odds API market object into (line_value, odds_home, odds_away).
    - h2h:     line_value=None, odds_home=home price, odds_away=away price
    - spreads: line_value=home point, odds_home=home price, odds_away=away price
    - totals:  line_value=total point, odds_home=Over price, odds_away=Under price
    """
    mtype = market.get("key")
    outcomes = market.get("outcomes") or []
    if len(outcomes) < 2:
        return None

    if mtype == "totals":
        over_o = next((o for o in outcomes if str(o.get("name", "")).strip().lower() == "over"), None)
        under_o = next((o for o in outcomes if str(o.get("name", "")).strip().lower() == "under"), None)
        if not over_o or not under_o or over_o.get("price") is None or under_o.get("price") is None:
            return None
        line_val = float(over_o["point"]) if over_o.get("point") is not None else (
            float(under_o["point"]) if under_o.get("point") is not None else None
        )
        return (
            line_val,
            to_decimal_odds(over_o["price"], odds_format),
            to_decimal_odds(under_o["price"], odds_format),
        )

    home_o = None
    away_o = None
    for o in outcomes:
        canon = normalize_nba_team(str(o.get("name", "")))
        if canon == home_team_canon:
            home_o = o
        elif canon == away_team_canon:
            away_o = o

    if not home_o or not away_o or home_o.get("price") is None or away_o.get("price") is None:
        return None

    if mtype == "h2h":
        line_val = None
    elif mtype == "spreads":
        if home_o.get("point") is not None:
            line_val = float(home_o["point"])
        elif away_o.get("point") is not None:
            line_val = -float(away_o["point"])
        else:
            return None
    else:
        return None

    return (
        line_val,
        to_decimal_odds(home_o["price"], odds_format),
        to_decimal_odds(away_o["price"], odds_format),
    )


def parse_odds_api_events(
    events: Sequence[dict[str, Any]],
    captured_utc: datetime,
    cfg: dict[str, Any],
    sport_key: str = "basketball_nba",
    allowed_markets_override: Sequence[str] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], int]:
    """
    Convert raw The Odds API events into canonical `matches` and `odds_snapshots` records.

    Returns (matches_rows, snapshot_rows, skipped_live_events_count).
    HARD GUARD: Events with mins_to_tipoff <= live_exclude (0) produce ZERO snapshots.
    """
    cap_dt = captured_utc.astimezone(timezone.utc) if captured_utc.tzinfo else captured_utc.replace(tzinfo=timezone.utc)
    cap_iso = to_utc_iso(cap_dt)
    allowed_markets = set(
        allowed_markets_override
        if allowed_markets_override is not None
        else cfg.get("league", {}).get("markets", ["h2h"])
    )
    odds_fmt = cfg.get("league", {}).get("odds_format", "decimal")
    live_exclude = float(cfg.get("polling_tiers_minutes", {}).get("live_exclude", 0))

    matches_rows: list[dict[str, Any]] = []
    snapshot_rows: list[dict[str, Any]] = []
    skipped_live = 0

    for ev in events:
        match_id = str(ev["id"])
        tip_dt = parse_utc_iso(ev["commence_time"])
        tip_iso = to_utc_iso(tip_dt)
        home_team = normalize_nba_team(ev["home_team"])
        away_team = normalize_nba_team(ev["away_team"])
        season = infer_nba_season(tip_dt)

        matches_rows.append(
            {
                "match_id": match_id,
                "league": sport_key,
                "season": season,
                "tipoff_utc": tip_iso,
                "home_team": home_team,
                "away_team": away_team,
                "home_score": None,
                "away_score": None,
                "home_win": None,
            }
        )

        mins_to_tipoff = (tip_dt - cap_dt).total_seconds() / 60.0
        if mins_to_tipoff <= live_exclude:
            skipped_live += 1
            continue

        for bm in ev.get("bookmakers") or []:
            bm_key = str(bm.get("key", "")).strip().lower()
            tier = classify_book_tier(bm_key, cfg)
            if tier is None:
                continue

            for market in bm.get("markets") or []:
                mtype = market.get("key")
                if mtype not in allowed_markets:
                    continue
                parsed = _extract_two_way_market(market, home_team, away_team, odds_format=odds_fmt)
                if parsed is None:
                    continue
                line_val, odds_h, odds_a = parsed
                snapshot_rows.append(
                    {
                        "match_id": match_id,
                        "captured_utc": cap_iso,
                        "last_seen_utc": cap_iso,
                        "mins_to_tipoff": mins_to_tipoff,
                        "bookmaker": bm_key,
                        "book_tier": tier,
                        "market_type": mtype,
                        "line_value": line_val,
                        "odds_home": odds_h,
                        "odds_away": odds_a,
                        "is_suspended": 0,
                    }
                )

    return matches_rows, snapshot_rows, skipped_live


class OddsCollector(BaseOddsProvider):
    """
    Thin client + deduplicated SQLite WAL writer for The Odds API
    (with free-tier quota optimization & OddsPapi provider hook).
    """

    def __init__(
        self,
        settings_path: str | Path = DEFAULT_SETTINGS_PATH,
        db_path: str | Path | None = None,
    ) -> None:
        self.cfg = load_settings(settings_path)
        self.db_path = Path(db_path or self.cfg.get("database", {}).get("path", DEFAULT_DB_PATH))
        init_db(self.db_path)

        api_cfg = self.cfg.get("api", {})
        self.provider_name = str(api_cfg.get("provider", "the_odds_api")).lower()
        self.api_base = str(api_cfg.get("odds_api_base", "https://api.the-odds-api.com/v4")).rstrip("/")
        self.api_key = str(api_cfg.get("odds_api_key", "")).strip()
        self.min_remaining_credits = int(api_cfg.get("min_remaining_credits", 20))
        self.quota_sleep_minutes = int(api_cfg.get("quota_sleep_minutes", 360))
        self.dedup_gap_multiplier = float(api_cfg.get("dedup_gap_multiplier", 1.8))
        self.timeout = int(api_cfg.get("timeout_seconds", 30))
        self.max_retries = int(api_cfg.get("max_retries", 4))
        self.retry_wait = int(api_cfg.get("retry_wait_seconds", 15))

        self.last_remaining_credits: int | None = None
        self.last_poll_interval_minutes: float = float(
            self.cfg.get("polling_tiers_minutes", {}).get("late_0_to_2h", 5)
        )

        # Warm in-memory latest-snapshot cache from SQLite
        conn = get_connection(self.db_path)
        try:
            self._latest_cache = load_latest_snapshot_cache(conn)
        finally:
            conn.close()

    def _update_quota(self, headers: Any) -> dict[str, str | None]:
        rem_raw = headers.get("x-requests-remaining")
        used_raw = headers.get("x-requests-used")
        if rem_raw is not None:
            try:
                self.last_remaining_credits = int(float(rem_raw))
            except (TypeError, ValueError):
                pass
        return {"remaining": rem_raw, "used": used_raw}

    def is_quota_low(self) -> bool:
        """Return True if known remaining credits <= min_remaining_credits (default 20)."""
        return (
            self.last_remaining_credits is not None
            and self.last_remaining_credits <= self.min_remaining_credits
        )

    def _get_json(self, path: str, params: dict[str, Any]) -> tuple[Any, dict[str, str | None]]:
        if not self.api_key:
            raise OddsAPIError(
                "ODDS_API_KEY is empty. Set the ODDS_API_KEY environment variable before live polling."
            )
        url = f"{self.api_base}{path}"
        req_params = {"apiKey": self.api_key, **params}

        last_err: Exception | None = None
        for attempt in range(1, self.max_retries + 1):
            try:
                resp = requests.get(url, params=req_params, timeout=self.timeout)
            except requests.exceptions.RequestException as exc:
                last_err = exc
                if attempt < self.max_retries:
                    logger.warning(
                        "Network error (%d/%d): %s; retrying in %ds",
                        attempt, self.max_retries, exc, self.retry_wait,
                    )
                    time.sleep(self.retry_wait)
                continue

            quota = self._update_quota(resp.headers)
            if resp.status_code != 200:
                raise OddsAPIError(f"HTTP {resp.status_code}: {resp.text[:250]}")

            return resp.json(), quota

        raise OddsAPIError(f"Network failed after {self.max_retries} retries: {last_err}")

    def build_odds_request_params(self, markets_override: Sequence[str] | None = None) -> dict[str, Any]:
        """
        Build /odds query params.
        FREE-TIER RULE: Disables regions="eu,us" and uses bookmakers (<=10 books = 1 region).
        """
        league_cfg = self.cfg.get("league", {})
        mkts = list(markets_override) if markets_override is not None else list(league_cfg.get("markets", ["h2h"]))
        bookmakers = get_configured_bookmakers(self.cfg)
        return {
            "bookmakers": ",".join(bookmakers),
            "markets": ",".join(mkts),
            "oddsFormat": league_cfg.get("odds_format", "decimal"),
            "dateFormat": "iso",
        }

    def fetch_events(self, sport_key: str) -> tuple[list[dict[str, Any]], dict[str, str | None]]:
        """FREE endpoint (/events, 0 credits): pre-flight check for upcoming games + quota header."""
        return self._get_json(f"/sports/{sport_key}/events", {"dateFormat": "iso"})

    def fetch_odds(
        self,
        sport_key: str,
        markets_override: Sequence[str] | None = None,
    ) -> tuple[list[dict[str, Any]], dict[str, str | None]]:
        """Paid /odds endpoint using bookmakers (<=10, no regions) & configured/gated markets."""
        params = self.build_odds_request_params(markets_override=markets_override)
        return self._get_json(f"/sports/{sport_key}/odds", params)

    def fetch_scores(
        self, sport_key: str, days_from: int = 3
    ) -> tuple[list[dict[str, Any]], dict[str, str | None]]:
        params = {"daysFrom": days_from, "dateFormat": "iso"}
        return self._get_json(f"/sports/{sport_key}/scores", params)

    def poll_once(self, poll_interval_minutes: float | None = None) -> dict[str, Any]:
        """
        Execute one quota-safe, deduplicated poll cycle:
        1. Call FREE /events first for each sport.
        2. Inspect x-requests-remaining: if <= 20, enter QUOTA_SLEEP without calling /odds.
        3. If no pre-game events exist (all live/empty), skip /odds (0 credits used).
        4. Otherwise call /odds and write via deduplicated upsert (UPDATE last_seen_utc or INSERT).
        """
        captured_utc = datetime.now(timezone.utc)
        sport_keys = self.cfg.get("league", {}).get("sport_keys", ["basketball_nba"])
        live_exclude = float(self.cfg.get("polling_tiers_minutes", {}).get("live_exclude", 0))
        effective_interval = float(
            poll_interval_minutes
            if poll_interval_minutes is not None
            else self.last_poll_interval_minutes
        )

        if self.is_quota_low():
            logger.warning(
                "Quota guard active (x-requests-remaining=%s <= %d). Auto-sleeping %d min.",
                self.last_remaining_credits,
                self.min_remaining_credits,
                self.quota_sleep_minutes,
            )
            from src.output.shadow_ledger import record_collector_run

            q_conn = get_connection(self.db_path)
            try:
                record_collector_run(
                    q_conn,
                    run_utc=to_utc_iso(captured_utc),
                    events_found=0,
                    matches_with_odds=0,
                    new_snapshots=0,
                    api_credits_remaining=self.last_remaining_credits,
                    status="SKIP",
                    error_msg="QUOTA_SLEEP",
                )
            finally:
                q_conn.close()
            return {
                "status": "QUOTA_SLEEP",
                "captured_utc": to_utc_iso(captured_utc),
                "matches_upserted": 0,
                "snapshots_inserted": 0,
                "snapshots_updated": 0,
                "live_excluded": 0,
                "next_interval_minutes": self.quota_sleep_minutes,
                "quota": {"remaining": str(self.last_remaining_credits), "used": None},
            }

        total_events_found = 0
        total_matches = 0
        total_inserted = 0
        total_updated = 0
        total_skipped_live = 0
        called_odds_endpoint = False
        last_quota: dict[str, str | None] = {}
        status = "OK"

        conn = get_connection(self.db_path)
        try:
            for sport in sport_keys:
                # Step 1: Free /events pre-flight check
                preflight_events, quota = self.fetch_events(sport)
                last_quota = quota
                total_events_found += len(preflight_events)

                if self.is_quota_low():
                    logger.warning(
                        "x-requests-remaining=%s <= %d after /events pre-flight. "
                        "Skipping /odds and entering QUOTA_SLEEP.",
                        self.last_remaining_credits,
                        self.min_remaining_credits,
                    )
                    status = "QUOTA_SLEEP"
                    break

                pregame_events = [
                    ev
                    for ev in preflight_events
                    if (parse_utc_iso(ev["commence_time"]) - captured_utc).total_seconds() / 60.0 > live_exclude
                ]
                if not pregame_events:
                    logger.info("No upcoming pre-game events for %s; skipping /odds (0 credits spent).", sport)
                    continue

                # Sync upcoming schedule from FREE /events into matches (0 credits) so weekly digest slate stays complete
                for ev in pregame_events:
                    if ev.get("id") and ev.get("commence_time") and ev.get("home_team") and ev.get("away_team"):
                        tip_dt = parse_utc_iso(ev["commence_time"])
                        upsert_match(
                            conn,
                            {
                                "match_id": str(ev["id"]),
                                "league": sport,
                                "season": infer_nba_season(tip_dt),
                                "tipoff_utc": to_utc_iso(tip_dt),
                                "home_team": normalize_nba_team(ev["home_team"]),
                                "away_team": normalize_nba_team(ev["away_team"]),
                                "home_score": None,
                                "away_score": None,
                                "home_win": None,
                            },
                        )
                conn.commit()

                # Plan A Two-Tier Pre-Game Quota Gate (controls monthly burn <= ~412 Credits):
                #   Tier 1 (H2H):            only call /odds if any game has 0 < mtt <= 30m
                #   Tier 2 (Spreads/Totals): attach spreads,totals if any unpolled game has 5m <= mtt <= 25m (once/match)
                league_cfg = self.cfg.get("league", {})
                h2h_gate_max_mtt = float(league_cfg.get("h2h_gate_max_mtt", 30.0))
                st_gate_min_mtt = float(league_cfg.get("st_gate_min_mtt", 5.0))
                st_gate_max_mtt = float(league_cfg.get("st_gate_max_mtt", 25.0))
                st_extra_markets = list(league_cfg.get("st_shadow_markets", ["spreads", "totals"]))

                h2h_eligible = [
                    ev
                    for ev in pregame_events
                    if live_exclude < (parse_utc_iso(ev["commence_time"]) - captured_utc).total_seconds() / 60.0 <= h2h_gate_max_mtt
                ]
                if not h2h_eligible:
                    logger.info(
                        "No %s games within <=%.0fm H2H pre-game gate (next game > %.0fm); skipping /odds (0 credits).",
                        sport,
                        h2h_gate_max_mtt,
                        h2h_gate_max_mtt,
                    )
                    continue

                from src.output.shadow_ledger import get_kv_state, set_kv_state

                polled_raw = get_kv_state(conn, "st_polled_match_ids")
                st_polled_list: list[str] = json.loads(polled_raw) if polled_raw else []
                st_polled_set = set(st_polled_list)

                st_new_ids = [
                    str(ev["id"])
                    for ev in pregame_events
                    if st_gate_min_mtt <= (parse_utc_iso(ev["commence_time"]) - captured_utc).total_seconds() / 60.0 <= st_gate_max_mtt
                    and str(ev["id"]) not in st_polled_set
                ]

                base_markets = list(league_cfg.get("markets", ["h2h"]))
                req_markets = list(base_markets)
                attach_st = bool(st_new_ids and st_extra_markets)
                if attach_st:
                    for em in st_extra_markets:
                        if em not in req_markets:
                            req_markets.append(em)

                # Step 2: Paid /odds call (<=10 bookmakers, no regions)
                called_odds_endpoint = True
                if attach_st:
                    events, quota = self.fetch_odds(sport, markets_override=req_markets)
                else:
                    events, quota = self.fetch_odds(sport)
                last_quota = quota

                matches_rows, snap_rows, skipped_live = parse_odds_api_events(
                    events,
                    captured_utc,
                    self.cfg,
                    sport_key=sport,
                    allowed_markets_override=req_markets,
                )
                for m in matches_rows:
                    upsert_match(conn, m)

                dedup_res = upsert_odds_snapshots_dedup(
                    conn,
                    snap_rows,
                    self._latest_cache,
                    poll_interval_minutes=effective_interval,
                    gap_multiplier=self.dedup_gap_multiplier,
                )
                if attach_st:
                    st_polled_list.extend(st_new_ids)
                    # Keep bounded history of last 500 polled match_ids
                    set_kv_state(conn, "st_polled_match_ids", json.dumps(st_polled_list[-500:]))
                conn.commit()

                total_matches += len(matches_rows)
                total_inserted += dedup_res["inserted"]
                total_updated += dedup_res["updated"]
                total_skipped_live += skipped_live + dedup_res["dropped_live"]

                if self.is_quota_low():
                    status = "QUOTA_SLEEP"
                    break

            if status == "QUOTA_SLEEP":
                next_interval_min = self.quota_sleep_minutes
            else:
                upcoming = get_upcoming_matches(conn, to_utc_iso(captured_utc))
                next_interval_min = determine_polling_interval_minutes(
                    [m["tipoff_utc"] for m in upcoming], captured_utc, self.cfg
                )
                self.last_poll_interval_minutes = float(next_interval_min)

            from src.output.shadow_ledger import record_collector_run, set_kv_state

            if self.last_remaining_credits is not None:
                set_kv_state(conn, "last_odds_api_remaining", str(self.last_remaining_credits))

            run_log_status = "OK" if called_odds_endpoint else "SKIP"
            record_collector_run(
                conn,
                run_utc=to_utc_iso(captured_utc),
                events_found=total_events_found,
                matches_with_odds=total_matches,
                new_snapshots=total_inserted,
                api_credits_remaining=self.last_remaining_credits,
                status=run_log_status,
                error_msg="QUOTA_SLEEP" if status == "QUOTA_SLEEP" else None,
            )
        except Exception as exc:
            from src.output.shadow_ledger import record_collector_run

            try:
                record_collector_run(
                    conn,
                    run_utc=to_utc_iso(captured_utc),
                    events_found=total_events_found,
                    matches_with_odds=total_matches,
                    new_snapshots=total_inserted,
                    api_credits_remaining=self.last_remaining_credits,
                    status="ERROR",
                    error_msg=str(exc),
                )
            except Exception:
                pass
            raise
        finally:
            conn.close()

        summary = {
            "status": status,
            "captured_utc": to_utc_iso(captured_utc),
            "matches_upserted": total_matches,
            "snapshots_inserted": total_inserted,
            "snapshots_updated": total_updated,
            "live_excluded": total_skipped_live,
            "next_interval_minutes": next_interval_min,
            "quota": last_quota,
        }
        logger.info("Poll complete: %s", summary)
        return summary

    def backfill_scores(self, days_from: int = 3) -> int:
        """Fetch recent completed games and backfill scores + home_win in SQLite."""
        if self.is_quota_low():
            logger.warning("Quota low (%s <= %d); skipping score backfill.", self.last_remaining_credits, self.min_remaining_credits)
            return 0
        sport_keys = self.cfg.get("league", {}).get("sport_keys", ["basketball_nba"])
        total_updated = 0
        conn = get_connection(self.db_path)
        try:
            for sport in sport_keys:
                events, _ = self.fetch_scores(sport, days_from=days_from)
                total_updated += backfill_completed_scores(conn, events)
        finally:
            conn.close()
        logger.info("Backfilled final scores for %d matches.", total_updated)
        return total_updated
