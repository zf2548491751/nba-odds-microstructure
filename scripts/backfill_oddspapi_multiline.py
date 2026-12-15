"""
scripts/backfill_oddspapi_multiline.py — Zero-Leakage Multi-Line Spreads & Totals Backfill.

Strict Scientific & Safety Guarantees:
1. Physical DB Isolation:
   - Writes EXCLUSIVELY to isolated target DB (default: data/oddspapi_nba_multiline_history.db).
   - Hard-refuses to write to live DB (data/nba_odds_market.db) OR original H2H history DB
     (data/oddspapi_nba_history.db).
2. Zero Regular API Quota:
   - Reads already-settled NBA matches (with 100% complete home_score / away_score)
     read-only from data/oddspapi_nba_history.db and cached market metadata from
     data/raw/oddspapi_cache/.
   - Calls ONLY the FREE GET /v4/historical-odds endpoint (max_regular_quota=0), enforcing
     >= 3.2s inter-request delay and HTTP 429 exponential backoff.
3. Zero-Leakage Multi-Line Extraction & Pure-Causal Pruning:
   - Never selects lines using closing odds or total tick counts.
   - First pairs the full pre-game two-way tick sequence of each line to compute each quote's
     true last_seen_utc (so quotes that move out of range or get overwritten terminate accurately).
   - Then applies two pure-causal filters BEFORE constructing DB rows:
     (a) Single-tick odds filter: both sides must satisfy min_odds <= odds <= max_odds
         (default [1.50, 2.80]), keeping main lines & nearby balanced alt lines.
     (b) Pre-game window filter: keeps quotes whose active lifespan [captured_utc, last_seen_utc]
         overlaps the pre-game window [tipoff - max_mins_to_tipoff, tipoff) (default 720m / 12h),
         i.e. last_seen_utc >= tipoff - 12h. Quotes opened before T-12h that stay active into the
         12h window are strictly preserved.
"""
from __future__ import annotations

import argparse
import json
import logging
import math
import sqlite3
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from scripts.backfill_oddspapi_history import (
    BOOKMAKER_BATCHES,
    CACHE_DIR,
    DEFAULT_HISTORY_DB,
    SHARP_SLUGS,
    RateLimitedOddsPapiClient,
    load_or_fetch_bookmakers,
)
from src.input.db_manager import (
    DEFAULT_DB_PATH,
    _get_env_with_windows_registry_fallback,
    get_connection,
    init_db,
    insert_odds_snapshots,
    upsert_match,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("backfill_oddspapi_multiline")

DEFAULT_MULTILINE_DB = ROOT_DIR / "data" / "oddspapi_nba_multiline_history.db"
_ONE_SEC = timedelta(seconds=1)


def _fast_parse_utc(ts_str: str) -> datetime:
    if ts_str.endswith("Z"):
        dt = datetime.fromisoformat(ts_str[:-1] + "+00:00")
    else:
        dt = datetime.fromisoformat(ts_str)
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _fast_to_utc_iso(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def load_nba_spreads_totals_markets() -> tuple[
    tuple[str, str, str] | None,
    dict[str, tuple[float, str, str]],
    dict[str, tuple[float, str, str]],
]:
    """Load NBA full-game moneyline, spreads, and totals market maps from local cache (0 quota)."""
    cache_file = CACHE_DIR / "markets_sport11.json"
    if not cache_file.exists():
        raise FileNotFoundError(
            f"Missing cached OddsPapi market catalog: {cache_file}. "
            "Run backfill_oddspapi_history.py metadata cache first."
        )
    markets = json.loads(cache_file.read_text(encoding="utf-8"))

    ml_info: tuple[str, str, str] | None = None
    spread_map: dict[str, tuple[float, str, str]] = {}
    total_map: dict[str, tuple[float, str, str]] = {}

    for m in markets:
        if m.get("sportId") != 11 or m.get("playerProp") or m.get("period") != "result":
            continue
        if m.get("statType") not in (None, "score"):
            continue
        mtype = str(m.get("marketType") or "").lower()
        outcomes = m.get("outcomes") or []
        if len(outcomes) != 2:
            continue

        mid_str = str(m["marketId"])
        if mtype == "moneyline" and ml_info is None:
            o_home = next((o for o in outcomes if str(o.get("outcomeName")) == "1"), None)
            o_away = next((o for o in outcomes if str(o.get("outcomeName")) == "2"), None)
            if o_home and o_away:
                ml_info = (mid_str, str(o_home["outcomeId"]), str(o_away["outcomeId"]))
        elif mtype == "spreads" and m.get("handicap") is not None:
            o_home = next((o for o in outcomes if str(o.get("outcomeName")) == "1"), None)
            o_away = next((o for o in outcomes if str(o.get("outcomeName")) == "2"), None)
            if o_home and o_away:
                spread_map[mid_str] = (
                    float(m["handicap"]),
                    str(o_home["outcomeId"]),
                    str(o_away["outcomeId"]),
                )
        elif mtype == "totals" and m.get("handicap") is not None:
            o_over = next((o for o in outcomes if str(o.get("outcomeName")).lower() == "over"), None)
            o_under = next((o for o in outcomes if str(o.get("outcomeName")).lower() == "under"), None)
            if o_over and o_under:
                total_map[mid_str] = (
                    float(m["handicap"]),
                    str(o_over["outcomeId"]),
                    str(o_under["outcomeId"]),
                )

    if not spread_map or not total_map:
        raise RuntimeError(
            f"Incomplete NBA market map in {cache_file}: spreads={len(spread_map)}, totals={len(total_map)}"
        )
    return ml_info, spread_map, total_map


def load_settled_matches_readonly(source_db: Path, limit: int = 0) -> list[dict[str, Any]]:
    """Read already-settled NBA matches (with exact final scores) read-only from source_db."""
    if not source_db.exists():
        raise FileNotFoundError(f"Source history DB not found: {source_db}")
    conn = sqlite3.connect(f"file:{source_db.resolve()}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    try:
        sql = """
            SELECT match_id, league, season, tipoff_utc, home_team, away_team,
                   home_score, away_score, home_win
              FROM matches
             WHERE home_score IS NOT NULL AND away_score IS NOT NULL AND home_win IS NOT NULL
             ORDER BY tipoff_utc DESC, match_id DESC
        """
        if limit > 0:
            sql += f" LIMIT {int(limit)}"
        rows = conn.execute(sql).fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()


def _parse_outcome_ticks_fast(
    market_obj: dict[str, Any],
    outcome_id: str,
    tip_dt: datetime,
) -> list[tuple[datetime, float, bool]]:
    outcomes = market_obj.get("outcomes")
    if not outcomes:
        return []
    oc = outcomes.get(outcome_id)
    if not oc:
        return []
    players = oc.get("players")
    if not players:
        return []
    raw_ticks = players.get("0")
    if not raw_ticks:
        return []

    ticks: list[tuple[datetime, float, bool]] = []
    for t in raw_ticks:
        ts_str = t.get("createdAt")
        price = t.get("price")
        if not ts_str or price is None:
            continue
        try:
            p = float(price)
            if not (1.01 < p < 50.0):
                continue
            dt = _fast_parse_utc(ts_str)
        except (ValueError, TypeError):
            continue
        if dt >= tip_dt:
            continue
        ticks.append((dt, p, bool(t.get("active", True))))
    if len(ticks) > 1:
        ticks.sort(key=lambda x: x[0])
    return ticks


def _pair_and_prune_two_way_ticks(
    home_ticks: list[tuple[datetime, float, bool]],
    away_ticks: list[tuple[datetime, float, bool]],
    match_id: str,
    tip_dt: datetime,
    bookmaker: str,
    book_tier: str,
    market_type: str,
    line_value: float | None,
    *,
    min_odds: float | None,
    max_odds: float | None,
    window_start_dt: datetime | None,
) -> list[dict[str, Any]]:
    """
    Pair full two-way tick streams first to compute exact last_seen_utc, then apply
    pure-causal per-tick odds & pre-game window filtering BEFORE assembling snapshot dicts.
    """
    if not home_ticks or not away_ticks:
        return []

    # Fast timestamp merge
    raw_ts = sorted({t[0] for t in home_ticks} | {t[0] for t in away_ticks})
    merged_ts: list[datetime] = []
    for ts in raw_ts:
        if merged_ts and (ts - merged_ts[-1]).total_seconds() <= 2.0:
            merged_ts[-1] = ts
        else:
            merged_ts.append(ts)

    hi = 0
    ai = 0
    n_h = len(home_ticks)
    n_a = len(away_ticks)
    cur_h: tuple[datetime, float, bool] | None = None
    cur_a: tuple[datetime, float, bool] | None = None
    states: list[tuple[datetime, float, float, int]] = []

    for ts in merged_ts:
        while hi < n_h and home_ticks[hi][0] <= ts:
            cur_h = home_ticks[hi]
            hi += 1
        while ai < n_a and away_ticks[ai][0] <= ts:
            cur_a = away_ticks[ai]
            ai += 1
        if cur_h is None or cur_a is None:
            continue
        oh = cur_h[1]
        oa = cur_a[1]
        is_susp = 0 if (cur_h[2] and cur_a[2]) else 1
        if states:
            _, p_oh, p_oa, p_susp = states[-1]
            if math.isclose(p_oh, oh, abs_tol=1e-6) and math.isclose(p_oa, oa, abs_tol=1e-6) and p_susp == is_susp:
                continue
        states.append((ts, oh, oa, is_susp))

    if not states:
        return []

    snaps: list[dict[str, Any]] = []
    n_s = len(states)
    tip_minus_1s = tip_dt - _ONE_SEC

    for idx, (ts, oh, oa, is_susp) in enumerate(states):
        mtt = (tip_dt - ts).total_seconds() / 60.0
        if mtt <= 0.0:
            continue
        # Compute true last_seen_utc BEFORE any pruning
        if idx + 1 < n_s:
            nxt_minus_1s = states[idx + 1][0] - _ONE_SEC
            ls_dt = ts if ts > nxt_minus_1s else nxt_minus_1s
        else:
            ls_dt = ts if ts > tip_minus_1s else tip_minus_1s
        if ls_dt > tip_minus_1s:
            ls_dt = tip_minus_1s

        # Pure-causal Filter 1: pre-game window overlap (keeps quotes opened earlier that stay active into window)
        if window_start_dt is not None and ls_dt < window_start_dt:
            continue

        # Pure-causal Filter 2: single-tick odds range (both sides)
        if min_odds is not None and max_odds is not None:
            if not (min_odds <= oh <= max_odds and min_odds <= oa <= max_odds):
                continue

        snaps.append(
            {
                "match_id": match_id,
                "captured_utc": _fast_to_utc_iso(ts),
                "last_seen_utc": _fast_to_utc_iso(ls_dt),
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


def _extract_multiline_snapshots(
    hist_payload: dict[str, Any],
    match_id: str,
    tip_dt: datetime,
    spread_map: dict[str, tuple[float, str, str]],
    total_map: dict[str, tuple[float, str, str]],
    *,
    min_odds: float = 1.50,
    max_odds: float = 2.80,
    max_mins_to_tipoff: float = 720.0,
    ml_info: tuple[str, str, str] | None = None,
    include_h2h: bool = False,
) -> list[dict[str, Any]]:
    bookmakers_dict = hist_payload.get("bookmakers") or {}
    all_snaps: list[dict[str, Any]] = []
    window_start_dt = (
        tip_dt - timedelta(minutes=float(max_mins_to_tipoff))
        if max_mins_to_tipoff > 0
        else None
    )

    for bm_slug, bm_obj in bookmakers_dict.items():
        bm = str(bm_slug).strip().lower()
        tier = "sharp" if bm in SHARP_SLUGS else "soft"
        mkts = bm_obj.get("markets") or {}
        if not mkts:
            continue

        if include_h2h and ml_info is not None:
            ml_mid, ml_oh_id, ml_oa_id = ml_info
            if ml_mid in mkts:
                ht = _parse_outcome_ticks_fast(mkts[ml_mid], ml_oh_id, tip_dt)
                at = _parse_outcome_ticks_fast(mkts[ml_mid], ml_oa_id, tip_dt)
                if ht and at:
                    all_snaps.extend(
                        _pair_and_prune_two_way_ticks(
                            ht,
                            at,
                            match_id,
                            tip_dt,
                            bm,
                            tier,
                            "h2h",
                            None,
                            min_odds=None,
                            max_odds=None,
                            window_start_dt=window_start_dt,
                        )
                    )

        # Iterate only over markets present in payload to avoid unnecessary dict lookups
        for m_id, m_obj in mkts.items():
            sp_info = spread_map.get(m_id)
            if sp_info is not None:
                line_val, oh_id, oa_id = sp_info
                ht = _parse_outcome_ticks_fast(m_obj, oh_id, tip_dt)
                if not ht:
                    continue
                at = _parse_outcome_ticks_fast(m_obj, oa_id, tip_dt)
                if not at:
                    continue
                all_snaps.extend(
                    _pair_and_prune_two_way_ticks(
                        ht,
                        at,
                        match_id,
                        tip_dt,
                        bm,
                        tier,
                        "spreads",
                        line_val,
                        min_odds=min_odds,
                        max_odds=max_odds,
                        window_start_dt=window_start_dt,
                    )
                )
                continue

            tot_info = total_map.get(m_id)
            if tot_info is not None:
                line_val, oh_id, oa_id = tot_info
                ht = _parse_outcome_ticks_fast(m_obj, oh_id, tip_dt)
                if not ht:
                    continue
                at = _parse_outcome_ticks_fast(m_obj, oa_id, tip_dt)
                if not at:
                    continue
                all_snaps.extend(
                    _pair_and_prune_two_way_ticks(
                        ht,
                        at,
                        match_id,
                        tip_dt,
                        bm,
                        tier,
                        "totals",
                        line_val,
                        min_odds=min_odds,
                        max_odds=max_odds,
                        window_start_dt=window_start_dt,
                    )
                )

    return all_snaps


def backfill_multiline_history(
    *,
    db_path: Path = DEFAULT_MULTILINE_DB,
    source_db: Path = DEFAULT_HISTORY_DB,
    limit: int = 10,
    min_delay: float = 3.2,
    min_odds: float = 1.50,
    max_odds: float = 2.80,
    max_mins_to_tipoff: float = 720.0,
    include_h2h: bool = False,
) -> dict[str, Any]:
    resolved_target = db_path.resolve()
    forbidden = {
        Path(DEFAULT_DB_PATH).resolve(),
        Path(DEFAULT_HISTORY_DB).resolve(),
    }
    if resolved_target in forbidden:
        raise ValueError(
            f"Refusing to write multi-line backfill into protected DB: {resolved_target}"
        )

    api_key = _get_env_with_windows_registry_fallback("ODDSPAPI_API_KEY")
    client = RateLimitedOddsPapiClient(
        api_key=api_key,
        min_delay_sec=min_delay,
        max_regular_quota=0,  # Hard lock: 0 regular quota allowed
    )

    init_db(db_path)
    valid_slugs = load_or_fetch_bookmakers(client)
    verified_batches = [[s for s in batch if s in valid_slugs] for batch in BOOKMAKER_BATCHES]
    verified_batches = [b for b in verified_batches if b]
    ml_info, spread_map, total_map = load_nba_spreads_totals_markets()
    logger.info(
        "Loaded cached NBA markets: spreads=%d, totals=%d | odds=[%.2f, %.2f] | window<=%.0fm | batches=%s",
        len(spread_map),
        len(total_map),
        min_odds,
        max_odds,
        max_mins_to_tipoff,
        verified_batches,
    )

    target_matches = load_settled_matches_readonly(source_db, limit=limit)
    conn = get_connection(db_path)
    t_start = time.monotonic()
    processed = 0
    skipped_resume = 0
    skipped_no_snaps = 0
    total_inserted = 0

    try:
        conn.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_snapshots_multiline_lookup
                ON odds_snapshots(match_id, market_type, bookmaker, line_value, captured_utc);
            """
        )
        conn.commit()

        already_done = {
            r[0]
            for r in conn.execute("SELECT DISTINCT match_id FROM odds_snapshots").fetchall()
        }
        to_process_total = sum(1 for m in target_matches if m["match_id"] not in already_done)
        logger.info(
            "Multiline backfill plan: target=%d | already_done=%d | remaining=%d | db=%s",
            len(target_matches),
            len(target_matches) - to_process_total,
            to_process_total,
            db_path,
        )

        for idx, m in enumerate(target_matches, 1):
            fid = str(m["match_id"])
            if fid in already_done:
                skipped_resume += 1
                continue

            tip_dt = _fast_parse_utc(str(m["tipoff_utc"]))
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
                    fx_snaps.extend(
                        _extract_multiline_snapshots(
                            hist,
                            fid,
                            tip_dt,
                            spread_map,
                            total_map,
                            min_odds=min_odds,
                            max_odds=max_odds,
                            max_mins_to_tipoff=max_mins_to_tipoff,
                            ml_info=ml_info,
                            include_h2h=include_h2h,
                        )
                    )
                del hist

            if not fx_snaps:
                skipped_no_snaps += 1
                continue

            upsert_match(conn, m)
            ins, _ = insert_odds_snapshots(conn, fx_snaps)
            conn.commit()

            processed += 1
            total_inserted += ins

            if processed <= 10 or processed % 25 == 0 or processed == to_process_total:
                elapsed_s = time.monotonic() - t_start
                rate = elapsed_s / max(processed, 1)
                rem_matches = max(0, to_process_total - processed - skipped_no_snaps)
                eta_min = (rem_matches * rate) / 60.0
                n_sp = sum(1 for s in fx_snaps if s["market_type"] == "spreads")
                n_tot = sum(1 for s in fx_snaps if s["market_type"] == "totals")
                logger.info(
                    "PROGRESS [%d/%d new | %d total] %s (%s @ %s, %s | spreads=%d, totals=%d, ins=%d) | "
                    "elapsed=%.1fs | ETA=%.1fmin | free_hist=%d | reg_quota=%d",
                    processed,
                    to_process_total,
                    processed + skipped_resume,
                    fid,
                    m["away_team"],
                    m["home_team"],
                    str(m["tipoff_utc"])[:10],
                    n_sp,
                    n_tot,
                    ins,
                    elapsed_s,
                    eta_min,
                    client.free_historical_calls,
                    client.regular_calls,
                )

        conn.execute("PRAGMA wal_checkpoint(TRUNCATE);")
    finally:
        conn.close()

    elapsed_sec = time.monotonic() - t_start
    db_size_mb = db_path.stat().st_size / (1024.0 * 1024.0) if db_path.exists() else 0.0
    return {
        "db_path": str(db_path),
        "target_fixtures": len(target_matches),
        "processed_now": processed,
        "skipped_resume": skipped_resume,
        "skipped_no_snaps": skipped_no_snaps,
        "snapshots_inserted_now": total_inserted,
        "regular_quota_calls_used": client.regular_calls,
        "free_historical_calls_used": client.free_historical_calls,
        "elapsed_seconds": round(elapsed_sec, 2),
        "db_size_mb": round(db_size_mb, 3),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Zero-Leakage Multi-Line Spreads & Totals Backfill from OddsPapi Free Historical Endpoint"
    )
    parser.add_argument("--db", default=str(DEFAULT_MULTILINE_DB), help="Isolated target multi-line SQLite DB")
    parser.add_argument("--source-db", default=str(DEFAULT_HISTORY_DB), help="Read-only source DB for settled matches")
    parser.add_argument("--limit", type=int, default=10, help="Max settled matches to backfill (0=all)")
    parser.add_argument("--min-delay", type=float, default=3.2, help="Min seconds between API requests (>=3.2s)")
    parser.add_argument("--min-odds", type=float, default=1.50, help="Causal single-tick lower odds bound")
    parser.add_argument("--max-odds", type=float, default=2.80, help="Causal single-tick upper odds bound")
    parser.add_argument("--max-mins-to-tipoff", type=float, default=720.0, help="Causal pre-game active window in minutes (default 720m=12h)")
    parser.add_argument("--include-h2h", action="store_true", help="Also store h2h snapshots in target DB")
    args = parser.parse_args()

    res = backfill_multiline_history(
        db_path=Path(args.db),
        source_db=Path(args.source_db),
        limit=args.limit,
        min_delay=args.min_delay,
        min_odds=args.min_odds,
        max_odds=args.max_odds,
        max_mins_to_tipoff=args.max_mins_to_tipoff,
        include_h2h=args.include_h2h,
    )
    print("\nMultiline backfill summary:", json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
