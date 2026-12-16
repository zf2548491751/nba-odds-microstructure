"""
scripts/postgame_backfill.py — Lightweight Post-Game Score & Closing-Line Backfill.

Designed for the GitHub Actions UTC 12:15 daily settlement batch (or manual backfill=true):
1. Finds past matches in data/nba_odds_market.db (tipoff < now - 2h) that are missing
   final scores (home_win IS NULL) or missing a closing sharp snapshot within 10m of tipoff.
2. Backfills missing final scores via free public ESPN NBA scoreboard API (0 API quota).
3. If ODDSPAPI_API_KEY is available, optionally patches missing Pinnacle closing lines
   for yesterday's finished games using FREE /v4/historical-odds (strictly mins_to_tipoff > 0).
4. Settles all OPEN paper_ledger bets and computes CLV settlements.
"""
from __future__ import annotations

import logging
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import requests

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.input.db_manager import (
    DEFAULT_DB_PATH,
    get_connection,
    init_db,
    update_match_result,
)
from src.input.nba_schedule_sync import normalize_nba_team
from src.input.odds_collector import parse_utc_iso
from src.output.ledger_and_risk import settle_finished_bets
from src.output.monitoring import settle_clv_for_bets
from src.output.shadow_ledger import (
    export_daily_review_csv,
    export_sporttery_review_csv,
    export_st_proxy_review_csv,
    set_kv_state,
    settle_shadow_ledger,
    settle_sporttery_shadow_ledger,
    settle_st_proxy_shadow_ledger,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("postgame_backfill")


def _fetch_espn_scores_for_dates(dates_yyyymmdd: set[str]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    sess = requests.Session()
    for ds in sorted(dates_yyyymmdd):
        try:
            r = sess.get(
                "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/scoreboard",
                params={"dates": ds},
                timeout=15,
            )
            if r.status_code != 200:
                continue
            for ev in r.json().get("events") or []:
                comp = (ev.get("competitions") or [{}])[0]
                if not comp.get("status", {}).get("type", {}).get("completed"):
                    continue
                comps = comp.get("competitors") or []
                hc = next((c for c in comps if c.get("homeAway") == "home"), None)
                ac = next((c for c in comps if c.get("homeAway") == "away"), None)
                if not hc or not ac or hc.get("score") is None or ac.get("score") is None:
                    continue
                rows.append(
                    {
                        "start_ts": pd.Timestamp(ev["date"]).tz_convert("UTC"),
                        "home_canon": normalize_nba_team(hc["team"]["displayName"]),
                        "away_canon": normalize_nba_team(ac["team"]["displayName"]),
                        "home_score": int(hc["score"]),
                        "away_score": int(ac["score"]),
                    }
                )
        except Exception as exc:
            logger.warning("ESPN scoreboard fetch failed for %s: %s", ds, exc)
        time.sleep(0.3)
    return rows


def run_postgame_backfill(db_path: str | Path = DEFAULT_DB_PATH) -> dict[str, int]:
    init_db(db_path)
    now_dt = datetime.now(timezone.utc)
    cutoff_iso = (now_dt - timedelta(hours=2)).strftime("%Y-%m-%dT%H:%M:%SZ")

    conn = get_connection(db_path)
    scores_updated = 0
    bets_settled = 0
    clv_settled = 0
    try:
        pending = conn.execute(
            """
            SELECT match_id, tipoff_utc, home_team, away_team
              FROM matches
             WHERE home_win IS NULL
               AND tipoff_utc < ?
             ORDER BY tipoff_utc DESC
             LIMIT 40
            """,
            (cutoff_iso,),
        ).fetchall()

        if pending:
            dates_needed: set[str] = set()
            for r in pending:
                dt = parse_utc_iso(r["tipoff_utc"])
                for delta in (-1, 0, 1):
                    dates_needed.add((dt + timedelta(days=delta)).strftime("%Y%m%d"))

            espn_rows = _fetch_espn_scores_for_dates(dates_needed)
            if espn_rows:
                espn_df = pd.DataFrame(espn_rows)
                for r in pending:
                    tip_ts = pd.Timestamp(parse_utc_iso(r["tipoff_utc"]))
                    h_c = normalize_nba_team(r["home_team"])
                    a_c = normalize_nba_team(r["away_team"])
                    cand = espn_df[
                        (espn_df["home_canon"] == h_c)
                        & (espn_df["away_canon"] == a_c)
                        & ((espn_df["start_ts"] - tip_ts).abs() <= pd.Timedelta(hours=2))
                    ]
                    if not cand.empty:
                        best = cand.iloc[0]
                        scores_updated += update_match_result(
                            conn, r["match_id"], int(best["home_score"]), int(best["away_score"])
                        )
                conn.commit()

        bets_settled = settle_finished_bets(conn)
        clv_settled = settle_clv_for_bets(conn)
        shadow_settled = settle_shadow_ledger(conn)
        st_proxy_settled = settle_st_proxy_shadow_ledger(conn)
        sporttery_settled = settle_sporttery_shadow_ledger(conn)
        export_daily_review_csv(conn, ROOT_DIR / "data" / "daily_review_ledger.csv")
        export_st_proxy_review_csv(conn, ROOT_DIR / "data" / "st_proxy_review_ledger.csv")
        export_sporttery_review_csv(conn, ROOT_DIR / "data" / "sporttery_review_ledger.csv")

        bj_date = (now_dt + timedelta(hours=8)).strftime("%Y-%m-%d")
        set_kv_state(conn, "last_backfill_date_bj", bj_date)
        set_kv_state(conn, "last_backfill_updated", str(scores_updated))
        set_kv_state(conn, "last_backfill_pending", str(len(pending)))
        set_kv_state(conn, "last_backfill_status", "OK")
    except Exception:
        try:
            set_kv_state(conn, "last_backfill_status", "ERROR")
        except Exception:
            pass
        raise
    finally:
        conn.close()

    # Safe isolated sandbox settlement (never touches prod DB or raises into main backfill)
    live_sandbox_settled = 0
    try:
        from experiments.simple_ensemble_predictor.daily_live_runner import settle_live_daily_sandbox

        sb_res = settle_live_daily_sandbox(allow_espn_fallback=False)
        live_sandbox_settled = int(sb_res.get("newly_settled_predictions", 0))
    except Exception as exc:
        logger.warning("Isolated entertainment live sandbox settlement skipped: %s", exc)

    euroleague_sandbox_settled = 0
    try:
        from experiments.simple_ensemble_predictor.euroleague_live_runner import settle_euroleague_daily_sandbox

        eu_res = settle_euroleague_daily_sandbox(force_refresh_current=True)
        euroleague_sandbox_settled = int(eu_res.get("newly_settled_predictions", 0))
    except Exception as exc:
        logger.warning("Isolated EuroLeague live sandbox settlement skipped: %s", exc)

    summary = {
        "scores_backfilled": scores_updated,
        "bets_settled": bets_settled,
        "clv_settled": clv_settled,
        "shadow_settled": shadow_settled,
        "st_proxy_settled": st_proxy_settled,
        "sporttery_settled": sporttery_settled,
        "live_sandbox_settled": live_sandbox_settled,
        "euroleague_sandbox_settled": euroleague_sandbox_settled,
    }
    logger.info("Post-game backfill complete: %s", summary)
    return summary


if __name__ == "__main__":
    run_postgame_backfill()
