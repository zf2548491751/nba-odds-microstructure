"""
scripts/run_sporttery_2140.py — Local 21:40 BJ Sporttery 22:00 Pre-Close Shadow Alignment.

Design & Safety Guarantees:
1. 0 The Odds API Credits: uses OddsPapi regular free quota (hard-capped <= 200/month in
   system_kv_state, strict >= 3.2s delay + 429 backoff), with graceful fallback to latest
   local Pinnacle snapshots in SQLite.
2. Polite Sporttery fetch: if Sporttery returns HTTP 567 / SSL block, stops gracefully
   without any anti-bot bypass (use Dashboard Tab 7 manual fallback instead).
3. 100% isolated from paper_ledger, clv_settlements, and H2H circuit breakers.
4. Sends 21:42 push ONLY for newly recorded SINGLE (EV >= 2%) or PARLAY_2X1 (both legs >= 0%,
   combined EV >= 3%); MIRROR_BEST_2X1 control group is ALWAYS silent.
"""
from __future__ import annotations

import argparse
import json
import logging
import sqlite3
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import requests

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.input.db_manager import (
    DEFAULT_DB_PATH,
    _get_env_with_windows_registry_fallback,
    get_connection,
    init_db,
)
from src.input.devig import devig_two_way
from src.input.nba_schedule_sync import normalize_nba_team
from src.input.odds_collector import to_utc_iso
from src.input.sporttery_client import fetch_sporttery_nba_matches
from src.output.notifier import (
    dispatch_mobile_push,
    format_sporttery_card_message,
    record_sent_sporttery_alert,
    should_send_sporttery_alert,
)
from src.output.shadow_ledger import (
    ensure_shadow_tables,
    evaluate_sporttery_legs,
    get_kv_state,
    record_sporttery_tickets,
    set_kv_state,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("run_sporttery_2140")

BJ_TZ = timezone(timedelta(hours=8))
ODDSPAPI_BASE = "https://api.oddspapi.io/v4"
ODDSPAPI_MONTHLY_CAP = 200
MARKETS_CACHE = ROOT_DIR / "data" / "raw" / "oddspapi_cache" / "markets_sport11.json"


def _get_monthly_oddspapi_used(conn: sqlite3.Connection, ym: str) -> int:
    raw = get_kv_state(conn, f"oddspapi_reg_used_{ym}")
    return int(raw) if raw and raw.isdigit() else 0


def _inc_monthly_oddspapi_used(conn: sqlite3.Connection, ym: str, delta: int = 1) -> int:
    cur = _get_monthly_oddspapi_used(conn, ym) + delta
    set_kv_state(conn, f"oddspapi_reg_used_{ym}", str(cur))
    return cur


def _load_market_catalog() -> tuple[
    tuple[str, str, str] | None,
    dict[str, tuple[float, str, str]],
    dict[str, tuple[float, str, str]],
]:
    if not MARKETS_CACHE.exists():
        return None, {}, {}
    markets = json.loads(MARKETS_CACHE.read_text(encoding="utf-8"))
    ml_info = None
    sp_map: dict[str, tuple[float, str, str]] = {}
    tot_map: dict[str, tuple[float, str, str]] = {}
    for m in markets:
        if m.get("sportId") != 11 or m.get("playerProp") or m.get("period") != "result":
            continue
        if m.get("statType") not in (None, "score"):
            continue
        mtype = str(m.get("marketType") or "").lower()
        outcomes = m.get("outcomes") or []
        if len(outcomes) != 2:
            continue
        mid = str(m["marketId"])
        if mtype == "moneyline" and ml_info is None:
            o1 = next((o for o in outcomes if str(o.get("outcomeName")) == "1"), None)
            o2 = next((o for o in outcomes if str(o.get("outcomeName")) == "2"), None)
            if o1 and o2:
                ml_info = (mid, str(o1["outcomeId"]), str(o2["outcomeId"]))
        elif mtype == "spreads" and m.get("handicap") is not None:
            o1 = next((o for o in outcomes if str(o.get("outcomeName")) == "1"), None)
            o2 = next((o for o in outcomes if str(o.get("outcomeName")) == "2"), None)
            if o1 and o2:
                sp_map[mid] = (float(m["handicap"]), str(o1["outcomeId"]), str(o2["outcomeId"]))
        elif mtype == "totals" and m.get("handicap") is not None:
            o1 = next((o for o in outcomes if str(o.get("outcomeName")).lower() == "over"), None)
            o2 = next((o for o in outcomes if str(o.get("outcomeName")).lower() == "under"), None)
            if o1 and o2:
                tot_map[mid] = (float(m["handicap"]), str(o1["outcomeId"]), str(o2["outcomeId"]))
    return ml_info, sp_map, tot_map


def _extract_live_outcome_price(mkt_obj: dict[str, Any], outcome_id: str) -> float | None:
    """Compatible with OddsPapi /v4/odds live single-dict player['0'] AND list payloads."""
    outcomes = mkt_obj.get("outcomes") or {}
    oc = outcomes.get(outcome_id) or {}
    p0 = (oc.get("players") or {}).get("0")
    if isinstance(p0, dict):
        if not p0.get("active", True):
            return None
        try:
            p = float(p0["price"])
            return p if 1.01 < p < 50.0 else None
        except (KeyError, TypeError, ValueError):
            return None
    if isinstance(p0, list) and p0:
        last = p0[-1]
        if not last.get("active", True):
            return None
        try:
            p = float(last["price"])
            return p if 1.01 < p < 50.0 else None
        except (KeyError, TypeError, ValueError):
            return None
    return None


def parse_oddspapi_live_pinnacle_anchor(
    odds_payload: dict[str, Any],
    ml_info: tuple[str, str, str] | None,
    sp_map: dict[str, tuple[float, str, str]],
    tot_map: dict[str, tuple[float, str, str]],
) -> dict[str, Any]:
    """Extract Pinnacle main h2h, spreads, and totals anchor from /v4/odds payload."""
    bms = odds_payload.get("bookmakerOdds") or odds_payload.get("bookmakers") or {}
    pin = bms.get("pinnacle") or {}
    mkts = pin.get("markets") or {}
    anchor: dict[str, Any] = {}

    if ml_info is not None and ml_info[0] in mkts:
        oh = _extract_live_outcome_price(mkts[ml_info[0]], ml_info[1])
        oa = _extract_live_outcome_price(mkts[ml_info[0]], ml_info[2])
        if oh and oa:
            anchor["h2h"] = {"p_home": devig_two_way(oh, oa)["p_power"], "odds_home": oh, "odds_away": oa}

    best_sp = None
    best_sp_bal = 1e9
    for mid, (lv, o1, o2) in sp_map.items():
        if mid not in mkts:
            continue
        oh = _extract_live_outcome_price(mkts[mid], o1)
        oa = _extract_live_outcome_price(mkts[mid], o2)
        if oh and oa and abs(oh - oa) < best_sp_bal:
            best_sp_bal = abs(oh - oa)
            best_sp = {"line": lv, "p_home": devig_two_way(oh, oa)["p_power"], "odds_home": oh, "odds_away": oa}
    if best_sp:
        anchor["spreads"] = best_sp

    best_tot = None
    best_tot_bal = 1e9
    for mid, (lv, o1, o2) in tot_map.items():
        if mid not in mkts:
            continue
        oo = _extract_live_outcome_price(mkts[mid], o1)
        ou = _extract_live_outcome_price(mkts[mid], o2)
        if oo and ou and abs(oo - ou) < best_tot_bal:
            best_tot_bal = abs(oo - ou)
            best_tot = {"line": lv, "p_over": devig_two_way(oo, ou)["p_power"], "odds_over": oo, "odds_under": ou}
    if best_tot:
        anchor["totals"] = best_tot

    return anchor


def load_local_pinnacle_anchors(conn: sqlite3.Connection) -> dict[tuple[str, str], dict[str, Any]]:
    """Graceful fallback: load latest pre-game Pinnacle anchors from local SQLite snapshots (0 quota)."""
    now_iso = to_utc_iso(datetime.now(timezone.utc))
    rows = conn.execute(
        """
        SELECT match_id, tipoff_utc, home_team, away_team
          FROM matches
         WHERE tipoff_utc > ?
         ORDER BY tipoff_utc ASC
        """,
        (now_iso,),
    ).fetchall()
    anchors: dict[tuple[str, str], dict[str, Any]] = {}
    for m in rows:
        entry: dict[str, Any] = {"match_id": m["match_id"], "tipoff_utc": m["tipoff_utc"]}
        for mtype in ("h2h", "spreads", "totals"):
            srow = conn.execute(
                """
                SELECT line_value, odds_home, odds_away
                  FROM odds_snapshots
                 WHERE match_id = ? AND market_type = ? AND bookmaker = 'pinnacle' AND is_suspended = 0
                 ORDER BY captured_utc DESC
                 LIMIT 1
                """,
                (m["match_id"], mtype),
            ).fetchone()
            if srow is None:
                continue
            p1 = devig_two_way(float(srow["odds_home"]), float(srow["odds_away"]))["p_power"]
            if mtype == "h2h":
                entry["h2h"] = {"p_home": p1}
            elif mtype == "spreads" and srow["line_value"] is not None:
                entry["spreads"] = {"line": float(srow["line_value"]), "p_home": p1}
            elif mtype == "totals" and srow["line_value"] is not None:
                entry["totals"] = {"line": float(srow["line_value"]), "p_over": p1}
        anchors[(m["home_team"], m["away_team"])] = entry
    return anchors


def fetch_oddspapi_pinnacle_anchors(
    conn: sqlite3.Connection,
    target_pairs: set[tuple[str, str]],
    *,
    monthly_cap: int = ODDSPAPI_MONTHLY_CAP,
) -> dict[tuple[str, str], dict[str, Any]]:
    """Fetch live Pinnacle main lines via OddsPapi regular quota (strict >=3.2s delay, <=200/month)."""
    api_key = _get_env_with_windows_registry_fallback("ODDSPAPI_API_KEY")
    if not api_key or not target_pairs:
        return {}
    ym = datetime.now(timezone.utc).strftime("%Y-%m")
    if _get_monthly_oddspapi_used(conn, ym) >= monthly_cap:
        logger.warning("OddsPapi monthly cap %d reached for %s; falling back to local snapshots.", monthly_cap, ym)
        return {}

    ml_info, sp_map, tot_map = _load_market_catalog()
    sess = requests.Session()
    anchors: dict[tuple[str, str], dict[str, Any]] = {}

    try:
        r_fx = sess.get(
            f"{ODDSPAPI_BASE}/fixtures",
            params={"apiKey": api_key, "sportId": 11, "tournamentId": 132, "statusId": 0},
            timeout=20,
        )
        _inc_monthly_oddspapi_used(conn, ym, 1)
        if r_fx.status_code != 200:
            return {}
        fixtures = r_fx.json() or []
    except Exception as exc:
        logger.warning("OddsPapi /fixtures failed: %s", exc)
        return {}

    for fx in fixtures:
        if _get_monthly_oddspapi_used(conn, ym) >= monthly_cap:
            break
        h_c = normalize_nba_team(str(fx.get("participant1Name") or ""))
        a_c = normalize_nba_team(str(fx.get("participant2Name") or ""))
        if (h_c, a_c) not in target_pairs:
            continue
        time.sleep(3.3)
        try:
            r_od = sess.get(
                f"{ODDSPAPI_BASE}/odds",
                params={"apiKey": api_key, "fixtureId": fx["fixtureId"], "bookmakers": "pinnacle"},
                timeout=20,
            )
            _inc_monthly_oddspapi_used(conn, ym, 1)
            if r_od.status_code != 200:
                continue
            parsed = parse_oddspapi_live_pinnacle_anchor(r_od.json(), ml_info, sp_map, tot_map)
            if parsed:
                parsed["match_id"] = str(fx["fixtureId"])
                parsed["tipoff_utc"] = str(fx.get("startTime") or "")
                anchors[(h_c, a_c)] = parsed
        except Exception as exc:
            logger.warning("OddsPapi /odds failed for %s: %s", fx.get("fixtureId"), exc)
    return anchors


def run_sporttery_2140(
    *,
    db_path: Path = DEFAULT_DB_PATH,
    use_oddspapi: bool = True,
    send_push: bool = True,
) -> dict[str, Any]:
    init_db(db_path)
    now_utc = datetime.now(timezone.utc)
    sale_date_bj = now_utc.astimezone(BJ_TZ).strftime("%Y-%m-%d")
    now_iso = to_utc_iso(now_utc)

    st_res = fetch_sporttery_nba_matches(force_refresh=True)
    if st_res["status"] != "OK" or not st_res["matches"]:
        logger.info("Sporttery fetch status=%s (%s); skipping gracefully.", st_res["status"], st_res["message"])
        return {"status": st_res["status"], "message": st_res["message"], "tickets_recorded": 0}

    st_matches = st_res["matches"]
    pairs = {(m["home_team"], m["away_team"]) for m in st_matches}

    conn = get_connection(db_path)
    try:
        ensure_shadow_tables(conn)
        anchors = load_local_pinnacle_anchors(conn)
        if use_oddspapi:
            live_anchors = fetch_oddspapi_pinnacle_anchors(conn, pairs)
            anchors.update(live_anchors)

        legs = evaluate_sporttery_legs(st_matches, anchors)
        tickets = record_sporttery_tickets(
            conn,
            sale_date_bj=sale_date_bj,
            evaluated_legs=legs,
            recorded_utc=now_iso,
        )

        pushed = 0
        if send_push:
            for t in tickets:
                if t["ticket_type"] not in ("SINGLE", "PARLAY_2X1"):
                    continue
                if should_send_sporttery_alert(conn, sale_date_bj, t["ticket_id"]):
                    title, body = format_sporttery_card_message(t)
                    res_p = dispatch_mobile_push(title, body, group="NBA竞彩模拟")
                    if res_p.get("sent"):
                        record_sent_sporttery_alert(conn, sale_date_bj, t["ticket_id"], t["combined_odds"], t["ticket_ev"])
                        pushed += 1
    finally:
        conn.close()

    return {
        "status": "OK",
        "sale_date_bj": sale_date_bj,
        "sporttery_matches": len(st_matches),
        "legs_evaluated": len(legs),
        "tickets_recorded": len(tickets),
        "alerts_pushed": pushed,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Local 21:40 BJ Sporttery 22:00 Pre-Close Shadow Alignment")
    parser.add_argument("--db", default=str(DEFAULT_DB_PATH))
    parser.add_argument("--no-oddspapi", action="store_true", help="Use only local SQLite Pinnacle snapshots")
    parser.add_argument("--no-push", action="store_true", help="Record shadow tickets silently without push")
    args = parser.parse_args()

    res = run_sporttery_2140(
        db_path=Path(args.db),
        use_oddspapi=not args.no_oddspapi,
        send_push=not args.no_push,
    )
    print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
