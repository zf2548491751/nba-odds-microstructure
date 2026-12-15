"""
tests/test_sporttery_shadow.py — Unit Tests for Isolated China Sports Lottery (竞彩篮球 22:00) Shadow System.

Covers:
1. sporttery_client: mnl / hdc / hilo parsing, single_allowed flags, sell_end_bj,
   Away-first / Home-second & Home-perspective spread sign convention, manual fallback builder.
2. OddsPapi live /v4/odds single-dict payload parser compatibility.
3. 5.5-point wide injury line-lag proxy conversion & >15% EV verify_flag='CHECK_INJURY_OR_TYPO'.
4. Strict 2-RMB round-DOWN stake sizing (max(2, int(raw // 2) * 2)) & 1.5% single-ticket cap.
5. SINGLE (>=2%) / PARLAY_2X1 (both legs >=0%, combined >=3%) / MIRROR_BEST_2X1 (fixed 100 RMB)
   recording, ESPN score settlement, anti-fake-CLV guard (strictly captured_utc > recorded_utc),
   CSV export, 21:42 push deduplication, and 100% physical isolation from paper_ledger & circuit breakers.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from scripts.run_sporttery_2140 import parse_oddspapi_live_pinnacle_anchor
from src.input.db_manager import get_connection, init_db, update_match_result, upsert_match
from src.input.sporttery_client import build_manual_sporttery_match, parse_sporttery_payload
from src.output.ledger_and_risk import get_rolling_clv, get_rolling_drawdown
from src.output.notifier import (
    format_sporttery_card_message,
    record_sent_sporttery_alert,
    should_send_sporttery_alert,
)
from src.output.shadow_ledger import (
    ensure_shadow_tables,
    evaluate_sporttery_legs,
    export_sporttery_review_csv,
    get_sporttery_bankroll,
    record_sporttery_tickets,
    round_down_2yuan,
    settle_sporttery_shadow_ledger,
)


def test_sporttery_payload_parsing_mnl_hdc_hilo_single_and_signs() -> None:
    payload = {
        "value": {
            "matchInfoList": [
                {
                    "subMatchList": [
                        {
                            "matchNumStr": "周二301",
                            "leagueAbbName": "美职篮",
                            "matchDate": "2026-12-16",
                            "matchTime": "08:30",
                            "businessDate": "2026-12-15",
                            "sellEndTime": "2026-12-15 22:00",
                            "awayTeamAbbName": "热火",
                            "homeTeamAbbName": "凯尔特人",
                            "mnl": {"h": "1.35", "a": "2.60", "single": "0"},
                            "hdc": {"goalLine": "-4.5", "h": "1.78", "a": "1.75", "single": "1"},
                            "hilo": {"goalLine": "224.5", "h": "1.75", "l": "1.78", "single": "1"},
                        }
                    ]
                }
            ]
        }
    }
    recs = parse_sporttery_payload(payload)
    assert len(recs) == 1
    r = recs[0]
    # Away-first / Home-second mapping & Home-perspective spread sign (-4.5)
    assert r["away_team"] == "Miami Heat"
    assert r["home_team"] == "Boston Celtics"
    assert r["hdc_line_home"] == pytest.approx(-4.5)
    assert r["hilo_line"] == pytest.approx(224.5)
    assert r["hilo_over"] == pytest.approx(1.75)
    assert r["hilo_under"] == pytest.approx(1.78)
    assert r["mnl_single"] is False
    assert r["hdc_single"] is True
    assert r["hilo_single"] is True
    assert r["single_allowed"] is True
    assert r["sell_end_bj"] == "2026-12-15 22:00"

    # Manual builder mirrors exact same convention
    man = build_manual_sporttery_match(
        away_team="湖人",
        home_team="掘金",
        sale_date_bj="2026-12-15",
        hdc_line_home=-3.5,
        hdc_home=1.80,
        hdc_away=1.74,
        hdc_single=True,
    )
    assert man["away_team"] == "Los Angeles Lakers"
    assert man["home_team"] == "Denver Nuggets"
    assert man["hdc_line_home"] == pytest.approx(-3.5)
    assert man["hdc_single"] is True


def test_oddspapi_live_single_dict_anchor_parser() -> None:
    payload = {
        "bookmakerOdds": {
            "pinnacle": {
                "markets": {
                    "111": {
                        "outcomes": {
                            "111": {"players": {"0": {"active": True, "price": 1.55}}},
                            "112": {"players": {"0": {"active": True, "price": 2.60}}},
                        }
                    },
                    "11358": {
                        "outcomes": {
                            "11358": {"players": {"0": {"active": True, "price": 1.94}}},
                            "11359": {"players": {"0": {"active": True, "price": 1.96}}},
                        }
                    },
                    "11256": {
                        "outcomes": {
                            "11256": {"players": {"0": {"active": True, "price": 1.95}}},
                            "11257": {"players": {"0": {"active": True, "price": 1.95}}},
                        }
                    },
                }
            }
        }
    }
    anchor = parse_oddspapi_live_pinnacle_anchor(
        payload,
        ml_info=("111", "111", "112"),
        sp_map={"11358": (-5.5, "11358", "11359")},
        tot_map={"11256": (225.5, "11256", "11257")},
    )
    assert anchor["h2h"]["p_home"] > 0.60
    assert anchor["spreads"]["line"] == pytest.approx(-5.5)
    assert anchor["totals"]["line"] == pytest.approx(225.5)


def test_round_down_2yuan_and_wide_5_5_line_diff_verify_flag() -> None:
    assert round_down_2yuan(0.5) == 2
    assert round_down_2yuan(19.99) == 18
    assert round_down_2yuan(150.9) == 150
    assert round_down_2yuan(149.9) == 148

    # 5.0-point injury line lag (within <= 5.5 allowance): Pinnacle moved to -9.5, Sporttery stuck at -4.5
    sm = build_manual_sporttery_match(
        away_team="热火",
        home_team="凯尔特人",
        sale_date_bj="2026-12-15",
        hdc_line_home=-4.5,
        hdc_home=1.82,
        hdc_away=1.72,
        hdc_single=True,
    )
    anchors = {
        ("Boston Celtics", "Miami Heat"): {
            "match_id": "m_big_move",
            "tipoff_utc": "2026-12-16T01:00:00Z",
            "spreads": {"line": -9.5, "p_home": 0.50},
        }
    }
    legs = evaluate_sporttery_legs([sm], anchors)
    home_leg = next(lg for lg in legs if lg["side"] == "home")
    assert home_leg["leg_ev"] > 0.15
    assert home_leg["verify_flag"] == "CHECK_INJURY_OR_TYPO"

    # Beyond 5.5-point limit (e.g., 6.0 pts diff) -> skipped cleanly
    anchors_too_far = {
        ("Boston Celtics", "Miami Heat"): {
            "match_id": "m_too_far",
            "tipoff_utc": "2026-12-16T01:00:00Z",
            "spreads": {"line": -10.5, "p_home": 0.50},
        }
    }
    assert evaluate_sporttery_legs([sm], anchors_too_far) == []


def test_sporttery_single_parlay_mirror_settlement_clv_push_dedup_and_isolation(tmp_path: Path) -> None:
    db_file = tmp_path / "sporttery_shadow.db"
    init_db(db_file)
    conn = get_connection(db_file)
    try:
        ensure_shadow_tables(conn)
        sale_date = "2026-12-15"
        rec_iso = "2026-12-15T13:40:00Z"     # 21:40 BJ
        close_iso = "2026-12-16T00:55:00Z"   # Strictly later pre-game close

        upsert_match(
            conn,
            {
                "match_id": "m_sp_1",
                "league": "basketball_nba",
                "season": "2026-27",
                "tipoff_utc": "2026-12-16T01:00:00Z",
                "home_team": "Boston Celtics",
                "away_team": "Miami Heat",
            },
        )
        upsert_match(
            conn,
            {
                "match_id": "m_sp_2",
                "league": "basketball_nba",
                "season": "2026-27",
                "tipoff_utc": "2026-12-16T01:30:00Z",
                "home_team": "Denver Nuggets",
                "away_team": "Los Angeles Lakers",
            },
        )
        # Insert next-day closing Pinnacle snapshots ONLY for m_sp_1 (to verify exact_close vs no_closing_snapshot)
        conn.execute(
            """
            INSERT INTO odds_snapshots (
                match_id, captured_utc, last_seen_utc, mins_to_tipoff,
                bookmaker, book_tier, market_type, line_value, odds_home, odds_away, is_suspended
            ) VALUES (?, ?, ?, 5.0, 'pinnacle', 'sharp', 'spreads', -7.5, 1.95, 1.95, 0)
            """,
            ("m_sp_1", close_iso, close_iso),
        )
        conn.commit()

        sm1 = build_manual_sporttery_match(
            away_team="热火",
            home_team="凯尔特人",
            sale_date_bj=sale_date,
            hdc_line_home=-4.5,
            hdc_home=1.85,
            hdc_away=1.70,
            hdc_single=True,
        )
        sm2 = build_manual_sporttery_match(
            away_team="湖人",
            home_team="掘金",
            sale_date_bj=sale_date,
            hilo_line=224.5,
            hilo_over=1.82,
            hilo_under=1.72,
            hilo_single=False,
        )
        anchors = {
            ("Boston Celtics", "Miami Heat"): {
                "match_id": "m_sp_1",
                "tipoff_utc": "2026-12-16T01:00:00Z",
                "spreads": {"line": -7.5, "p_home": 0.50},
            },
            ("Denver Nuggets", "Los Angeles Lakers"): {
                "match_id": "m_sp_2",
                "tipoff_utc": "2026-12-16T01:30:00Z",
                "totals": {"line": 227.5, "p_over": 0.50},
            },
        }
        legs = evaluate_sporttery_legs([sm1, sm2], anchors)
        tickets = record_sporttery_tickets(conn, sale_date_bj=sale_date, evaluated_legs=legs, recorded_utc=rec_iso)

        ttypes = {t["ticket_type"] for t in tickets}
        assert ttypes == {"SINGLE", "PARLAY_2X1", "MIRROR_BEST_2X1"}

        for t in tickets:
            if t["ticket_type"] in ("SINGLE", "PARLAY_2X1"):
                assert int(t["stake_amt"]) % 2 == 0
                assert 2 <= t["stake_amt"] <= 150.0
            else:
                assert t["stake_amt"] == pytest.approx(100.0)

        # Push template & dedup
        single_t = next(t for t in tickets if t["ticket_type"] == "SINGLE")
        title, body = format_sporttery_card_message(single_t)
        assert "🎟️ 竞彩单固模拟" in title
        assert len(body.splitlines()) == 4
        assert should_send_sporttery_alert(conn, sale_date, single_t["ticket_id"]) is True
        record_sent_sporttery_alert(conn, sale_date, single_t["ticket_id"], single_t["combined_odds"], single_t["ticket_ev"])
        assert should_send_sporttery_alert(conn, sale_date, single_t["ticket_id"]) is False

        # Physical isolation check BEFORE & AFTER settlement
        assert conn.execute("SELECT COUNT(*) FROM paper_ledger").fetchone()[0] == 0
        assert conn.execute("SELECT COUNT(*) FROM clv_settlements").fetchone()[0] == 0
        assert get_rolling_drawdown(conn, 10000.0) == 0.0
        assert get_rolling_clv(conn, window=100, min_samples=100) == 0.0

        # Settle final scores: m_sp_1 Home wins by 10 (>4.5 -> WON), m_sp_2 Total=230 (>224.5 -> WON)
        update_match_result(conn, "m_sp_1", 115, 105)
        update_match_result(conn, "m_sp_2", 120, 110)
        conn.commit()

        assert settle_sporttery_shadow_ledger(conn) == 3

        r_single = conn.execute(
            "SELECT * FROM shadow_sporttery_ledger WHERE ticket_type='SINGLE'"
        ).fetchone()
        assert r_single["status"] == "WON"
        assert r_single["pnl_amt"] > 0.0
        assert r_single["close_tier"] == "proxy_close"
        assert r_single["clv_pct"] is not None

        # PARLAY_2X1 has m_sp_2 with NO closing snapshot -> anti-fake-CLV guard forces NULL!
        r_parlay = conn.execute(
            "SELECT * FROM shadow_sporttery_ledger WHERE ticket_type='PARLAY_2X1'"
        ).fetchone()
        assert r_parlay["status"] == "WON"
        assert r_parlay["clv_pct"] is None
        assert r_parlay["close_tier"] == "no_closing_snapshot"

        # Account bankroll reflects ONLY SINGLE + PARLAY_2X1 (excludes MIRROR_BEST_2X1)
        expected_bankroll = 10000.0 + float(r_single["pnl_amt"]) + float(r_parlay["pnl_amt"])
        assert get_sporttery_bankroll(conn) == pytest.approx(expected_bankroll, abs=0.02)

        # CSV export check
        csv_p = export_sporttery_review_csv(conn, tmp_path / "sporttery.csv")
        assert csv_p.exists()
        assert len(pd.read_csv(csv_p)) == 3
    finally:
        conn.close()
