"""
tests/test_euroleague_sandbox.py — EuroLeague 40-min Isolated Sandbox & Client Tests.

Verifies:
1. Official EuroLeague JSON parsing + cross-season sponsor-immune 3-letter club normalization
   + Sporttery Chinese team mapping & unmapped warning log.
2. Sporttery payload league filtering (EUROLEAGUE vs NBA strictly separated).
3. 40-min EuroLeague parameter isolation in RollingFundamentalEngine (lower baseline pts,
   higher European HCA, neutral-venue HCA=0, double-week <= 60h fatigue, NBA bit-for-bit unchanged).
4. Zero-leakage warmup, 22:00 BJ freeze lock, Sporttery de-vig baseline, official-score settlement
   (including PUSH refund), and 100% physical isolation from NBA tables.
"""
from __future__ import annotations

import logging
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import pytest

from experiments.simple_ensemble_predictor.daily_live_runner import init_live_daily_tables
from experiments.simple_ensemble_predictor.euroleague_live_runner import (
    BJ_TZ,
    init_euroleague_live_tables,
    run_euroleague_daily_pipeline,
    settle_euroleague_daily_sandbox,
)
from experiments.simple_ensemble_predictor.models_abc import RollingFundamentalEngine
from src.input.euroleague_client import (
    normalize_euroleague_team,
    parse_euroleague_games_payload,
    to_chinese_euroleague_team_name,
)
from src.input.sporttery_client import build_manual_sporttery_match, parse_sporttery_payload


def test_euroleague_parser_team_normalization_and_sporttery_league_filter(
    caplog: pytest.LogCaptureFixture,
) -> None:
    # 1) Sponsor-renamed clubs resolve identically via 3-letter code and name
    assert normalize_euroleague_team("Fenerbahce Beko Istanbul", club_code="ULK") == "Fenerbahce Istanbul"
    assert normalize_euroleague_team("Fenerbahce Tarfin Istanbul", club_code="ULK") == "Fenerbahce Istanbul"
    assert normalize_euroleague_team("费内巴切") == "Fenerbahce Istanbul"
    assert normalize_euroleague_team("皇马") == "Real Madrid"
    assert normalize_euroleague_team("奥林匹亚科斯") == "Olympiacos Piraeus"
    assert to_chinese_euroleague_team_name("Real Madrid") == "皇家马德里"

    # Unmapped team logs a warning without raising
    with caplog.at_level(logging.WARNING):
        unmapped = normalize_euroleague_team("Unknown Fictional Club XYZ")
    assert unmapped == "Unknown Fictional Club XYZ"
    assert any("Unmapped EuroLeague team name" in rec.message for rec in caplog.records)

    # 2) Official EuroLeague payload parsing (played vs unplayed 0-0 placeholder)
    raw_el = {
        "data": [
            {
                "identifier": "E2025_101",
                "round": 12,
                "utcDate": "2026-01-15T19:00:00Z",
                "played": True,
                "isNeutralVenue": False,
                "local": {"club": {"code": "OLY", "name": "Olympiacos Piraeus"}, "score": 88},
                "road": {"club": {"code": "MAD", "name": "Real Madrid"}, "score": 81},
            },
            {
                "identifier": "E2025_102",
                "round": 12,
                "utcDate": "2026-01-16T19:45:00Z",
                "played": False,
                "isNeutralVenue": True,
                "local": {"club": {"code": "ULK", "name": "Fenerbahce Tarfin Istanbul"}, "score": 0},
                "road": {"club": {"code": "BAR", "name": "FC Barcelona"}, "score": 0},
            },
        ]
    }
    parsed = parse_euroleague_games_payload(raw_el, "E2025")
    assert len(parsed) == 2
    assert parsed[0]["home_team"] == "Olympiacos Piraeus" and parsed[0]["home_score"] == 88
    assert parsed[1]["played"] is False and parsed[1]["home_score"] is None
    assert parsed[1]["is_neutral_venue"] is True

    # 3) Sporttery multi-league payload filtering: EuroLeague vs NBA strictly separated
    sp_payload = {
        "value": {
            "matchInfoList": [
                {
                    "subMatchList": [
                        {
                            "matchNumStr": "周四301",
                            "leagueAbbName": "欧篮联",
                            "matchDate": "2026-12-17",
                            "matchTime": "03:00",
                            "homeTeamAbbName": "皇马",
                            "awayTeamAbbName": "奥林匹亚科斯",
                            "mnl": {"h": "1.55", "a": "2.15", "single": "1"},
                            "hdc": {"goalLine": "-4.5", "h": "1.75", "a": "1.75", "single": "1"},
                            "hilo": {"goalLine": "162.5", "h": "1.78", "l": "1.72", "single": "0"},
                        },
                        {
                            "matchNumStr": "周四302",
                            "leagueAbbName": "美职篮",
                            "matchDate": "2026-12-17",
                            "matchTime": "08:30",
                            "homeTeamAbbName": "凯尔特人",
                            "awayTeamAbbName": "湖人",
                            "mnl": {"h": "1.40", "a": "2.45"},
                        },
                    ]
                }
            ]
        }
    }
    eu_only = parse_sporttery_payload(sp_payload, league="EUROLEAGUE")
    nba_only = parse_sporttery_payload(sp_payload, league="NBA")
    assert len(eu_only) == 1
    assert eu_only[0]["league"] == "EUROLEAGUE"
    assert eu_only[0]["home_team"] == "Real Madrid"
    assert eu_only[0]["away_team"] == "Olympiacos Piraeus"
    assert eu_only[0]["hilo_line"] == pytest.approx(162.5)
    assert eu_only[0]["mnl_single"] is True

    assert len(nba_only) == 1
    assert nba_only[0]["league"] == "NBA"
    assert nba_only[0]["home_team"] == "Boston Celtics"

    # Manual helper supports EuroLeague
    man = build_manual_sporttery_match(
        away_team="巴萨",
        home_team="费内巴切",
        sale_date_bj="2026-12-16",
        league="EUROLEAGUE",
        ml_home=1.70,
        ml_away=1.95,
    )
    assert man["league"] == "EUROLEAGUE"
    assert man["home_team"] == "Fenerbahce Istanbul"
    assert man["away_team"] == "FC Barcelona"


def test_models_abc_euroleague_40min_priors_double_week_and_nba_invariance() -> None:
    tip1 = pd.Timestamp("2026-11-10T19:00:00Z")
    tip2_48h = pd.Timestamp("2026-11-12T19:00:00Z")  # 48h later: EuroLeague double-week, NOT NBA B2B

    eng_nba = RollingFundamentalEngine(league="NBA")
    eng_eu = RollingFundamentalEngine(league="EUROLEAGUE")

    # Cold-start baseline total reflects 40-min FIBA (~162) vs 48-min NBA (~226)
    p_nba = eng_nba.predict_pregame(home_team="Boston Celtics", away_team="Los Angeles Lakers", tip_ts=tip1, season="2026-27")
    p_eu = eng_eu.predict_pregame(home_team="Real Madrid", away_team="FC Barcelona", tip_ts=tip1, season="E2026")
    assert p_nba["total_season"] == pytest.approx(226.0)
    assert p_eu["total_season"] == pytest.approx(162.0)

    # Higher European HCA vs NBA, and neutral venue zeros out HCA
    assert p_eu["p_elo"] > p_nba["p_elo"]
    p_eu_neutral = eng_eu.predict_pregame(
        home_team="Real Madrid", away_team="FC Barcelona", tip_ts=tip1, season="E2026", is_neutral_venue=True
    )
    assert p_eu_neutral["p_elo"] == pytest.approx(0.5)

    # 48h turnaround triggers EuroLeague double-week fatigue (`b2b_home=1.0`), NOT NBA B2B (`b2b_home=0.0`)
    eng_nba.update_postgame(home_team="Boston Celtics", away_team="Miami Heat", home_score=115, away_score=108, tip_ts=tip1, season="2026-27")
    eng_eu.update_postgame(home_team="Real Madrid", away_team="AS Monaco", home_score=84, away_score=78, tip_ts=tip1, season="E2026")

    p_nba_48 = eng_nba.predict_pregame(home_team="Boston Celtics", away_team="Los Angeles Lakers", tip_ts=tip2_48h, season="2026-27")
    p_eu_48 = eng_eu.predict_pregame(home_team="Real Madrid", away_team="FC Barcelona", tip_ts=tip2_48h, season="E2026")
    assert p_nba_48["b2b_home"] == 0.0
    assert p_eu_48["b2b_home"] == 1.0


def test_euroleague_zero_leakage_2200_freeze_settlement_and_nba_isolation(tmp_path: Path) -> None:
    sb_db = tmp_path / "sandbox.db"
    out_dir = tmp_path / "outputs"

    # Seed NBA sandbox table first to prove 100% physical isolation
    c_nba = init_live_daily_tables(sb_db)
    c_nba.close()

    # Build synthetic 2-season + current-season EuroLeague games DataFrame (strictly offline, 0 network)
    rows = []
    teams = ["Real Madrid", "Olympiacos Piraeus", "Fenerbahce Istanbul", "FC Barcelona", "Panathinaikos Athens", "AS Monaco"]
    base_dt = datetime(2025, 10, 1, 18, 0, tzinfo=timezone.utc)
    for i in range(70):
        t_dt = base_dt + timedelta(days=i * 3)
        h = teams[i % len(teams)]
        a = teams[(i + 1) % len(teams)]
        season = "E2025" if i < 40 else "E2026"
        rows.append(
            {
                "match_id": f"{season}_{i+1}",
                "season": season,
                "round": (i % 30) + 1,
                "tipoff_utc": t_dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
                "tipoff_ts": pd.Timestamp(t_dt),
                "home_code": h[:3].upper(),
                "away_code": a[:3].upper(),
                "home_team": h,
                "away_team": a,
                "played": True,
                "home_score": 84 + (i % 7),
                "away_score": 76 + (i % 5),
                "is_neutral_venue": False,
            }
        )

    # Target upcoming game on 2026-12-16 sale_date_bj (tips off 2026-12-16 19:00 UTC = 2026-12-17 03:00 BJ)
    target_tip = datetime(2026, 12, 16, 19, 0, tzinfo=timezone.utc)
    rows.append(
        {
            "match_id": "E2026_TARGET_1",
            "season": "E2026",
            "round": 16,
            "tipoff_utc": target_tip.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "tipoff_ts": pd.Timestamp(target_tip),
            "home_code": "MAD",
            "away_code": "OLY",
            "home_team": "Real Madrid",
            "away_team": "Olympiacos Piraeus",
            "played": False,
            "home_score": None,
            "away_score": None,
            "is_neutral_venue": False,
        }
    )
    games_df = pd.DataFrame(rows)

    sp_payload = {
        "value": {
            "matchInfoList": [
                {
                    "subMatchList": [
                        {
                            "matchNumStr": "周三301",
                            "leagueAbbName": "欧篮联",
                            "matchDate": "2026-12-17",
                            "matchTime": "03:00",
                            "homeTeamAbbName": "皇马",
                            "awayTeamAbbName": "奥林匹亚科斯",
                            "mnl": {"h": "1.60", "a": "2.10", "single": "1"},
                            "hdc": {"goalLine": "-4.0", "h": "1.80", "a": "1.80", "single": "1"},
                            "hilo": {"goalLine": "162.0", "h": "1.80", "l": "1.80", "single": "0"},
                        }
                    ]
                }
            ]
        }
    }

    # 1) Run BEFORE 22:00 BJ (21:30 BJ) -> inserts and freezes pre-22:00 record
    res1 = run_euroleague_daily_pipeline(
        sale_date_bj="2026-12-16",
        now_bj=datetime(2026, 12, 16, 21, 30, tzinfo=BJ_TZ),
        sandbox_db_path=sb_db,
        output_dir=out_dir,
        games_df=games_df,
        sporttery_payload=sp_payload,
        use_sporttery_network=False,
    )
    assert res1["warmup_finished_games"] == 70
    assert res1["slate_count"] == 1
    assert res1["upsert_stats"]["inserted"] == 1

    # Verify Sporttery de-vig baseline was computed & NBA tables remained completely untouched
    conn = sqlite3.connect(str(sb_db))
    row_before = conn.execute(
        "SELECT p_mkt_h2h, frozen_pre_2200, predicted_at_bj FROM euroleague_daily_predictions WHERE match_id='E2026_TARGET_1'"
    ).fetchone()
    assert row_before is not None
    assert 0.50 < float(row_before[0]) < 0.70
    assert int(row_before[1]) == 1
    assert conn.execute("SELECT COUNT(*) FROM live_daily_predictions").fetchone()[0] == 0
    assert conn.execute("SELECT COUNT(*) FROM live_daily_ledger").fetchone()[0] == 0
    conn.close()

    # 2) Run AFTER 22:00 BJ (22:15 BJ) -> MUST NOT overwrite frozen pre-22:00 record
    res2 = run_euroleague_daily_pipeline(
        sale_date_bj="2026-12-16",
        now_bj=datetime(2026, 12, 16, 22, 15, tzinfo=BJ_TZ),
        sandbox_db_path=sb_db,
        output_dir=out_dir,
        games_df=games_df,
        sporttery_payload=sp_payload,
        use_sporttery_network=False,
    )
    assert res2["upsert_stats"]["skipped_frozen"] == 1
    assert res2["upsert_stats"]["updated"] == 0

    # 3) Next-day settlement with exact integer spread push (83 - 79 = +4, line = -4.0 -> PUSH!) & total 162 -> PUSH!
    settled_games = games_df.copy()
    mask = settled_games["match_id"] == "E2026_TARGET_1"
    settled_games.loc[mask, "played"] = True
    settled_games.loc[mask, "home_score"] = 83
    settled_games.loc[mask, "away_score"] = 79

    set_res = settle_euroleague_daily_sandbox(
        sandbox_db_path=sb_db,
        output_dir=out_dir,
        games_df=settled_games,
        force_refresh_current=False,
    )
    assert set_res["newly_settled_predictions"] == 1
    assert set_res["newly_settled_bets"] >= 3

    conn2 = sqlite3.connect(str(sb_db))
    sp_led = conn2.execute(
        "SELECT status, pnl_amt FROM euroleague_daily_ledger WHERE market_type='spreads' AND strategy='MODEL_D_MAIN'"
    ).fetchone()
    tot_led = conn2.execute(
        "SELECT status, pnl_amt FROM euroleague_daily_ledger WHERE market_type='totals' AND strategy='MODEL_D_MAIN'"
    ).fetchone()
    assert sp_led == ("PUSH", 0.0)
    assert tot_led == ("PUSH", 0.0)
    conn2.close()
