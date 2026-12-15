"""
tests/test_simple_ensemble_sandbox.py — Zero-Leakage, Attribution & Isolated Ledger Unit Tests
for the NBA Simple Multi-Model Entertainment Predictor Sandbox.
"""
from __future__ import annotations

import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.simple_ensemble_predictor.entertainment_pipeline import (
    build_entertainment_bets_for_row,
    generate_plain_zh_summary,
    init_entertainment_sandbox_db,
    settle_bet_status,
    settle_pending_with_espn_scores,
    write_and_settle_entertainment_ledger,
)
from experiments.simple_ensemble_predictor.models_abc import (
    RollingFundamentalEngine,
    compute_vote_consensus,
)


def test_rolling_fundamental_engine_zero_future_leakage_and_upgraded_features() -> None:
    """
    Predicting game t MUST depend ONLY on games < t.
    Verifies upgraded features (B2B, 3-in-4, >=3 road-trip, Home/Away split, SOS Pythagorean,
    team volatility sigma) and guarantees tampering game t / t+1 produces bit-for-bit identical predictions.
    """
    games_base = [
        # Away team (Boston Celtics) plays 3 consecutive road games in <=4 days (Nov 1, Nov 3, Nov 4)
        ("Atlanta Hawks", "Boston Celtics", 102, 118, "2026-11-01T00:00:00Z"),
        ("Orlando Magic", "Boston Celtics", 105, 112, "2026-11-03T00:00:00Z"),
        ("Miami Heat", "Boston Celtics", 108, 104, "2026-11-04T00:30:00Z"),  # Target game t: B2B + 3-in-4 + 3rd road game!
        ("Boston Celtics", "Miami Heat", 140, 80, "2026-11-06T00:00:00Z"),   # Future game t+1
    ]
    games_tampered = [
        ("Atlanta Hawks", "Boston Celtics", 102, 118, "2026-11-01T00:00:00Z"),
        ("Orlando Magic", "Boston Celtics", 105, 112, "2026-11-03T00:00:00Z"),
        ("Miami Heat", "Boston Celtics", 200, 50, "2026-11-04T00:30:00Z"),   # Tampered game t!
        ("Boston Celtics", "Miami Heat", 50, 180, "2026-11-06T00:00:00Z"),   # Tampered future game t+1!
    ]

    def _run_until_target(games):
        eng = RollingFundamentalEngine()
        pred_t = None
        for idx, (h, a, hs, aws, ts) in enumerate(games):
            tip = pd.Timestamp(ts)
            p = eng.predict_pregame(home_team=h, away_team=a, tip_ts=tip, season="2026-27")
            if idx == 2:
                pred_t = p
            eng.update_postgame(home_team=h, away_team=a, home_score=hs, away_score=aws, tip_ts=tip, season="2026-27")
        return pred_t

    p1 = _run_until_target(games_base)
    p2 = _run_until_target(games_tampered)
    assert p1 is not None and p2 is not None
    # Verify fatigue flags triggered strictly from prior schedule
    assert p1["b2b_away"] == 1.0
    assert p1["three_in_4_away"] == 1.0
    assert p1["road_trip_away"] == 1.0
    assert p1["b2b_home"] == 0.0
    assert p1["sigma_margin_c"] > 0.0 and p1["sigma_total_c"] > 0.0

    for k in p1:
        assert np.isclose(p1[k], p2[k], atol=1e-12), f"Future leakage detected in {k}"


def test_sos_pythagorean_rewards_beating_stronger_opponent() -> None:
    """SOS-adjusted Pythagorean should rate a team higher after beating a high-Elo opponent vs a weak opponent."""
    eng_strong = RollingFundamentalEngine()
    eng_strong._get("Strong Opp").elo = 1750.0
    eng_strong.update_postgame(
        home_team="Team X",
        away_team="Strong Opp",
        home_score=115,
        away_score=105,
        tip_ts=pd.Timestamp("2026-11-01T00:00:00Z"),
        season="2026-27",
    )
    pred_strong = eng_strong.predict_pregame(
        home_team="Team X",
        away_team="Neutral",
        tip_ts=pd.Timestamp("2026-11-03T00:00:00Z"),
        season="2026-27",
    )

    eng_weak = RollingFundamentalEngine()
    eng_weak._get("Weak Opp").elo = 1250.0
    eng_weak.update_postgame(
        home_team="Team X",
        away_team="Weak Opp",
        home_score=115,
        away_score=105,
        tip_ts=pd.Timestamp("2026-11-01T00:00:00Z"),
        season="2026-27",
    )
    pred_weak = eng_weak.predict_pregame(
        home_team="Team X",
        away_team="Neutral",
        tip_ts=pd.Timestamp("2026-11-03T00:00:00Z"),
        season="2026-27",
    )
    assert pred_strong["p_pyth"] > pred_weak["p_pyth"]


def test_vote_consensus_and_plain_zh_summary() -> None:
    assert compute_vote_consensus((0.62, 0.55, 0.51)) == (3, 1)
    assert compute_vote_consensus((0.40, 0.48, 0.35)) == (3, 0)
    assert compute_vote_consensus((0.62, 0.45, 0.58)) == (2, 1)
    assert compute_vote_consensus((0.42, 0.55, 0.48)) == (2, 0)

    row = {
        "home_team": "Boston Celtics",
        "away_team": "Miami Heat",
        "consensus_h2h": 3,
        "p_h2h_D": 0.68,
        "b2b_away": 1.0,
        "three_in_4_away": 1.0,
        "road_trip_away": 1.0,
        "b2b_home": 0.0,
        "three_in_4_home": 0.0,
        "line_spreads": -4.5,
        "margin_D": 8.2,
        "margin_net": 7.5,
        "consensus_spreads": 3,
        "line_totals": 224.5,
        "total_D": 228.0,
        "consensus_totals": 2,
    }
    zh = generate_plain_zh_summary(row)
    assert "三模型全票一致看好波士顿凯尔特人" in zh
    assert "迈阿密热火背靠背" in zh
    assert "4天3战" in zh
    assert "≥3连客疲惫" in zh
    assert "让分" in zh and "大小分" in zh


def test_isolated_entertainment_ledger_push_and_espn_settlement(tmp_path: Path) -> None:
    """
    Verify shadow_entertainment_ensemble_ledger:
      1. Physically isolated inside its own sandbox DB (no paper_ledger table touched).
      2. Integer-line PUSH refunds 0.0 (does not change bankroll).
      3. Strategy 1 (CONSENSUS_3OF3) filters strictly on 3/3 + confidence threshold,
         while Strategy 2 (MODEL_D_MAIN) records all 3 markets.
      4. Free ESPN score settlement resolves PENDING tickets accurately.
    """
    sb_db = tmp_path / "entertainment_sandbox.db"
    conn = init_entertainment_sandbox_db(sb_db)
    try:
        tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
        assert tables == {"shadow_entertainment_ensemble_ledger"} or "paper_ledger" not in tables

        assert settle_bet_status("spreads", "home", -5.0, 110, 105) == "PUSH"
        assert settle_bet_status("totals", "over", 220.0, 112, 108) == "PUSH"
        assert settle_bet_status("spreads", "home", -4.5, 110, 105) == "WON"
        assert settle_bet_status("totals", "under", 224.5, 110, 112) == "WON"

        row = {
            "match_id": "M_TEST_01",
            "tipoff_utc": "2026-12-10T01:00:00Z",
            "home_team": "Boston Celtics",
            "away_team": "Miami Heat",
            "home_score": 110,
            "away_score": 105,
            "p_h2h_D": 0.65,
            "consensus_h2h": 3,
            "line_h2h": None,
            "fresh_soft_h2h": [{"bookmaker": "bet365", "odds_first": 1.60, "odds_second": 2.40, "age_min": 5.0}],
            "p_spreads_D": 0.60,
            "margin_D": 8.0,
            "consensus_spreads": 3,
            "line_spreads": -5.0,  # Exact integer line -> 110-105 + (-5.0) = 0 -> PUSH!
            "fresh_soft_spreads": [{"bookmaker": "bet365", "odds_first": 1.91, "odds_second": 1.91, "age_min": 5.0}],
            "p_totals_D": 0.52,
            "total_D": 221.0,
            "consensus_totals": 2,  # 2/1 split -> excluded from CONSENSUS_3OF3
            "line_totals": 220.0,
            "fresh_soft_totals": [{"bookmaker": "bet365", "odds_first": 1.91, "odds_second": 1.91, "age_min": 5.0}],
            "summary_zh": "测试归因摘要",
        }
        bets = build_entertainment_bets_for_row(row, "2026-12-10T00:30:00Z")
        strats = [(b["strategy"], b["market_type"]) for b in bets]
        assert ("MODEL_D_MAIN", "h2h") in strats
        assert ("MODEL_D_MAIN", "spreads") in strats
        assert ("MODEL_D_MAIN", "totals") in strats
        assert ("CONSENSUS_3OF3", "h2h") in strats
        assert ("CONSENSUS_3OF3", "spreads") in strats
        assert ("CONSENSUS_3OF3", "totals") not in strats  # 2/1 split excluded

        summary = write_and_settle_entertainment_ledger(
            conn,
            bets,
            {"M_TEST_01": (110, 105)},
            reset_table=True,
            initial_bankroll=10000.0,
        )
        # H2H WON (+60), Spreads PUSH (0) -> CONSENSUS_3OF3 bankroll = 10060.0
        assert summary["CONSENSUS_3OF3"]["won"] == 1
        assert summary["CONSENSUS_3OF3"]["push"] == 1
        assert summary["CONSENSUS_3OF3"]["final_bankroll"] == 10060.0

        # Test pending settlement via free ESPN score helper
        row_pending = dict(row, match_id="M_TEST_02", home_team="Denver Nuggets", away_team="Utah Jazz", home_score=None, away_score=None)
        bets_p = build_entertainment_bets_for_row(row_pending, "2026-12-11T00:30:00Z")
        write_and_settle_entertainment_ledger(conn, bets_p, {}, reset_table=False)
        n_settled = settle_pending_with_espn_scores(
            conn,
            [{"home_team": "Denver Nuggets", "away_team": "Utah Jazz", "home_score": 120, "away_score": 100}],
        )
        assert n_settled == len(bets_p)
    finally:
        conn.close()
