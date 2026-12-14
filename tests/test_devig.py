"""
tests/test_devig.py — Step 1 Mandatory Verification Suite (AI_AGENT_SPEC v2.0 Section 3.3).

Mandatory Pass Assertions:
1. Precision vs octopus444/devig-science oracle: |p_power - oracle_p| < 1e-9.
2. Dual-engine Power + Shin + prob_to_logit + spread_to_implied_ml_prob correctness.
3. odds_snapshots SQLite WAL concurrent read/write with zero lock conflicts.
4. mins_to_tipoff <= 0 is 100% blocked across collector, DB CHECK constraint, and cleaner.
5. Strict backward merge_asof alignment (zero future leakage, stale > 15m -> NaN).
6. Adaptive tiered polling state machine & NBA 30-team normalization + score backfill.
"""
from __future__ import annotations

import importlib.util
import sqlite3
import threading
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from scripts.import_kaggle_odds import import_historical_odds_file
from src.input.cleaner import align_cross_book_panel, sanitize_snapshots
from src.input.db_manager import (
    get_connection,
    init_db,
    insert_odds_snapshots,
    load_settings,
    upsert_match,
)
from src.input.devig import devig_two_way, prob_to_logit, spread_to_implied_ml_prob
from src.input.nba_schedule_sync import (
    CANONICAL_NBA_TEAMS,
    backfill_completed_scores,
    infer_nba_season,
    normalize_nba_team,
)
from src.input.odds_collector import (
    BaseOddsProvider,
    OddsCollector,
    OddsPapiAdapter,
    determine_polling_interval_minutes,
    get_configured_bookmakers,
    parse_odds_api_events,
    to_decimal_odds,
    to_utc_iso,
)

ROOT_DIR = Path(__file__).resolve().parents[1]
ORACLE_PATH = ROOT_DIR / "reference_repos" / "devig-science" / "devig.py"


def _load_devig_science_oracle():
    """Import octopus444/devig-science/devig.py directly as read-only test oracle."""
    assert ORACLE_PATH.exists(), f"Missing reference oracle: {ORACLE_PATH}"
    spec = importlib.util.spec_from_file_location("devig_science_oracle", ORACLE_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# ---------------------------------------------------------------------------
# 1. Dual De-Vigging Precision vs octopus444/devig-science Oracle (< 1e-9)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "odds_h,odds_a",
    [
        (1.95, 1.95),   # Sharp Pinnacle even line (~2.56% vig)
        (1.91, 1.91),   # Standard -110/-110 (~4.71% vig)
        (1.45, 2.85),   # Moderate NBA home favorite
        (2.40, 1.62),   # Road favorite
        (1.12, 6.80),   # Heavy favorite vs big underdog
        (1.05, 12.00),  # Extreme favorite
        (1.80, 1.85),   # High-vig soft/retail line (~9.6% vig)
        (2.00, 2.00),   # Zero-vig fair book
    ],
)
def test_power_devig_matches_oracle_within_1e9(odds_h: float, odds_a: float) -> None:
    oracle = _load_devig_science_oracle()
    oracle_p_h, oracle_p_a = oracle.devig(odds_h, odds_a, method="power")

    res = devig_two_way(odds_h, odds_a)

    assert abs(res["p_power"] - oracle_p_h) < 1e-9
    assert abs((1.0 - res["p_power"]) - oracle_p_a) < 1e-9
    assert 0.0 < res["p_shin"] < 1.0
    assert res["shin_z"] >= 0.0
    expected_vig = (1.0 / odds_h) + (1.0 / odds_a) - 1.0
    assert abs(res["vig"] - expected_vig) < 1e-12


def test_devig_helpers_and_edge_cases() -> None:
    # Fair book returns exact 0.5 and shin_z = 0.0
    fair = devig_two_way(2.0, 2.0)
    assert fair["p_power"] == pytest.approx(0.5, abs=1e-12)
    assert fair["p_shin"] == pytest.approx(0.5, abs=1e-12)
    assert fair["shin_z"] == 0.0

    # Invalid odds rejected
    with pytest.raises(ValueError):
        devig_two_way(1.0, 2.0)
    with pytest.raises(ValueError):
        devig_two_way(float("nan"), 2.0)

    # prob_to_logit symmetry and clipping
    assert prob_to_logit(0.5) == pytest.approx(0.0, abs=1e-12)
    assert prob_to_logit(0.75) == pytest.approx(-prob_to_logit(0.25), abs=1e-12)
    assert np.isfinite(prob_to_logit(0.0))
    assert np.isfinite(prob_to_logit(1.0))

    # spread_to_implied_ml_prob monotonicity
    assert spread_to_implied_ml_prob(0.0) == pytest.approx(0.5, abs=1e-12)
    assert spread_to_implied_ml_prob(-5.5, sigma_pts=12.0) > 0.65
    assert spread_to_implied_ml_prob(+5.5, sigma_pts=12.0) < 0.35


# ---------------------------------------------------------------------------
# 2. SQLite WAL Schema & Concurrent Read/Write Zero-Lock Conflict Test
# ---------------------------------------------------------------------------

def test_sqlite_wal_schema_and_concurrent_rw(tmp_path: Path) -> None:
    db_file = tmp_path / "test_nba_odds.db"
    init_db(db_file)

    conn = get_connection(db_file)
    try:
        mode = conn.execute("PRAGMA journal_mode;").fetchone()[0]
        assert str(mode).lower() == "wal"

        tables = {
            row[0]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table';"
            ).fetchall()
        }
        assert {
            "matches",
            "odds_snapshots",
            "model_predictions",
            "paper_ledger",
            "clv_settlements",
        }.issubset(tables)

        indexes = {
            row[0]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='index';"
            ).fetchall()
        }
        assert {"idx_snap_match_mkt_t", "idx_snap_tier_mtt"}.issubset(indexes)

        upsert_match(
            conn,
            {
                "match_id": "nba_wal_001",
                "league": "basketball_nba",
                "season": "2026-27",
                "tipoff_utc": "2026-12-15T01:00:00Z",
                "home_team": "Boston Celtics",
                "away_team": "Los Angeles Lakers",
            },
        )
        conn.commit()
    finally:
        conn.close()

    errors: list[Exception] = []
    n_writes = 120
    start_evt = threading.Event()

    def writer() -> None:
        wconn = get_connection(db_file)
        try:
            start_evt.wait()
            base_t = datetime(2026, 12, 14, 22, 0, 0, tzinfo=timezone.utc)
            for i in range(n_writes):
                cap = base_t + timedelta(seconds=i * 10)
                insert_odds_snapshots(
                    wconn,
                    [
                        {
                            "match_id": "nba_wal_001",
                            "captured_utc": to_utc_iso(cap),
                            "mins_to_tipoff": 180.0 - (i * 10.0 / 60.0),
                            "bookmaker": "pinnacle",
                            "book_tier": "sharp",
                            "market_type": "h2h",
                            "line_value": None,
                            "odds_home": 1.85,
                            "odds_away": 2.05,
                            "is_suspended": 0,
                        }
                    ],
                )
                wconn.commit()
        except Exception as exc:
            errors.append(exc)
        finally:
            wconn.close()

    def reader() -> None:
        rconn = get_connection(db_file)
        try:
            start_evt.wait()
            for _ in range(150):
                cnt = rconn.execute("SELECT COUNT(*) FROM odds_snapshots;").fetchone()[0]
                assert cnt >= 0
        except Exception as exc:
            errors.append(exc)
        finally:
            rconn.close()

    threads = [
        threading.Thread(target=writer),
        threading.Thread(target=reader),
        threading.Thread(target=reader),
        threading.Thread(target=reader),
    ]
    for t in threads:
        t.start()
    start_evt.set()
    for t in threads:
        t.join()

    assert not errors, f"WAL concurrent read/write encountered errors: {errors}"

    verify_conn = get_connection(db_file)
    try:
        final_cnt = verify_conn.execute("SELECT COUNT(*) FROM odds_snapshots;").fetchone()[0]
        assert final_cnt == n_writes
    finally:
        verify_conn.close()


# ---------------------------------------------------------------------------
# 3. 100% Blocking of Live / In-Play Quotes (mins_to_tipoff <= 0)
# ---------------------------------------------------------------------------

def test_live_quotes_100pct_blocked_all_layers(tmp_path: Path) -> None:
    cfg = load_settings(ROOT_DIR / "config" / "settings.yaml")
    cfg["league"]["markets"] = ["h2h", "spreads", "totals"]
    now = datetime(2026, 12, 14, 23, 0, 0, tzinfo=timezone.utc)

    # Layer 1: Collector parser blocks mins_to_tipoff == 0 and < 0
    events = [
        {
            "id": "game_pregame",
            "commence_time": to_utc_iso(now + timedelta(minutes=60)),
            "home_team": "LA Clippers",
            "away_team": "Golden State Warriors",
            "bookmakers": [
                {
                    "key": "pinnacle",
                    "markets": [
                        {
                            "key": "h2h",
                            "outcomes": [
                                {"name": "LA Clippers", "price": 1.92},
                                {"name": "Golden State Warriors", "price": 1.98},
                            ],
                        },
                        {
                            "key": "spreads",
                            "outcomes": [
                                {"name": "LA Clippers", "price": 1.95, "point": -2.5},
                                {"name": "Golden State Warriors", "price": 1.95, "point": 2.5},
                            ],
                        },
                        {
                            "key": "totals",
                            "outcomes": [
                                {"name": "Over", "price": 1.93, "point": 226.5},
                                {"name": "Under", "price": 1.97, "point": 226.5},
                            ],
                        },
                    ],
                }
            ],
        },
        {
            "id": "game_at_tipoff",
            "commence_time": to_utc_iso(now),  # mins_to_tipoff == 0
            "home_team": "Boston Celtics",
            "away_team": "Miami Heat",
            "bookmakers": [
                {
                    "key": "pinnacle",
                    "markets": [
                        {
                            "key": "h2h",
                            "outcomes": [
                                {"name": "Boston Celtics", "price": 1.60},
                                {"name": "Miami Heat", "price": 2.50},
                            ],
                        }
                    ],
                }
            ],
        },
        {
            "id": "game_inplay",
            "commence_time": to_utc_iso(now - timedelta(minutes=25)),  # mins_to_tipoff == -25
            "home_team": "Denver Nuggets",
            "away_team": "Phoenix Suns",
            "bookmakers": [
                {
                    "key": "pinnacle",
                    "markets": [
                        {
                            "key": "h2h",
                            "outcomes": [
                                {"name": "Denver Nuggets", "price": 1.40},
                                {"name": "Phoenix Suns", "price": 3.10},
                            ],
                        }
                    ],
                }
            ],
        },
    ]

    matches_rows, snap_rows, skipped_live = parse_odds_api_events(events, now, cfg)
    assert len(matches_rows) == 3
    assert skipped_live == 2
    assert len(snap_rows) == 3  # Only game_pregame's h2h, spreads, totals
    assert {s["market_type"] for s in snap_rows} == {"h2h", "spreads", "totals"}
    assert all(s["mins_to_tipoff"] > 0 for s in snap_rows)
    assert matches_rows[0]["home_team"] == "Los Angeles Clippers"

    # Layer 2: db_manager + SQLite CHECK(mins_to_tipoff > 0)
    db_file = tmp_path / "test_live_block.db"
    init_db(db_file)
    conn = get_connection(db_file)
    try:
        for m in matches_rows:
            upsert_match(conn, m)

        bad_snaps = [
            {
                "match_id": "game_at_tipoff",
                "captured_utc": to_utc_iso(now),
                "mins_to_tipoff": 0.0,
                "bookmaker": "pinnacle",
                "book_tier": "sharp",
                "market_type": "h2h",
                "line_value": None,
                "odds_home": 1.60,
                "odds_away": 2.50,
            },
            {
                "match_id": "game_inplay",
                "captured_utc": to_utc_iso(now),
                "mins_to_tipoff": -12.5,
                "bookmaker": "pinnacle",
                "book_tier": "sharp",
                "market_type": "h2h",
                "line_value": None,
                "odds_home": 1.40,
                "odds_away": 3.10,
            },
        ]
        inserted, dropped = insert_odds_snapshots(conn, snap_rows + bad_snaps)
        assert inserted == 3
        assert dropped == 2

        with pytest.raises(ValueError):
            insert_odds_snapshots(conn, bad_snaps, strict_reject_live=True)

        # Direct SQL bypass attempt MUST fail at SQLite CHECK constraint
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute(
                """
                INSERT INTO odds_snapshots (
                    match_id, captured_utc, last_seen_utc, mins_to_tipoff, bookmaker, book_tier,
                    market_type, line_value, odds_home, odds_away, is_suspended
                ) VALUES ('game_at_tipoff', '2026-12-14T23:00:00Z', '2026-12-14T23:00:00Z', 0.0, 'pinnacle', 'sharp', 'h2h', NULL, 1.6, 2.5, 0)
                """
            )
    finally:
        conn.close()

    # Layer 3: cleaner.sanitize_snapshots
    df_dirty = pd.DataFrame(
        [
            {"mins_to_tipoff": 30.0, "is_suspended": 0, "odds_home": 1.95, "odds_away": 1.95},  # valid
            {"mins_to_tipoff": 0.0, "is_suspended": 0, "odds_home": 1.95, "odds_away": 1.95},   # live=0
            {"mins_to_tipoff": -5.0, "is_suspended": 0, "odds_home": 1.95, "odds_away": 1.95},  # live<0
            {"mins_to_tipoff": 30.0, "is_suspended": 1, "odds_home": 1.95, "odds_away": 1.95},  # suspended
            {"mins_to_tipoff": 30.0, "is_suspended": 0, "odds_home": 1.005, "odds_away": 20.0}, # glitch <=1.01
            {"mins_to_tipoff": 30.0, "is_suspended": 0, "odds_home": 1.20, "odds_away": 1.20},  # overround=1.67 > 1.25
            {"mins_to_tipoff": 30.0, "is_suspended": 0, "odds_home": 2.20, "odds_away": 2.20},  # overround=0.91 < 0.99
        ]
    )
    df_clean = sanitize_snapshots(df_dirty)
    assert len(df_clean) == 1
    assert df_clean.iloc[0]["mins_to_tipoff"] == 30.0


# ---------------------------------------------------------------------------
# 4. Strict Backward As-Of Alignment (Zero Future Leakage)
# ---------------------------------------------------------------------------

def test_backward_asof_alignment_zero_leakage() -> None:
    df_clean = pd.DataFrame(
        [
            {
                "match_id": "m1",
                "bookmaker": "pinnacle",
                "market_type": "h2h",
                "captured_utc": "2026-12-14T20:00:00Z",
                "odds_home": 1.90,
                "odds_away": 2.00,
            },
            {
                "match_id": "m1",
                "bookmaker": "pinnacle",
                "market_type": "h2h",
                "captured_utc": "2026-12-14T20:30:00Z",  # future relative to 20:10 and 20:25
                "odds_home": 1.70,
                "odds_away": 2.25,
            },
        ]
    )

    grid = pd.DataFrame(
        [
            {"match_id": "m1", "bookmaker": "pinnacle", "market_type": "h2h", "as_of_utc": "2026-12-14T19:55:00Z"},  # before any quote -> NaN
            {"match_id": "m1", "bookmaker": "pinnacle", "market_type": "h2h", "as_of_utc": "2026-12-14T20:10:00Z"},  # within 15m of 20:00 -> 1.90
            {"match_id": "m1", "bookmaker": "pinnacle", "market_type": "h2h", "as_of_utc": "2026-12-14T20:20:00Z"},  # 20m after 20:00 (>15m stale) & 10m before 20:30 -> MUST be NaN!
            {"match_id": "m1", "bookmaker": "pinnacle", "market_type": "h2h", "as_of_utc": "2026-12-14T20:35:00Z"},  # 5m after 20:30 -> 1.70
        ]
    )

    aligned = align_cross_book_panel(df_clean, grid, tolerance_min=15)
    assert pd.isna(aligned.loc[0, "odds_home"])
    assert aligned.loc[1, "odds_home"] == pytest.approx(1.90)
    assert pd.isna(aligned.loc[2, "odds_home"])  # No bfill / no future leakage from 20:30
    assert aligned.loc[3, "odds_home"] == pytest.approx(1.70)


# ---------------------------------------------------------------------------
# 5. Tiered Polling State Machine, Team Normalization & Score Backfill
# ---------------------------------------------------------------------------

def test_polling_tiers_and_schedule_sync(tmp_path: Path) -> None:
    cfg = load_settings(ROOT_DIR / "config" / "settings.yaml")
    now = datetime(2026, 12, 14, 20, 0, 0, tzinfo=timezone.utc)

    assert determine_polling_interval_minutes([now + timedelta(hours=30)], now, cfg) == 180
    assert determine_polling_interval_minutes([now + timedelta(hours=6)], now, cfg) == 45
    assert determine_polling_interval_minutes([now + timedelta(minutes=45)], now, cfg) == 5
    assert determine_polling_interval_minutes([now + timedelta(minutes=1.5)], now, cfg) == 2
    # Live games (<= 0) are ignored when computing next polling tier
    assert determine_polling_interval_minutes([now - timedelta(minutes=10), now + timedelta(hours=30)], now, cfg) == 180

    # American/HK conversion check
    assert to_decimal_odds(-110, "american") == pytest.approx(1.9090909, rel=1e-5)
    assert to_decimal_odds(+150, "american") == pytest.approx(2.50, rel=1e-9)
    assert to_decimal_odds(0.95, "hk") == pytest.approx(1.95, rel=1e-9)

    # 30-team normalization & season inference
    assert len(CANONICAL_NBA_TEAMS) == 30
    assert normalize_nba_team("LAClippers") == "Los Angeles Clippers"
    assert normalize_nba_team("LA Clippers") == "Los Angeles Clippers"
    assert normalize_nba_team("GSW") == "Golden State Warriors"
    assert infer_nba_season("2026-12-14T23:00:00Z") == "2026-27"
    assert infer_nba_season("2027-04-10T23:00:00Z") == "2026-27"

    # Score backfill check
    db_file = tmp_path / "test_scores.db"
    init_db(db_file)
    conn = get_connection(db_file)
    try:
        upsert_match(
            conn,
            {
                "match_id": "nba_fin_1",
                "league": "basketball_nba",
                "season": "2026-27",
                "tipoff_utc": "2026-12-13T01:00:00Z",
                "home_team": "Boston Celtics",
                "away_team": "Los Angeles Lakers",
            },
        )
        conn.commit()
        updated = backfill_completed_scores(
            conn,
            [
                {
                    "id": "nba_fin_1",
                    "completed": True,
                    "home_team": "Boston Celtics",
                    "away_team": "LALakers",
                    "scores": [
                        {"name": "BOS", "score": "118"},
                        {"name": "LAL", "score": "109"},
                    ],
                }
            ],
        )
        assert updated == 1
        row = conn.execute(
            "SELECT home_score, away_score, home_win FROM matches WHERE match_id='nba_fin_1';"
        ).fetchone()
        assert (row["home_score"], row["away_score"], row["home_win"]) == (118, 109, 1)
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# 6. Testing-Phase Patch: Free-Tier Quota Guard, Bookmakers Param & Kaggle Importer
# ---------------------------------------------------------------------------

def test_free_tier_quota_guard_and_preflight(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = load_settings(ROOT_DIR / "config" / "settings.yaml")
    # Verify default testing-phase config: markets=["h2h"], <=10 bookmakers, no regions
    assert cfg["league"]["markets"] == ["h2h"]
    books = get_configured_bookmakers(cfg)
    assert len(books) <= 10
    assert "pinnacle" in books

    db_file = tmp_path / "quota_test.db"
    collector = OddsCollector(settings_path=ROOT_DIR / "config" / "settings.yaml", db_path=db_file)
    params = collector.build_odds_request_params()
    assert "regions" not in params
    assert "bookmakers" in params
    assert params["markets"] == "h2h"

    # Case A: Free /events returns no upcoming games -> /odds MUST NOT be called
    odds_called = {"count": 0}

    def fake_fetch_events_empty(sport_key: str):
        collector.last_remaining_credits = 150
        return [], {"remaining": "150", "used": "350"}

    def fake_fetch_odds(sport_key: str):
        odds_called["count"] += 1
        return [], {"remaining": "149", "used": "351"}

    monkeypatch.setattr(collector, "fetch_events", fake_fetch_events_empty)
    monkeypatch.setattr(collector, "fetch_odds", fake_fetch_odds)
    res_empty = collector.poll_once()
    assert res_empty["status"] == "OK"
    assert odds_called["count"] == 0

    # Case B: x-requests-remaining <= 20 -> auto-sleep QUOTA_SLEEP without calling /odds
    def fake_fetch_events_low_quota(sport_key: str):
        collector.last_remaining_credits = 20
        return [
            {
                "id": "future_game",
                "commence_time": to_utc_iso(datetime.now(timezone.utc) + timedelta(hours=3)),
                "home_team": "Boston Celtics",
                "away_team": "Miami Heat",
            }
        ], {"remaining": "20", "used": "480"}

    monkeypatch.setattr(collector, "fetch_events", fake_fetch_events_low_quota)
    res_sleep = collector.poll_once()
    assert res_sleep["status"] == "QUOTA_SLEEP"
    assert res_sleep["next_interval_minutes"] == collector.quota_sleep_minutes
    assert odds_called["count"] == 0

    # OddsPapiAdapter interface check
    adapter = OddsPapiAdapter()
    assert isinstance(adapter, BaseOddsProvider)
    with pytest.raises(NotImplementedError):
        adapter.fetch_odds("basketball_nba")


def test_kaggle_csv_offline_importer(tmp_path: Path) -> None:
    csv_file = tmp_path / "sample_kaggle_nba.csv"
    df_csv = pd.DataFrame(
        [
            {
                "tipoff_utc": "2026-12-15T01:00:00Z",
                "captured_utc": "2026-12-15T00:00:00Z",
                "home_team": "LA Clippers",
                "away_team": "GSW",
                "bookmaker": "pinnacle",
                "market_type": "h2h",
                "odds_home": -115,
                "odds_away": -105,
                "home_score": 112,
                "away_score": 106,
            },
            {
                # Live row (captured after tipoff) MUST be excluded
                "tipoff_utc": "2026-12-15T01:00:00Z",
                "captured_utc": "2026-12-15T01:10:00Z",
                "home_team": "LA Clippers",
                "away_team": "GSW",
                "bookmaker": "pinnacle",
                "market_type": "h2h",
                "odds_home": -150,
                "odds_away": +130,
                "home_score": 112,
                "away_score": 106,
            },
        ]
    )
    df_csv.to_csv(csv_file, index=False)

    db_file = tmp_path / "offline_kaggle.db"
    summary = import_historical_odds_file(
        csv_file,
        db_path=db_file,
        settings_path=ROOT_DIR / "config" / "settings.yaml",
        odds_format="american",
    )
    assert summary["matches_upserted"] == 1
    assert summary["snapshots_inserted"] == 1
    assert summary["live_excluded"] == 1

    conn = get_connection(db_file)
    try:
        m = conn.execute("SELECT home_team, away_team, home_win FROM matches;").fetchone()
        assert (m["home_team"], m["away_team"], m["home_win"]) == (
            "Los Angeles Clippers",
            "Golden State Warriors",
            1,
        )
        s = conn.execute("SELECT captured_utc, last_seen_utc, odds_home FROM odds_snapshots;").fetchone()
        assert s["captured_utc"] == s["last_seen_utc"] == "2026-12-15T00:00:00Z"
        assert s["odds_home"] == pytest.approx(1.0 + 100.0 / 115.0, rel=1e-5)
    finally:
        conn.close()
