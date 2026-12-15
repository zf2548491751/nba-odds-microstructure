"""
tests/test_st_proxy_shadow.py — Unit Tests for Plan A Two-Tier Gating & Isolated S/T Proxy Shadow Ledger.

Verifies:
1. Plan A two-tier pre-game gating:
   - > 30m before tipoff: skips paid /odds (0 credits) while syncing schedule into matches.
   - 5~25m before tipoff: dynamically attaches spreads & totals ONCE per match_id, then
     deduplicates on subsequent polls so S/T is never billed twice for the same game.
2. db_manager line_value-aware deduplication: different line_values for same (match, book, market)
   never overwrite each other.
3. Physical isolation: shadow_st_proxy_ledger NEVER writes to paper_ledger / clv_settlements
   and NEVER affects drawdown / rolling CLV circuit breakers.
4. Integer-line Push settlement (status='PUSH', pnl_amt=0.0) & Anti-Fake-CLV guard:
   - Single snapshot only -> clv_pct IS NULL, close_tier='single_snapshot_no_close'.
   - Strictly later Pinnacle snapshot (captured_utc > entry_captured_utc) -> computes real CLV.
5. Weekly digest includes the isolated S/T proxy shadow summary line with valid CLV count.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import pytest

from src.input.db_manager import (
    get_connection,
    init_db,
    load_latest_snapshot_cache,
    load_settings,
    update_match_result,
    upsert_match,
    upsert_odds_snapshots_dedup,
)
from src.input.odds_collector import OddsCollector, to_utc_iso
from src.output.daily_digest import build_daily_digest
from src.output.ledger_and_risk import get_rolling_clv, get_rolling_drawdown
from src.output.shadow_ledger import (
    ensure_shadow_tables,
    record_st_proxy_shadow_for_match,
    settle_st_proxy_shadow_ledger,
)

ROOT_DIR = Path(__file__).resolve().parents[1]


def test_plan_a_two_tier_gating_and_once_per_match_st_dedup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_file = tmp_path / "gate_test.db"
    collector = OddsCollector(settings_path=ROOT_DIR / "config" / "settings.yaml", db_path=db_file)
    now = datetime.now(timezone.utc)
    calls: list[list[str] | None] = []

    def fake_fetch_odds(sport_key: str, markets_override=None):
        calls.append(list(markets_override) if markets_override is not None else ["h2h"])
        return [], {"remaining": "450", "used": "50"}

    monkeypatch.setattr(collector, "fetch_odds", fake_fetch_odds)

    # 1) Game at T-90m (> 30m gate): MUST skip /odds (0 credits), but sync schedule to matches
    def fake_events_far(sport_key: str):
        collector.last_remaining_credits = 450
        return [
            {
                "id": "g_far",
                "commence_time": to_utc_iso(now + timedelta(minutes=90)),
                "home_team": "Boston Celtics",
                "away_team": "Miami Heat",
            }
        ], {"remaining": "450", "used": "50"}

    monkeypatch.setattr(collector, "fetch_events", fake_events_far)
    collector.poll_once()
    assert len(calls) == 0

    conn = get_connection(db_file)
    try:
        m_row = conn.execute("SELECT match_id FROM matches WHERE match_id='g_far'").fetchone()
        assert m_row is not None
    finally:
        conn.close()

    # 2) Game at T-15m (within 5..25m): first poll MUST attach spreads & totals
    def fake_events_near(sport_key: str):
        collector.last_remaining_credits = 450
        return [
            {
                "id": "g_near",
                "commence_time": to_utc_iso(now + timedelta(minutes=15)),
                "home_team": "Los Angeles Lakers",
                "away_team": "Denver Nuggets",
            }
        ], {"remaining": "450", "used": "50"}

    monkeypatch.setattr(collector, "fetch_events", fake_events_near)
    collector.poll_once()
    assert len(calls) == 1
    assert set(calls[0]) == {"h2h", "spreads", "totals"}

    # 3) Second poll for SAME game g_near (still in 5..25m): MUST NOT re-attach spreads/totals!
    collector.poll_once()
    assert len(calls) == 2
    assert calls[1] == ["h2h"]


def test_db_manager_line_value_aware_dedup(tmp_path: Path) -> None:
    db_file = tmp_path / "dedup_line.db"
    init_db(db_file)
    conn = get_connection(db_file)
    try:
        upsert_match(
            conn,
            {
                "match_id": "m_dedup",
                "league": "basketball_nba",
                "season": "2026-27",
                "tipoff_utc": "2026-12-15T02:00:00Z",
                "home_team": "Boston Celtics",
                "away_team": "Miami Heat",
            },
        )
        cache = load_latest_snapshot_cache(conn)
        snaps_1 = [
            {
                "match_id": "m_dedup",
                "captured_utc": "2026-12-15T01:40:00Z",
                "last_seen_utc": "2026-12-15T01:40:00Z",
                "mins_to_tipoff": 20.0,
                "bookmaker": "pinnacle",
                "book_tier": "sharp",
                "market_type": "spreads",
                "line_value": -4.5,
                "odds_home": 1.95,
                "odds_away": 1.95,
                "is_suspended": 0,
            },
            {
                "match_id": "m_dedup",
                "captured_utc": "2026-12-15T01:40:00Z",
                "last_seen_utc": "2026-12-15T01:40:00Z",
                "mins_to_tipoff": 20.0,
                "bookmaker": "pinnacle",
                "book_tier": "sharp",
                "market_type": "spreads",
                "line_value": -5.0,
                "odds_home": 2.02,
                "odds_away": 1.88,
                "is_suspended": 0,
            },
        ]
        r1 = upsert_odds_snapshots_dedup(conn, snaps_1, cache, poll_interval_minutes=20.0)
        assert r1["inserted"] == 2

        # Same quotes 15m later -> both UPDATE last_seen_utc independently without overwriting each other
        snaps_2 = [dict(s, captured_utc="2026-12-15T01:55:00Z", last_seen_utc="2026-12-15T01:55:00Z", mins_to_tipoff=5.0) for s in snaps_1]
        r2 = upsert_odds_snapshots_dedup(conn, snaps_2, cache, poll_interval_minutes=20.0)
        assert r2["inserted"] == 0
        assert r2["updated"] == 2
        conn.commit()
    finally:
        conn.close()


def test_st_proxy_shadow_isolation_push_and_anti_fake_clv(tmp_path: Path) -> None:
    db_file = tmp_path / "st_shadow.db"
    init_db(db_file)
    cfg = load_settings(ROOT_DIR / "config" / "settings.yaml")
    conn = get_connection(db_file)
    try:
        ensure_shadow_tables(conn)
        tip_iso = "2026-12-15T02:00:00Z"
        entry_iso = "2026-12-15T01:45:00Z"
        later_close_iso = "2026-12-15T01:58:00Z"

        # Match 1: Integer spread PUSH (-4.0, score 110-106) + NO later snapshot -> anti-fake-CLV guard!
        upsert_match(
            conn,
            {
                "match_id": "m_push_single",
                "league": "basketball_nba",
                "season": "2026-27",
                "tipoff_utc": tip_iso,
                "home_team": "Boston Celtics",
                "away_team": "Miami Heat",
            },
        )
        # Match 2: Totals WON (Over 224.5, score 120-110=230) + strictly later Pinnacle close -> valid CLV!
        upsert_match(
            conn,
            {
                "match_id": "m_won_close",
                "league": "basketball_nba",
                "season": "2026-27",
                "tipoff_utc": tip_iso,
                "home_team": "Los Angeles Lakers",
                "away_team": "Denver Nuggets",
            },
        )

        # Insert entry snapshots into odds_snapshots
        conn.executemany(
            """
            INSERT INTO odds_snapshots (
                match_id, captured_utc, last_seen_utc, mins_to_tipoff,
                bookmaker, book_tier, market_type, line_value, odds_home, odds_away, is_suspended
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0)
            """,
            [
                # m_push_single: ONLY entry snapshot at 01:45 (Pinnacle -5.5 vs Unibet lagging at -4.0)
                ("m_push_single", entry_iso, entry_iso, 15.0, "pinnacle", "sharp", "spreads", -5.5, 1.95, 1.95),
                ("m_push_single", entry_iso, entry_iso, 15.0, "unibet", "soft", "spreads", -4.0, 1.95, 1.95),
                # m_won_close: entry snapshot at 01:45 + strictly later close at 01:58
                ("m_won_close", entry_iso, entry_iso, 15.0, "pinnacle", "sharp", "totals", 226.0, 1.95, 1.95),
                ("m_won_close", entry_iso, entry_iso, 15.0, "unibet", "soft", "totals", 224.5, 1.95, 1.95),
                ("m_won_close", later_close_iso, later_close_iso, 2.0, "pinnacle", "sharp", "totals", 224.5, 1.82, 2.08),
            ],
        )
        conn.commit()

        # Record shadow proxy bets
        df_m1 = pd.read_sql_query("SELECT * FROM odds_snapshots WHERE match_id='m_push_single'", conn)
        ok1 = record_st_proxy_shadow_for_match(
            conn,
            match_id="m_push_single",
            tipoff_utc=tip_iso,
            recorded_utc=entry_iso,
            mins_to_tipoff=15.0,
            home_team="Boston Celtics",
            away_team="Miami Heat",
            online_market_df=df_m1,
            market_type="spreads",
        )
        assert ok1 is True

        df_m2 = pd.read_sql_query(
            "SELECT * FROM odds_snapshots WHERE match_id='m_won_close' AND captured_utc = ?",
            conn,
            params=(entry_iso,),
        )
        ok2 = record_st_proxy_shadow_for_match(
            conn,
            match_id="m_won_close",
            tipoff_utc=tip_iso,
            recorded_utc=entry_iso,
            mins_to_tipoff=15.0,
            home_team="Los Angeles Lakers",
            away_team="Denver Nuggets",
            online_market_df=df_m2,
            market_type="totals",
        )
        assert ok2 is True

        # PHYSICAL ISOLATION CHECK: paper_ledger & clv_settlements MUST remain 100% empty!
        assert conn.execute("SELECT COUNT(*) FROM paper_ledger").fetchone()[0] == 0
        assert conn.execute("SELECT COUNT(*) FROM clv_settlements").fetchone()[0] == 0
        assert get_rolling_drawdown(conn, 10000.0) == 0.0
        assert get_rolling_clv(conn, window=100, min_samples=100) == 0.0

        # Settle final scores
        update_match_result(conn, "m_push_single", 110, 106)  # 110 + (-4.0) == 106 -> PUSH!
        update_match_result(conn, "m_won_close", 120, 110)    # 230 > 224.5 -> Over WON!
        conn.commit()

        n_settled = settle_st_proxy_shadow_ledger(conn)
        assert n_settled == 2

        r1 = conn.execute(
            "SELECT * FROM shadow_st_proxy_ledger WHERE match_id='m_push_single'"
        ).fetchone()
        assert r1["status"] == "PUSH"
        assert r1["pnl_amt"] == pytest.approx(0.0)
        assert r1["clv_pct"] is None
        assert r1["p_close_devig"] is None
        assert r1["close_tier"] == "single_snapshot_no_close"

        r2 = conn.execute(
            "SELECT * FROM shadow_st_proxy_ledger WHERE match_id='m_won_close'"
        ).fetchone()
        assert r2["status"] == "WON"
        assert r2["pnl_amt"] == pytest.approx(95.0)
        assert r2["close_tier"] == "exact_close"
        assert r2["clv_pct"] is not None and r2["clv_pct"] > 0.0

        # Weekly digest check: includes S/T proxy summary line with valid CLV count (1/2)
        _, body = build_daily_digest(conn, cfg, now_utc=datetime(2026, 12, 15, 11, 10, tzinfo=timezone.utc))
        assert "让分/大小分代理影子" in body
        assert "1胜0负1走" in body
        assert "(1/2)" in body
    finally:
        conn.close()
