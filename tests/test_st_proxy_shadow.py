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
from src.output.notifier import (
    format_st_proxy_card_message,
    record_sent_st_proxy_card,
    should_send_st_proxy_card,
)
from src.output.shadow_ledger import (
    ensure_shadow_tables,
    export_st_proxy_review_csv,
    get_st_proxy_bankroll,
    log_st_proxy_slippage,
    record_st_proxy_shadow_for_match,
    record_st_proxy_shadow_with_detail,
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

        # Weekly digest check: includes S/T proxy summary line with valid CLV count (1/2) and per-bet details
        _, body = build_daily_digest(conn, cfg, now_utc=datetime(2026, 12, 15, 11, 10, tzinfo=timezone.utc))
        assert "让分/大小分二号模拟盘" in body
        assert "1胜0负1走" in body
        assert "(1/2)" in body
        assert "平推" in body and "凯利" in body
        assert "➖走" in body and "✅赢" in body
    finally:
        conn.close()


def test_st_proxy_migration_kelly_caps_push_dedup_csv_and_slippage(tmp_path: Path) -> None:
    """Verify backward-compatible ALTER TABLE migration, Account #2 Kelly caps, push dedup, CSV export & slippage."""
    db_file = tmp_path / "legacy_st_shadow.db"
    init_db(db_file)
    conn = get_connection(db_file)
    try:
        # 1) Create LEGACY shadow_st_proxy_ledger WITHOUT new Kelly/slippage columns & insert an old row
        conn.execute(
            """
            CREATE TABLE shadow_st_proxy_ledger (
                match_id           TEXT NOT NULL,
                market_type        TEXT NOT NULL,
                tipoff_utc         TEXT NOT NULL,
                recorded_utc       TEXT NOT NULL,
                entry_captured_utc TEXT NOT NULL,
                mins_to_tipoff     REAL NOT NULL,
                home_team          TEXT NOT NULL,
                away_team          TEXT NOT NULL,
                pin_main_line      REAL NOT NULL,
                soft_main_line     REAL NOT NULL,
                side               TEXT NOT NULL,
                target_book        TEXT NOT NULL,
                p_proxy            REAL NOT NULL,
                sigma_used         REAL NOT NULL,
                odds_recorded      REAL NOT NULL,
                ev_recorded        REAL NOT NULL,
                stake_amt          REAL NOT NULL,
                status             TEXT NOT NULL DEFAULT 'OPEN',
                pnl_amt            REAL,
                p_close_devig      REAL,
                clv_pct            REAL,
                close_tier         TEXT,
                PRIMARY KEY (match_id, market_type)
            );
            """
        )
        conn.commit()

        # Migration MUST add all 7 new columns cleanly without dropping existing table
        ensure_shadow_tables(conn)
        cols = {str(r[1]) for r in conn.execute("PRAGMA table_info(shadow_st_proxy_ledger)").fetchall()}
        for req_col in (
            "kelly_stake_pct",
            "kelly_stake_amt",
            "kelly_pnl_amt",
            "bankroll_after",
            "actual_odds",
            "slippage_bps",
            "logged_at_utc",
        ):
            assert req_col in cols

        # 2) Account #2 daily Kelly cap (<= 8.0%) & single cap (<= 1.5%) across 12 matches on same UTC day
        tip_iso = "2026-12-16T02:00:00Z"
        entry_iso = "2026-12-16T01:45:00Z"
        kelly_stakes = []
        for idx in range(12):
            mid = f"cap_m_{idx}"
            upsert_match(
                conn,
                {
                    "match_id": mid,
                    "league": "basketball_nba",
                    "season": "2026-27",
                    "tipoff_utc": tip_iso,
                    "home_team": "Boston Celtics",
                    "away_team": "Miami Heat",
                },
            )
            df_snap = pd.DataFrame(
                [
                    {
                        "captured_utc": entry_iso,
                        "bookmaker": "pinnacle",
                        "book_tier": "sharp",
                        "line_value": -5.5,
                        "odds_home": 1.95,
                        "odds_away": 1.95,
                    },
                    {
                        "captured_utc": entry_iso,
                        "bookmaker": "unibet",
                        "book_tier": "soft",
                        "line_value": -4.0,
                        "odds_home": 1.95,
                        "odds_away": 1.95,
                    },
                ]
            )
            rec = record_st_proxy_shadow_with_detail(
                conn,
                match_id=mid,
                tipoff_utc=tip_iso,
                recorded_utc=entry_iso,
                mins_to_tipoff=15.0,
                home_team="Boston Celtics",
                away_team="Miami Heat",
                online_market_df=df_snap,
                market_type="spreads",
            )
            assert rec is not None
            assert rec["kelly_stake_pct"] <= 0.015 + 1e-9
            kelly_stakes.append(rec["kelly_stake_amt"])

        # 12 matches * ~78元 would exceed 900元, MUST be hard-capped at 8.0% (= 800.0 on 10,000 bankroll)
        assert sum(kelly_stakes) <= 800.0 + 1e-6
        assert kelly_stakes[-1] == pytest.approx(0.0, abs=1e-6)  # 12th bet clamped to 0.0 after 8% cap hit

        # 3) Dedicated realtime push template & (match_id, market_type) dedup
        title, body = format_st_proxy_card_message(
            market_type="spreads",
            home_team="Boston Celtics",
            away_team="Miami Heat",
            side="home",
            soft_main_line=-4.0,
            pin_main_line=-5.5,
            target_book="unibet",
            mins_to_tipoff=15.0,
            alert_odds=1.95,
            ev=0.045,
            kelly_stake_amt=150.0,
            kelly_stake_pct=0.015,
        )
        assert "📐 让分模拟" in title
        assert len(body.splitlines()) == 4
        assert should_send_st_proxy_card(conn, "cap_m_0", "spreads") is True
        record_sent_st_proxy_card(conn, "cap_m_0", "spreads", "unibet", 1.95, 0.045)
        assert should_send_st_proxy_card(conn, "cap_m_0", "spreads") is False
        assert should_send_st_proxy_card(conn, "cap_m_0", "totals") is True  # Different market allowed

        # 4) Slippage logging & CSV export
        slip = log_st_proxy_slippage(conn, "cap_m_0", "spreads", 1.91)
        assert slip["actual_odds"] == pytest.approx(1.91)
        assert slip["slippage_bps"] > 0.0

        csv_out = export_st_proxy_review_csv(conn, tmp_path / "st_review.csv")
        assert csv_out.exists()
        df_csv = pd.read_csv(csv_out)
        assert len(df_csv) == 12
        assert "kelly_stake_amt" in df_csv.columns and "slippage_bps" in df_csv.columns

        # 5) Settlement updates Account #2 bankroll independently of H2H paper_ledger
        update_match_result(conn, "cap_m_0", 120, 105)
        conn.commit()
        assert settle_st_proxy_shadow_ledger(conn) == 1
        assert get_st_proxy_bankroll(conn) > 10000.0
        assert conn.execute("SELECT COUNT(*) FROM paper_ledger").fetchone()[0] == 0
    finally:
        conn.close()
