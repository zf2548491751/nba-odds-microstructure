"""
tests/test_shadow_and_digest.py — Mode 2 Shadow Ledger Isolation, Daily Digest Dedup & Push Window Tests.

Verifies:
1. shadow_daily_ledger is 100% isolated from paper_ledger, daily exposure, drawdown & CLV circuit breakers.
2. Daily 09:00 AM Beijing digest fires strictly ONCE per Beijing calendar day (daily_digest_sent_date).
3. Mode 2 realtime push strictly fires ONLY for 🟢 GREEN within 5..180 min before tipoff
   (NEVER pushes outside 5..180m, NEVER pushes BLUE or PURPLE realtime).
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import pytest

from scripts.run_live_scanner import scan_once
from src.input.db_manager import (
    get_connection,
    init_db,
    insert_odds_snapshots,
    load_settings,
    upsert_match,
)
from src.input.odds_collector import to_utc_iso
from src.output.daily_digest import build_daily_digest, maybe_send_daily_digest
from src.output.ledger_and_risk import (
    get_daily_exposure_pct,
    get_rolling_clv,
    get_rolling_drawdown,
)
from src.output.shadow_ledger import (
    export_daily_review_csv,
    record_shadow_tiers_for_match,
    settle_shadow_ledger,
)

ROOT_DIR = Path(__file__).resolve().parents[1]


def test_shadow_ledger_100pct_isolated_from_main_ledger_and_circuit_breaker(tmp_path: Path) -> None:
    cfg = load_settings(ROOT_DIR / "config" / "settings.yaml")
    db_file = tmp_path / "shadow_iso.db"
    init_db(db_file)
    conn = get_connection(db_file)
    try:
        # Seed 2 finished games where home lost, record huge virtual losses in shadow_daily_ledger
        for i in range(2):
            mid = f"m_iso_{i}"
            upsert_match(
                conn,
                {
                    "match_id": mid,
                    "league": "basketball_nba",
                    "season": "2026-27",
                    "tipoff_utc": "2026-12-15T01:00:00Z",
                    "home_team": "Boston Celtics",
                    "away_team": "Los Angeles Lakers",
                    "home_score": 95,
                    "away_score": 115,
                    "home_win": 0,
                },
            )
            insert_odds_snapshots(
                conn,
                [
                    {
                        "match_id": mid,
                        "captured_utc": "2026-12-15T00:58:00Z",
                        "last_seen_utc": "2026-12-15T00:58:00Z",
                        "mins_to_tipoff": 2.0,
                        "bookmaker": "pinnacle",
                        "book_tier": "sharp",
                        "market_type": "h2h",
                        "line_value": None,
                        "odds_home": 1.75,
                        "odds_away": 2.18,
                        "is_suspended": 0,
                    }
                ],
            )
            conn.commit()

            online = pd.DataFrame(
                [
                    {"bookmaker": "pinnacle", "book_tier": "sharp", "odds_home": 1.75, "odds_away": 2.18},
                    # EV on home = 0.555 * 1.95 - 1 = +8.2% -> GREEN + PURPLE
                    {"bookmaker": "bet365", "book_tier": "soft", "odds_home": 1.95 if i == 0 else 1.84, "odds_away": 1.90},
                ]
            )
            tiers = record_shadow_tiers_for_match(
                conn,
                match_id=mid,
                tipoff_utc="2026-12-15T01:00:00Z",
                recorded_utc="2026-12-15T00:30:00Z",
                mins_to_tipoff=30.0,
                home_team="Boston Celtics",
                away_team="Los Angeles Lakers",
                p_sharp_home=0.555,
                online_h2h=online,
                cfg=cfg,
            )
            assert "PURPLE" in tiers
            if i == 0:
                assert "GREEN" in tiers
            else:
                assert "BLUE" in tiers

        settled_cnt = settle_shadow_ledger(conn)
        assert settled_cnt == 4  # (PURPLE+GREEN) + (PURPLE+BLUE)

        # Verify CSV export works cleanly
        csv_out = export_daily_review_csv(conn, tmp_path / "daily_review_ledger.csv")
        assert csv_out.exists()
        df_csv = pd.read_csv(csv_out)
        assert len(df_csv) == 4
        assert set(df_csv["tier"]) == {"GREEN", "BLUE", "PURPLE"}

        # CRITICAL ISOLATION ASSERTIONS: main paper_ledger & circuit breaker metrics MUST remain untouched!
        main_cnt = conn.execute("SELECT COUNT(*) FROM paper_ledger").fetchone()[0]
        assert main_cnt == 0
        assert get_daily_exposure_pct(conn, "2026-12-15") == 0.0
        assert get_rolling_drawdown(conn, 10000.0) == 0.0
        assert get_rolling_clv(conn, window=100, min_samples=1) == 0.0
    finally:
        conn.close()


def test_daily_digest_strictly_once_per_beijing_day(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = load_settings(ROOT_DIR / "config" / "settings.yaml")
    db_file = tmp_path / "digest_dedup.db"
    init_db(db_file)

    sent_calls: list[tuple[str, str]] = []

    def fake_push(title: str, body: str, **kwargs):
        sent_calls.append((title, body))
        return {"pushplus": True}

    monkeypatch.setattr("src.output.daily_digest.dispatch_mobile_push", fake_push)

    conn = get_connection(db_file)
    try:
        # 08:30 Beijing Time (00:30 UTC) -> too early (< 09:00 BJ), MUST NOT send
        t_early = datetime(2026, 12, 15, 0, 30, 0, tzinfo=timezone.utc)
        assert maybe_send_daily_digest(conn, cfg, now_utc=t_early) is False
        assert len(sent_calls) == 0

        # 09:07 Beijing Time (01:07 UTC) -> fires ONCE
        t_907 = datetime(2026, 12, 15, 1, 7, 0, tzinfo=timezone.utc)
        assert maybe_send_daily_digest(conn, cfg, now_utc=t_907) is True
        assert len(sent_calls) == 1
        assert "【昨日结算复盘" in sent_calls[0][1]
        assert "【今日赛程与三色状态" in sent_calls[0][1]

        # 09:27 Beijing Time (01:27 UTC) same day -> MUST NOT send again!
        t_927 = datetime(2026, 12, 15, 1, 27, 0, tzinfo=timezone.utc)
        assert maybe_send_daily_digest(conn, cfg, now_utc=t_927) is False
        assert len(sent_calls) == 1

        # Next Beijing day 09:07 -> fires once for new day
        t_next = datetime(2026, 12, 16, 1, 7, 0, tzinfo=timezone.utc)
        assert maybe_send_daily_digest(conn, cfg, now_utc=t_next) is True
        assert len(sent_calls) == 2
    finally:
        conn.close()


def test_mode2_realtime_push_only_green_within_5_to_180_min(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_file = tmp_path / "rt_window.db"
    init_db(db_file)
    now = datetime.now(timezone.utc)

    # Seed 3 games:
    # 1) m_early: GREEN EV (+7%) but tipoff in 240 min (>180m) -> MUST NOT push realtime!
    # 2) m_blue:  tipoff in 30 min (in 5..180m) but BLUE EV (+1.5%) -> MUST NOT push realtime!
    # 3) m_green: tipoff in 30 min (in 5..180m) AND GREEN EV (+7%) -> MUST push realtime!
    conn = get_connection(db_file)
    try:
        specs = [
            ("m_early", 240.0, 2.15),  # p_sharp=0.50, odds=2.15 -> EV=+7.5%, outside 180m
            ("m_blue",  30.0,  2.03),  # p_sharp=0.50, odds=2.03 -> EV=+1.5% (BLUE), in 30m
            ("m_green", 30.0,  2.14),  # p_sharp=0.50, odds=2.14 -> EV=+7.0% (GREEN), in 30m
        ]
        for mid, mtt, soft_h in specs:
            tip_iso = to_utc_iso(now + timedelta(minutes=mtt))
            cap_iso = to_utc_iso(now - timedelta(seconds=20))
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
            insert_odds_snapshots(
                conn,
                [
                    {
                        "match_id": mid,
                        "captured_utc": cap_iso,
                        "last_seen_utc": cap_iso,
                        "mins_to_tipoff": mtt,
                        "bookmaker": "pinnacle",
                        "book_tier": "sharp",
                        "market_type": "h2h",
                        "line_value": None,
                        "odds_home": 1.95,
                        "odds_away": 1.95,
                        "is_suspended": 0,
                    },
                    {
                        "match_id": mid,
                        "captured_utc": cap_iso,
                        "last_seen_utc": cap_iso,
                        "mins_to_tipoff": mtt,
                        "bookmaker": "bet365",
                        "book_tier": "soft",
                        "market_type": "h2h",
                        "line_value": None,
                        "odds_home": soft_h,
                        "odds_away": 1.85,
                        "is_suspended": 0,
                    },
                ],
            )
        conn.commit()
    finally:
        conn.close()

    pushes: list[tuple[str, str]] = []

    def fake_rt_push(title: str, body: str, **kwargs):
        pushes.append((title, body))
        return {"pushplus": True}

    monkeypatch.setattr("scripts.run_live_scanner.dispatch_mobile_push", fake_rt_push)
    monkeypatch.setattr("scripts.run_live_scanner.maybe_send_daily_digest", lambda *a, **k: False)

    scan_once(settings_path=ROOT_DIR / "config" / "settings.yaml", db_path=db_file)

    # ONLY m_green (in 5..180m window AND GREEN tier) should have triggered a realtime mobile push!
    assert len(pushes) == 1
    assert "2.14" in pushes[0][1]
    assert "🟢 NBA信号" in pushes[0][0]

    # Verify shadow_daily_ledger recorded m_blue (BLUE+PURPLE) and m_green (GREEN+PURPLE), NOT m_early (>180m)
    conn2 = get_connection(db_file)
    try:
        rows = conn2.execute("SELECT match_id, tier FROM shadow_daily_ledger").fetchall()
        pairs = {(r["match_id"], r["tier"]) for r in rows}
        assert ("m_green", "GREEN") in pairs
        assert ("m_green", "PURPLE") in pairs
        assert ("m_blue", "BLUE") in pairs
        assert ("m_blue", "PURPLE") in pairs
        assert not any(mid == "m_early" for mid, _ in pairs)
    finally:
        conn2.close()
