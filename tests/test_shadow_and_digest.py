"""
tests/test_shadow_and_digest.py — Mode 2 Shadow Ledger Isolation, Daily Digest Dedup & Push Window Tests.

Verifies:
1. shadow_daily_ledger is 100% isolated from paper_ledger, daily exposure, drawdown & CLV circuit breakers.
2. Weekly Saturday 19:00 Beijing digest fires strictly ONCE per target Saturday (daily_digest_sent_date).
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
from src.output.daily_digest import (
    build_daily_digest,
    compute_collector_health_24h,
    maybe_send_daily_digest,
)
from src.output.ledger_and_risk import (
    get_daily_exposure_pct,
    get_rolling_clv,
    get_rolling_drawdown,
)
from src.output.shadow_ledger import (
    export_daily_review_csv,
    record_collector_run,
    record_shadow_tiers_for_match,
    set_kv_state,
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
        # Friday 19:07 Beijing Time (2026-12-18 11:07 UTC, weekday=4) -> NOT Saturday, MUST NOT send
        t_fri = datetime(2026, 12, 18, 11, 7, 0, tzinfo=timezone.utc)
        assert maybe_send_daily_digest(conn, cfg, now_utc=t_fri) is False
        assert len(sent_calls) == 0

        # Saturday 18:30 Beijing Time (2026-12-19 10:30 UTC, weekday=5) -> too early (< 19:00 BJ), MUST NOT send
        t_sat_early = datetime(2026, 12, 19, 10, 30, 0, tzinfo=timezone.utc)
        assert maybe_send_daily_digest(conn, cfg, now_utc=t_sat_early) is False
        assert len(sent_calls) == 0

        # Saturday 19:07 Beijing Time (2026-12-19 11:07 UTC) -> fires ONCE
        t_sat_1907 = datetime(2026, 12, 19, 11, 7, 0, tzinfo=timezone.utc)
        assert maybe_send_daily_digest(conn, cfg, now_utc=t_sat_1907) is True
        assert len(sent_calls) == 1
        assert "NBA周报" in sent_calls[0][0]
        assert "【近7日结算复盘" in sent_calls[0][1]
        assert "【明日赛程与三色状态" in sent_calls[0][1]

        # Saturday 19:27 Beijing Time (2026-12-19 11:27 UTC) same Saturday -> MUST NOT send again!
        t_sat_1927 = datetime(2026, 12, 19, 11, 27, 0, tzinfo=timezone.utc)
        assert maybe_send_daily_digest(conn, cfg, now_utc=t_sat_1927) is False
        assert len(sent_calls) == 1

        # Sunday 19:07 Beijing Time (2026-12-20 11:07 UTC, weekday=6) -> NOT Saturday, MUST NOT send
        t_sun = datetime(2026, 12, 20, 11, 7, 0, tzinfo=timezone.utc)
        assert maybe_send_daily_digest(conn, cfg, now_utc=t_sun) is False
        assert len(sent_calls) == 1

        # Next Saturday 19:07 Beijing Time (2026-12-26 11:07 UTC) -> fires once for new week
        t_next_sat = datetime(2026, 12, 26, 11, 7, 0, tzinfo=timezone.utc)
        assert maybe_send_daily_digest(conn, cfg, now_utc=t_next_sat) is True
        assert len(sent_calls) == 2

        # Week 3 Saturday with heavily delayed GitHub Actions cron (2027-01-02 22:15 BJ = 14:15 UTC) -> MUST STILL fire once
        t_sat_delayed = datetime(2027, 1, 2, 14, 15, 0, tzinfo=timezone.utc)
        assert maybe_send_daily_digest(conn, cfg, now_utc=t_sat_delayed) is True
        assert len(sent_calls) == 3

        # Week 3 Saturday later batch (23:30 BJ = 15:30 UTC) -> MUST NOT send again on same Saturday
        t_sat_delayed_dup = datetime(2027, 1, 2, 15, 30, 0, tzinfo=timezone.utc)
        assert maybe_send_daily_digest(conn, cfg, now_utc=t_sat_delayed_dup) is False
        assert len(sent_calls) == 3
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


def test_collector_health_aggregation_and_anomaly_red_alert(tmp_path: Path) -> None:
    """
    Verify 24h cloud collector health aggregation and automatic 🔴 red-flagging
    when new_snapshots == 0, ERROR runs > 0, Pinnacle missing, or API credits <= 50.
    """
    cfg = load_settings(ROOT_DIR / "config" / "settings.yaml")
    db_file = tmp_path / "health_check.db"
    init_db(db_file)
    now_utc = datetime(2026, 12, 19, 11, 7, 0, tzinfo=timezone.utc)  # Saturday 19:07 Beijing Time

    conn = get_connection(db_file)
    try:
        # Case 1: Empty DB (0 snapshots in 7d) -> MUST trigger 🔴 alert at top and in health section
        title_empty, body_empty = build_daily_digest(conn, cfg, now_utc=now_utc)
        assert "🔴" in title_empty
        assert "【☁️ 云端抓取体检｜过去 7 天】" in body_empty
        assert "7天新增快照为0" in body_empty

        # Case 2: Healthy 7d runs + 1 finished match backfilled + 1 tomorrow upcoming match
        upsert_match(
            conn,
            {
                "match_id": "m_finished",
                "league": "basketball_nba",
                "season": "2026-27",
                "tipoff_utc": "2026-12-19T02:00:00Z",  # 2026-12-19 10:00 BJ (Saturday morning, finished)
                "home_team": "Boston Celtics",
                "away_team": "Miami Heat",
                "home_score": 112,
                "away_score": 104,
                "home_win": 1,
            },
        )
        upsert_match(
            conn,
            {
                "match_id": "m_tomorrow",
                "league": "basketball_nba",
                "season": "2026-27",
                "tipoff_utc": "2026-12-20T03:00:00Z",  # 2026-12-20 11:00 BJ (Sunday morning, upcoming)
                "home_team": "Los Angeles Lakers",
                "away_team": "Golden State Warriors",
            },
        )
        cap_7d = "2026-12-19T00:47:00Z"  # 12-19 08:47 BJ
        insert_odds_snapshots(
            conn,
            [
                {
                    "match_id": "m_tomorrow",
                    "captured_utc": cap_7d,
                    "last_seen_utc": cap_7d,
                    "mins_to_tipoff": 1573.0,
                    "bookmaker": "pinnacle",
                    "book_tier": "sharp",
                    "market_type": "h2h",
                    "line_value": None,
                    "odds_home": 1.85,
                    "odds_away": 2.05,
                    "is_suspended": 0,
                },
                {
                    "match_id": "m_tomorrow",
                    "captured_utc": cap_7d,
                    "last_seen_utc": cap_7d,
                    "mins_to_tipoff": 1573.0,
                    "bookmaker": "bet365",
                    "book_tier": "soft",
                    "market_type": "h2h",
                    "line_value": None,
                    "odds_home": 1.88,
                    "odds_away": 1.98,
                    "is_suspended": 0,
                },
            ],
        )
        record_collector_run(
            conn,
            run_utc=cap_7d,
            events_found=6,
            matches_with_odds=1,
            new_snapshots=2,
            api_credits_remaining=420,
            status="OK",
        )
        set_kv_state(conn, "last_backfill_status", "OK")
        conn.commit()

        h_ok = compute_collector_health_24h(conn, cfg, now_utc=now_utc, window_hours=168)
        assert h_ok["ok_runs_24h"] == 1
        assert h_ok["matches_24h"] == 1
        assert h_ok["pin_matches_24h"] == 1
        assert h_ok["avg_books_24h"] == pytest.approx(2.0)
        assert h_ok["new_snaps_24h"] == 2
        assert h_ok["latest_bj_hm"] == "12-19 08:47"
        assert h_ok["yest_backfilled"] == 1 and h_ok["yest_total"] == 1
        assert h_ok["anomalies"] == []

        title_ok, body_ok = build_daily_digest(conn, cfg, now_utc=now_utc)
        assert "📊 NBA周报" in title_ok
        assert "🔴" not in title_ok
        assert "🟢 过去7天运行正常" in body_ok
        # Strictly 4 content lines under the health header
        health_part = body_ok.split("【☁️ 云端抓取体检｜过去 7 天】\n", 1)[1]
        assert len(health_part.splitlines()) == 4

        # Case 3: Inject ERROR run + low credits (<=50) + match missing Pinnacle -> 🔴 in top & health section
        upsert_match(
            conn,
            {
                "match_id": "m_no_pin",
                "league": "basketball_nba",
                "season": "2026-27",
                "tipoff_utc": "2026-12-20T04:00:00Z",
                "home_team": "Denver Nuggets",
                "away_team": "Phoenix Suns",
            },
        )
        insert_odds_snapshots(
            conn,
            [
                {
                    "match_id": "m_no_pin",
                    "captured_utc": "2026-12-19T00:55:00Z",
                    "last_seen_utc": "2026-12-19T00:55:00Z",
                    "mins_to_tipoff": 1625.0,
                    "bookmaker": "bet365",
                    "book_tier": "soft",
                    "market_type": "h2h",
                    "line_value": None,
                    "odds_home": 1.90,
                    "odds_away": 1.95,
                    "is_suspended": 0,
                }
            ],
        )
        record_collector_run(
            conn,
            run_utc="2026-12-19T01:00:00Z",
            events_found=0,
            matches_with_odds=0,
            new_snapshots=0,
            api_credits_remaining=45,
            status="ERROR",
            error_msg="Timeout",
        )
        conn.commit()

        title_bad, body_bad = build_daily_digest(conn, cfg, now_utc=now_utc)
        assert "🔴 NBA周报预警" in title_bad
        assert "🔴【云端抓取异常】" in body_bad
        assert "采集报错1次" in body_bad
        assert "Pinnacle缺失1场" in body_bad
        assert "API余量仅45/500" in body_bad
        assert "🔴 剩余额度与预警" in body_bad
    finally:
        conn.close()
