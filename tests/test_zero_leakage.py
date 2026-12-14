"""
tests/test_zero_leakage.py — Zero-Leakage & Deduplication Invariant Tests.

Testing-Phase Patch Assertions:
1. 平盘去重不误判锁盘 (test_flat_quote_dedup_not_misclassified_as_suspended):
   A continuously flat quote deduplicated via UPDATE last_seen_utc remains active
   at decision times far beyond captured_utc + 15m, and is NEVER misclassified as
   suspended/stale (NaN).
2. 断档重现不跨区间续命 (test_outage_reappearance_no_cross_gap_lifeline_zero_leakage):
   When a bookmaker goes offline for > 1.8 * poll_interval and later reappears with
   identical odds, dedup MUST INSERT a new row rather than extending the pre-outage
   row's last_seen_utc. During the outage window, align_cross_book_panel MUST return
   NaN — and perturbing/adding post-outage future quotes MUST NEVER alter the outage
   decision-time output (strict zero future leakage).
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.input.cleaner import align_cross_book_panel, sanitize_snapshots
from src.input.db_manager import (
    get_connection,
    init_db,
    load_latest_snapshot_cache,
    load_snapshots_df,
    upsert_match,
    upsert_odds_snapshots_dedup,
)
from src.input.odds_collector import to_utc_iso
from src.process.microstructure import FEATURE_COLUMNS, build_features


def _seed_match(conn, match_id: str, tipoff_dt: datetime) -> None:
    upsert_match(
        conn,
        {
            "match_id": match_id,
            "league": "basketball_nba",
            "season": "2026-27",
            "tipoff_utc": to_utc_iso(tipoff_dt),
            "home_team": "Boston Celtics",
            "away_team": "Los Angeles Lakers",
        },
    )
    conn.commit()


def test_flat_quote_dedup_not_misclassified_as_suspended(tmp_path: Path) -> None:
    """
    平盘去重不误判锁盘：
    盘口连续 45 分钟（每 5 分钟轮询一次，共 10 次）报价完全不变 (1.95 / 1.95)：
    - 数据库应仅存 1 行（captured_utc=20:00, last_seen_utc=20:45），通过 UPDATE 续期；
    - 在决策时刻 as_of_utc=20:30（距离 captured_utc 已过去 30 分钟 > tolerance=15m）及 20:45，
      align_cross_book_panel 必须判定该盘口仍然活跃（odds_home == 1.95，而非 NaN）；
    - 且对齐结果的 last_seen_utc 不得超过 as_of_utc（无未来时间戳泄露）。
    """
    db_file = tmp_path / "flat_dedup.db"
    init_db(db_file)
    conn = get_connection(db_file)
    try:
        base_t = datetime(2026, 12, 14, 20, 0, 0, tzinfo=timezone.utc)
        tipoff_t = base_t + timedelta(hours=3)
        _seed_match(conn, "m_flat", tipoff_t)

        cache = load_latest_snapshot_cache(conn)
        poll_interval = 5.0  # 1.8 * 5 = 9.0 min max continuous gap

        total_inserted = 0
        total_updated = 0
        for step in range(10):  # 20:00, 20:05, ..., 20:45
            cap_t = base_t + timedelta(minutes=5 * step)
            mtt = (tipoff_t - cap_t).total_seconds() / 60.0
            res = upsert_odds_snapshots_dedup(
                conn,
                [
                    {
                        "match_id": "m_flat",
                        "captured_utc": to_utc_iso(cap_t),
                        "mins_to_tipoff": mtt,
                        "bookmaker": "pinnacle",
                        "book_tier": "sharp",
                        "market_type": "h2h",
                        "line_value": None,
                        "odds_home": 1.95,
                        "odds_away": 1.95,
                        "is_suspended": 0,
                    }
                ],
                latest_cache=cache,
                poll_interval_minutes=poll_interval,
                gap_multiplier=1.8,
            )
            conn.commit()
            total_inserted += res["inserted"]
            total_updated += res["updated"]

        assert total_inserted == 1
        assert total_updated == 9

        df_raw = load_snapshots_df(conn, match_id="m_flat")
        assert len(df_raw) == 1
        assert df_raw.iloc[0]["captured_utc"] == pd.Timestamp("2026-12-14T20:00:00Z")
        assert df_raw.iloc[0]["last_seen_utc"] == pd.Timestamp("2026-12-14T20:45:00Z")

        df_clean = sanitize_snapshots(df_raw)
        grid = pd.DataFrame(
            [
                {"match_id": "m_flat", "bookmaker": "pinnacle", "market_type": "h2h", "as_of_utc": "2026-12-14T20:30:00Z"},
                {"match_id": "m_flat", "bookmaker": "pinnacle", "market_type": "h2h", "as_of_utc": "2026-12-14T20:45:00Z"},
                {"match_id": "m_flat", "bookmaker": "pinnacle", "market_type": "h2h", "as_of_utc": "2026-12-14T21:05:00Z"},  # 20m after last_seen -> stale
            ]
        )

        aligned = align_cross_book_panel(df_clean, grid, tolerance_min=15)

        # At 20:30 (30m after captured_utc, well past 15m): MUST still be active (NOT NaN!)
        assert aligned.loc[0, "odds_home"] == pytest.approx(1.95)
        assert aligned.loc[0, "last_seen_utc"] <= pd.Timestamp("2026-12-14T20:30:00Z")

        # At 20:45: active
        assert aligned.loc[1, "odds_home"] == pytest.approx(1.95)
        assert aligned.loc[1, "last_seen_utc"] == pd.Timestamp("2026-12-14T20:45:00Z")

        # At 21:05 (20m after last_seen 20:45 > 15m tolerance): stale -> NaN
        assert pd.isna(aligned.loc[2, "odds_home"])
    finally:
        conn.close()


def test_outage_reappearance_no_cross_gap_lifeline_zero_leakage(tmp_path: Path) -> None:
    """
    断档重现不跨区间续命（零未来函数泄露）：
    - 轮询间隔 5 分钟（连续存活阈值 1.8 * 5 = 9 分钟）；
    - 20:00、20:05 正常报价 (1.95 / 1.95) -> 1 行，last_seen_utc=20:05；
    - 20:10~20:25 期间盘口断档消失；
    - 20:30 盘口以完全相同的赔率 (1.95 / 1.95) 恢复出现（间隔 25m > 9m）：
      必须 INSERT 新行（captured_utc=20:30），严禁把 20:00 那行的 last_seen_utc 跨区间改写到 20:30！
    - 在断档期决策时刻 as_of_utc=20:25（tolerance=15m，20:05 < 20:10）：
      align_cross_book_panel 必须返回 NaN；且无论 20:30 之后如何新增/篡改未来行情，
      20:25 时刻的输出完全不变（严格零泄露）。
    """
    db_file = tmp_path / "outage_dedup.db"
    init_db(db_file)
    conn = get_connection(db_file)
    try:
        base_t = datetime(2026, 12, 14, 20, 0, 0, tzinfo=timezone.utc)
        tipoff_t = base_t + timedelta(hours=3)
        _seed_match(conn, "m_outage", tipoff_t)

        cache = load_latest_snapshot_cache(conn)
        poll_interval = 5.0

        def _push(minute_offset: int, odds_h: float = 1.95, odds_a: float = 1.95) -> dict[str, int]:
            cap_t = base_t + timedelta(minutes=minute_offset)
            mtt = (tipoff_t - cap_t).total_seconds() / 60.0
            r = upsert_odds_snapshots_dedup(
                conn,
                [
                    {
                        "match_id": "m_outage",
                        "captured_utc": to_utc_iso(cap_t),
                        "mins_to_tipoff": mtt,
                        "bookmaker": "bet365",
                        "book_tier": "soft",
                        "market_type": "h2h",
                        "line_value": None,
                        "odds_home": odds_h,
                        "odds_away": odds_a,
                        "is_suspended": 0,
                    }
                ],
                latest_cache=cache,
                poll_interval_minutes=poll_interval,
                gap_multiplier=1.8,
            )
            conn.commit()
            return r

        # Pre-outage: 20:00 (INSERT) and 20:05 (UPDATE)
        assert _push(0) == {"inserted": 1, "updated": 0, "dropped_live": 0}
        assert _push(5) == {"inserted": 0, "updated": 1, "dropped_live": 0}

        grid_during_outage = pd.DataFrame(
            [{"match_id": "m_outage", "bookmaker": "bet365", "market_type": "h2h", "as_of_utc": "2026-12-14T20:25:00Z"}]
        )
        # Baseline alignment at 20:25 BEFORE any post-outage future data exists
        df_before_future = sanitize_snapshots(load_snapshots_df(conn, match_id="m_outage"))
        aligned_before = align_cross_book_panel(df_before_future, grid_during_outage, tolerance_min=15)
        assert pd.isna(aligned_before.loc[0, "odds_home"])

        # Post-outage reappearance at 20:30 with IDENTICAL odds (gap=25m > 9m) -> MUST INSERT new row!
        assert _push(30, 1.95, 1.95) == {"inserted": 1, "updated": 0, "dropped_live": 0}
        assert _push(35, 1.95, 1.95) == {"inserted": 0, "updated": 1, "dropped_live": 0}

        df_after_future = load_snapshots_df(conn, match_id="m_outage")
        assert len(df_after_future) == 2
        assert df_after_future.iloc[0]["captured_utc"] == pd.Timestamp("2026-12-14T20:00:00Z")
        assert df_after_future.iloc[0]["last_seen_utc"] == pd.Timestamp("2026-12-14T20:05:00Z")
        assert df_after_future.iloc[1]["captured_utc"] == pd.Timestamp("2026-12-14T20:30:00Z")
        assert df_after_future.iloc[1]["last_seen_utc"] == pd.Timestamp("2026-12-14T20:35:00Z")

        # Alignment at 20:25 AFTER future reappearance exists -> MUST STILL BE NaN (zero future leakage!)
        aligned_after = align_cross_book_panel(
            sanitize_snapshots(df_after_future), grid_during_outage, tolerance_min=15
        )
        assert pd.isna(aligned_after.loc[0, "odds_home"])
        assert pd.isna(aligned_after.loc[0, "last_seen_utc"])

        # Alignment at 20:32 (after reappearance) -> active again with 1.95
        grid_after_recovery = pd.DataFrame(
            [{"match_id": "m_outage", "bookmaker": "bet365", "market_type": "h2h", "as_of_utc": "2026-12-14T20:32:00Z"}]
        )
        aligned_recovered = align_cross_book_panel(
            sanitize_snapshots(df_after_future), grid_after_recovery, tolerance_min=15
        )
        assert aligned_recovered.loc[0, "odds_home"] == pytest.approx(1.95)
        assert aligned_recovered.loc[0, "last_seen_utc"] == pd.Timestamp("2026-12-14T20:32:00Z")
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# Step 2 Mandatory Gate: Pure Function build_features() Future Perturbation Test
# ---------------------------------------------------------------------------

def _build_synthetic_match_snapshots() -> tuple[pd.DataFrame, pd.Timestamp]:
    """
    Create a realistic multi-book, multi-market NBA pre-game snapshot history
    spanning T-270m to T-5m, with as_of_utc = T-30m.
    """
    tipoff = pd.Timestamp("2026-12-15T01:00:00Z")
    as_of = tipoff - pd.Timedelta(minutes=30)  # 00:30:00Z

    rows: list[dict] = []

    def add_row(
        mins_before_tip: float,
        book: str,
        tier: str,
        mkt: str,
        oh: float,
        oa: float,
        line: float | None = None,
        last_seen_mins_before_tip: float | None = None,
        is_susp: int = 0,
    ) -> None:
        cap = tipoff - pd.Timedelta(minutes=mins_before_tip)
        ls = tipoff - pd.Timedelta(minutes=last_seen_mins_before_tip if last_seen_mins_before_tip is not None else mins_before_tip)
        rows.append(
            {
                "match_id": "nba_syn_leak_01",
                "captured_utc": cap,
                "last_seen_utc": ls,
                "mins_to_tipoff": mins_before_tip,
                "bookmaker": book,
                "book_tier": tier,
                "market_type": mkt,
                "line_value": line,
                "odds_home": oh,
                "odds_away": oa,
                "is_suspended": is_susp,
            }
        )

    # Sharp Pinnacle H2H timeline (T-270m -> T-5m, crossing as_of=T-30m)
    add_row(270, "pinnacle", "sharp", "h2h", 1.95, 1.95)  # Open
    add_row(95,  "pinnacle", "sharp", "h2h", 2.02, 1.88, last_seen_mins_before_tip=88)  # T-90m (as_of - 60m)
    add_row(62,  "pinnacle", "sharp", "h2h", 1.90, 2.00, last_seen_mins_before_tip=58)  # T-60m (as_of - 30m)
    add_row(47,  "pinnacle", "sharp", "h2h", 1.82, 2.10, last_seen_mins_before_tip=43)  # T-45m (as_of - 15m)
    add_row(32,  "pinnacle", "sharp", "h2h", 1.72, 2.24, last_seen_mins_before_tip=20)  # Active at as_of=T-30m (last_seen extends past as_of!)
    # Strictly future quotes AFTER as_of=T-30m
    add_row(20,  "pinnacle", "sharp", "h2h", 1.65, 2.38)
    add_row(5,   "pinnacle", "sharp", "h2h", 1.55, 2.60)

    # Soft books H2H (bet365, draftkings, plus fanduel which gets suspended before as_of)
    for bm, bias in (("bet365", 0.04), ("draftkings", 0.06)):
        add_row(270, bm, "soft", "h2h", 1.90 + bias, 1.90)
        add_row(92,  bm, "soft", "h2h", 2.05 + bias, 1.78, last_seen_mins_before_tip=88)
        add_row(62,  bm, "soft", "h2h", 1.98 + bias, 1.84, last_seen_mins_before_tip=58)
        add_row(47,  bm, "soft", "h2h", 1.92 + bias, 1.89, last_seen_mins_before_tip=44)
        add_row(33,  bm, "soft", "h2h", 1.85 + bias, 1.96, last_seen_mins_before_tip=25)
        add_row(10,  bm, "soft", "h2h", 1.60, 2.35)  # future

    # fanduel observed early then suspended at T-35m
    add_row(270, "fanduel", "soft", "h2h", 1.91, 1.91)
    add_row(35,  "fanduel", "soft", "h2h", 1.88, 1.93, is_susp=1)
    add_row(10,  "fanduel", "soft", "h2h", 1.58, 2.40, is_susp=0)  # future recovery

    # Target book
    add_row(32, "sporttery", "target", "h2h", 1.80, 1.90, last_seen_mins_before_tip=28)
    add_row(10, "sporttery", "target", "h2h", 1.50, 2.45)  # future

    # Spreads crossing key number -5.5 between T-90m and T-30m
    add_row(92, "pinnacle", "sharp", "spreads", 1.95, 1.95, line=-4.5, last_seen_mins_before_tip=88)
    add_row(32, "pinnacle", "sharp", "spreads", 1.95, 1.95, line=-6.0, last_seen_mins_before_tip=28)
    add_row(10, "pinnacle", "sharp", "spreads", 1.95, 1.95, line=-9.5)  # future

    return pd.DataFrame(rows), as_of


def test_build_features_zero_future_leakage_perturbation() -> None:
    """
    Step 2 Mandatory Gate:
    Tampering with EVERY quote strictly after as_of_utc (and adding new future
    bookmakers/markets/jumps) MUST produce bit-for-bit identical build_features()
    output (np.allclose(..., atol=0, rtol=0, equal_nan=True)).
    """
    df_orig, as_of = _build_synthetic_match_snapshots()
    feats_orig = build_features(df_orig, as_of_utc=as_of)

    # Verify exact feature set coverage & sanity
    assert set(feats_orig.keys()) == set(FEATURE_COLUMNS)
    assert np.isfinite(feats_orig["sharp_dlogit_15m"])
    assert np.isfinite(feats_orig["sharp_dlogit_60m"])
    assert np.isfinite(feats_orig["sharp_dlogit_open"])
    assert np.isfinite(feats_orig["rlm_score"])
    assert np.isfinite(feats_orig["shin_z_now"])
    assert feats_orig["key_num_cross_flag"] == 1.0  # crossed -5.5
    assert feats_orig["soft_suspended_ratio"] == pytest.approx(1.0 / 3.0)

    # Violently tamper with ALL rows strictly after as_of_utc
    df_tampered = df_orig.copy()
    future_mask = df_tampered["captured_utc"] > as_of
    assert future_mask.sum() > 0

    df_tampered.loc[future_mask, "odds_home"] = 4.90
    df_tampered.loc[future_mask, "odds_away"] = 1.20
    df_tampered.loc[future_mask, "line_value"] = +14.5
    df_tampered.loc[future_mask, "is_suspended"] = 1

    # Also extend last_seen_utc of already-past rows further into the future
    past_active = (df_tampered["captured_utc"] <= as_of) & (df_tampered["last_seen_utc"] >= as_of)
    df_tampered.loc[past_active, "last_seen_utc"] = as_of + pd.Timedelta(minutes=25)

    # Also append completely new future bookmakers after as_of_utc
    extra_future = pd.DataFrame(
        [
            {
                "match_id": "nba_syn_leak_01",
                "captured_utc": as_of + pd.Timedelta(seconds=1),
                "last_seen_utc": as_of + pd.Timedelta(minutes=5),
                "mins_to_tipoff": 29.9,
                "bookmaker": "unibet",
                "book_tier": "soft",
                "market_type": "h2h",
                "line_value": None,
                "odds_home": 3.80,
                "odds_away": 1.30,
                "is_suspended": 0,
            }
        ]
    )
    df_tampered = pd.concat([df_tampered, extra_future], ignore_index=True)

    feats_tampered = build_features(df_tampered, as_of_utc=as_of)

    for col in FEATURE_COLUMNS:
        v1 = feats_orig[col]
        v2 = feats_tampered[col]
        assert np.allclose([v1], [v2], atol=0.0, rtol=0.0, equal_nan=True), (
            f"FUTURE LEAKAGE DETECTED in feature {col!r}: orig={v1} vs tampered={v2}"
        )


def test_build_features_preserves_nan_for_missing_soft_books() -> None:
    """Missing soft books MUST remain np.nan (strictly forbidden to zero-fill)."""
    tipoff = pd.Timestamp("2026-12-15T01:00:00Z")
    as_of = tipoff - pd.Timedelta(minutes=30)
    df_sharp_only = pd.DataFrame(
        [
            {
                "match_id": "m_sharp_only",
                "captured_utc": as_of - pd.Timedelta(minutes=60),
                "last_seen_utc": as_of - pd.Timedelta(minutes=60),
                "mins_to_tipoff": 90.0,
                "bookmaker": "pinnacle",
                "book_tier": "sharp",
                "market_type": "h2h",
                "line_value": None,
                "odds_home": 1.95,
                "odds_away": 1.95,
                "is_suspended": 0,
            },
            {
                "match_id": "m_sharp_only",
                "captured_utc": as_of - pd.Timedelta(minutes=2),
                "last_seen_utc": as_of - pd.Timedelta(minutes=2),
                "mins_to_tipoff": 32.0,
                "bookmaker": "pinnacle",
                "book_tier": "sharp",
                "market_type": "h2h",
                "line_value": None,
                "odds_home": 1.85,
                "odds_away": 2.05,
                "is_suspended": 0,
            },
        ]
    )
    feats = build_features(df_sharp_only, as_of_utc=as_of)
    assert np.isfinite(feats["sharp_dlogit_60m"])
    assert np.isnan(feats["sharp_soft_gap_now"])
    assert np.isnan(feats["steam_sync_ratio_15m"])
    assert np.isnan(feats["rlm_score"])
    assert np.isnan(feats["soft_suspended_ratio"])
    assert np.isnan(feats["spread_ml_gap_now"])
