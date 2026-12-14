"""
scripts/smoke_test_fiba_features.py — High-Frequency Microstructure Feature Activation Smoke Test.

Reads real timestamped FIBA basketball odds (sep=";") into an ISOLATED temporary DB
(data/fiba_feature_smoke.db) — NEVER trains models and NEVER touches data/nba_odds_market.db.

Checks:
1. Strict filtering: phase == "pre-match", period == "FT", minutes_before_tipoff > 0.
2. Reconstructs tipoff_utc from quote_utc + minutes_before_tipoff.
3. Maps Pinnacle -> sharp; SBOBET / Bet365 / Betfair Sportsbook / Unibet -> soft.
4. Calls pure build_features() on all 20 matches at T-30m and T-15m.
5. Prints non-null rate, mean, min, max for all 23 features (highlighting the 13 intraday features).
6. Runs strict zero-leakage future perturbation audit on all 20 real matches (atol=0).
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.input.db_manager import (
    DEFAULT_DB_PATH,
    get_connection,
    init_db,
    insert_odds_snapshots,
    load_snapshots_df,
    upsert_match,
)
from src.input.odds_collector import to_utc_iso
from src.process.microstructure import FEATURE_COLUMNS, build_features

BOOK_MAP: dict[str, tuple[str, str]] = {
    "pinnacle": ("pinnacle", "sharp"),
    "sbobet": ("sbobet", "soft"),
    "bet365": ("bet365", "soft"),
    "betfair sportsbook": ("betfair_sportsbook", "soft"),
    "unibet": ("unibet", "soft"),
}

MARKET_MAP: dict[str, str] = {
    "moneyline": "h2h",
    "spread": "spreads",
    "total": "totals",
}

PREVIOUSLY_NAN_13: tuple[str, ...] = (
    "sharp_dlogit_15m",
    "sharp_dlogit_60m",
    "sharp_dlogit_240m",
    "sharp_jump_intensity_60m",
    "sharp_reversal_flag",
    "steam_sync_ratio_15m",
    "sharp_lead_soft_30m",
    "sharp_soft_gap_d60m",
    "rlm_score",
    "sharp_vig_d60m",
    "soft_vig_expansion_60m",
    "time_weighted_mom_60m",
    "soft_suspended_ratio",
)


def _locate_fiba_csv() -> Path:
    candidates = [
        ROOT_DIR / "data" / "raw" / "FIBA_SAMPLE_Premium_odds_timestamped.csv",
        ROOT_DIR / "data" / "raw" / "archive" / "FIBA_SAMPLE_Premium_odds_timestamped.csv",
    ]
    for p in candidates:
        if p.exists():
            return p
    raise FileNotFoundError(f"Could not find FIBA_SAMPLE_Premium_odds_timestamped.csv in {candidates}")


def import_fiba_to_smoke_db(
    csv_path: Path,
    db_path: Path = ROOT_DIR / "data" / "fiba_feature_smoke.db",
) -> dict[str, Any]:
    if str(db_path.resolve()).lower() == str(Path(DEFAULT_DB_PATH).resolve()).lower():
        raise ValueError("Refusing to write FIBA smoke test data into live DB data/nba_odds_market.db!")

    for suffix in ("", "-wal", "-shm"):
        p = Path(str(db_path) + suffix)
        if p.exists():
            p.unlink()
    init_db(db_path)

    raw = pd.read_csv(csv_path, sep=";")
    total_raw = len(raw)

    # Strict pre-match FT filter
    df = raw[
        (raw["phase"] == "pre-match")
        & (raw["period"] == "FT")
        & (pd.to_numeric(raw["minutes_before_tipoff"], errors="coerce") > 0.0)
    ].copy()

    df["quote_ts"] = pd.to_datetime(df["quote_utc"], utc=True)
    df["mtt"] = pd.to_numeric(df["minutes_before_tipoff"], errors="coerce")
    df["inferred_tip"] = df["quote_ts"] + pd.to_timedelta(df["mtt"], unit="m")

    # Canonical tipoff per match (median of inferred timestamps, rounded to nearest second)
    tipoff_map: dict[str, pd.Timestamp] = {}
    for mid, grp in df.groupby("match_id", sort=False):
        med_ns = int(np.median(grp["inferred_tip"].astype("int64")))
        tipoff_map[str(mid)] = pd.Timestamp(med_ns, tz="UTC").round("s")

    # Sort ticks chronologically per (match_id, bookmaker, market) to determine each tick's active
    # lifespan (last_seen_utc = next tick timestamp - 1s, or tipoff - 1s for final pre-match tick)
    # because premium event-driven odds feeds only emit a new row when a quote actually changes.
    df["bm_norm"] = df["bookmaker"].astype(str).str.strip().str.lower()
    df["mkt_norm"] = df["market"].astype(str).str.strip().str.lower()
    df = df[df["bm_norm"].isin(BOOK_MAP.keys()) & df["mkt_norm"].isin(MARKET_MAP.keys())].copy()
    df = df.sort_values(["match_id", "bm_norm", "mkt_norm", "quote_ts"], kind="mergesort")

    snap_rows: list[dict[str, Any]] = []
    match_meta: dict[str, dict[str, Any]] = {}

    for (mid_raw, bm_key, mkt_key), grp in df.groupby(["match_id", "bm_norm", "mkt_norm"], sort=False):
        mid = str(mid_raw)
        tip_ts = tipoff_map[mid]
        bm_name, tier = BOOK_MAP[bm_key]
        mtype = MARKET_MAP[mkt_key]

        if mid not in match_meta:
            first_r = grp.iloc[0]
            match_meta[mid] = {
                "match_id": mid,
                "league": str(first_r.get("competition") or "FIBA"),
                "season": str(first_r.get("season") or "2025-26"),
                "tipoff_utc": to_utc_iso(tip_ts.to_pydatetime()),
                "home_team": f"FIBA_Home_{mid}",
                "away_team": f"FIBA_Away_{mid}",
                "home_score": None,
                "away_score": None,
                "home_win": None,
            }

        grp_reset = grp.reset_index(drop=True)
        n_g = len(grp_reset)
        for i in range(n_g):
            r = grp_reset.iloc[i]
            cap_ts = pd.Timestamp(r["quote_ts"])
            if mtype == "totals":
                oh, oa = r.get("over_odds"), r.get("under_odds")
                line_val = float(r["line"]) if pd.notna(r.get("line")) else None
            elif mtype == "spreads":
                oh, oa = r.get("home_odds"), r.get("away_odds")
                line_val = float(r["line"]) if pd.notna(r.get("line")) else None
            else:
                oh, oa = r.get("home_odds"), r.get("away_odds")
                line_val = None

            if pd.isna(oh) or pd.isna(oa):
                continue
            oh_f, oa_f = float(oh), float(oa)
            if not (1.01 < oh_f < 50.0 and 1.01 < oa_f < 50.0):
                continue

            # Tick active lifespan: valid until next tick (or tipoff - 1s if last tick)
            if i + 1 < n_g:
                next_ts = pd.Timestamp(grp_reset.iloc[i + 1]["quote_ts"])
                ls_ts = max(cap_ts, next_ts - pd.Timedelta(seconds=1))
            else:
                ls_ts = max(cap_ts, tip_ts - pd.Timedelta(seconds=1))
            ls_ts = min(ls_ts, tip_ts - pd.Timedelta(seconds=1))

            mtt = (tip_ts - cap_ts).total_seconds() / 60.0
            if mtt <= 0.0:
                continue

            snap_rows.append(
                {
                    "match_id": mid,
                    "captured_utc": to_utc_iso(cap_ts.to_pydatetime()),
                    "last_seen_utc": to_utc_iso(ls_ts.to_pydatetime()),
                    "mins_to_tipoff": mtt,
                    "bookmaker": bm_name,
                    "book_tier": tier,
                    "market_type": mtype,
                    "line_value": line_val,
                    "odds_home": oh_f,
                    "odds_away": oa_f,
                    "is_suspended": int(r.get("suspended", 0) or 0),
                }
            )

    conn = get_connection(db_path)
    try:
        for meta in match_meta.values():
            upsert_match(conn, meta)
        inserted, dropped = insert_odds_snapshots(conn, snap_rows)
        conn.commit()
    finally:
        conn.close()

    return {
        "csv_path": str(csv_path),
        "db_path": str(db_path),
        "raw_rows": total_raw,
        "prematch_ft_rows": len(df),
        "matches_imported": len(match_meta),
        "snapshots_inserted": inserted,
        "live_dropped": dropped,
        "tipoff_map": tipoff_map,
    }


def run_feature_activation_and_leakage_audit(
    db_path: Path,
    tipoff_map: dict[str, pd.Timestamp],
) -> None:
    conn = get_connection(db_path)
    try:
        all_snaps = load_snapshots_df(conn)
    finally:
        conn.close()

    grouped = {mid: grp for mid, grp in all_snaps.groupby("match_id", sort=False)}
    match_ids = sorted(tipoff_map.keys())

    for slice_min in (30, 15):
        print("\n" + "=" * 92)
        print(f"  [SLICE T-{slice_min}m] Feature Activation Audit across {len(match_ids)} real FIBA matches")
        print("=" * 92)

        feat_records: list[dict[str, float]] = []
        leakage_checked = 0
        leakage_passed = 0

        for mid in match_ids:
            snaps = grouped.get(mid)
            if snaps is None or snaps.empty:
                continue
            as_of = tipoff_map[mid] - pd.Timedelta(minutes=slice_min)
            f_orig = build_features(snaps, as_of_utc=as_of, tolerance_min=15)
            feat_records.append(f_orig)

            # --- Zero-leakage future perturbation audit on REAL data ---
            df_tamp = snaps.copy()
            fut_mask = df_tamp["captured_utc"] > as_of
            if fut_mask.any():
                df_tamp.loc[fut_mask, "odds_home"] = 4.80
                df_tamp.loc[fut_mask, "odds_away"] = 1.22
                df_tamp.loc[fut_mask, "line_value"] = 18.5
                df_tamp.loc[fut_mask, "is_suspended"] = 1
            # Also extend last_seen_utc of already-active past rows further into the future
            past_active = (df_tamp["captured_utc"] <= as_of) & (df_tamp["last_seen_utc"] >= as_of)
            df_tamp.loc[past_active, "last_seen_utc"] = tipoff_map[mid] - pd.Timedelta(seconds=1)

            f_tamp = build_features(df_tamp, as_of_utc=as_of, tolerance_min=15)
            leakage_checked += 1
            all_equal = all(
                np.allclose([f_orig[c]], [f_tamp[c]], atol=0.0, rtol=0.0, equal_nan=True)
                for c in FEATURE_COLUMNS
            )
            if not all_equal:
                bad = [c for c in FEATURE_COLUMNS if not np.allclose([f_orig[c]], [f_tamp[c]], atol=0.0, rtol=0.0, equal_nan=True)]
                raise AssertionError(f"FUTURE LEAKAGE on match {mid} at T-{slice_min}m in {bad}")
            leakage_passed += 1

        df_f = pd.DataFrame(feat_records)
        print(f"  Zero-Leakage Perturbation Audit: {leakage_passed}/{leakage_checked} matches PASSED (atol=0)\n")
        print(f"{'Feature':<28} {'Tag':<6} {'NonNull':>8} {'Rate':>7} {'Mean':>10} {'Min':>10} {'Max':>10}")
        print("-" * 92)

        activated_13 = 0
        for col in FEATURE_COLUMNS:
            s = df_f[col]
            nn = int(s.notna().sum())
            rate = nn / max(len(df_f), 1) * 100.0
            tag = "[13*]" if col in PREVIOUSLY_NAN_13 else "     "
            if col in PREVIOUSLY_NAN_13 and nn > 0:
                activated_13 += 1
            if nn > 0:
                print(f"{col:<28} {tag:<6} {nn:>3}/{len(df_f):<4} {rate:>6.1f}% {s.mean():>10.4f} {s.min():>10.4f} {s.max():>10.4f}")
            else:
                print(f"{col:<28} {tag:<6} {nn:>3}/{len(df_f):<4} {rate:>6.1f}% {'NaN':>10} {'NaN':>10} {'NaN':>10}")

        print("-" * 92)
        print(f"  >>> Previously-NaN 13 Intraday Features Activated at T-{slice_min}m: {activated_13}/13")


def main() -> None:
    csv_path = _locate_fiba_csv()
    db_path = ROOT_DIR / "data" / "fiba_feature_smoke.db"
    summary = import_fiba_to_smoke_db(csv_path, db_path)
    print(
        f"Imported FIBA smoke DB: {summary['db_path']}\n"
        f"  Raw rows: {summary['raw_rows']} -> Pre-match FT rows: {summary['prematch_ft_rows']}\n"
        f"  Matches: {summary['matches_imported']} | Snapshots inserted: {summary['snapshots_inserted']} | Live dropped: {summary['live_dropped']}"
    )
    run_feature_activation_and_leakage_audit(db_path, summary["tipoff_map"])


if __name__ == "__main__":
    main()
