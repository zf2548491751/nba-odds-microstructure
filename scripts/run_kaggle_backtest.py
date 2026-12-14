"""
scripts/run_kaggle_backtest.py — Real 2025-26 NBA Dual-Experiment Walk-Forward Backtest.

Reads EXCLUSIVELY from data/kaggle_backtest.db (never touches data/nba_odds_market.db):
  - Experiment A: All 1,315 NBA games (consensus_sharp open->close movement features only)
  - Experiment B: 956 matched NBA games (open->close + 10 real bookmakers cross-book
                  microstructure features + real 10-book low_vig_ev simulated execution)

Strict Zero-Leakage & No-Fabrication Rules:
  - Uses pure build_features(snaps, as_of_utc=tipoff - 2min).
  - All intraday high-frequency features (15m/30m/60m/240m) remain strictly NaN.
  - Strict chronological Expanding Walk-Forward (zero shuffling).
  - Outputs complete JSON report to data/kaggle_backtest_report.json.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.input.db_manager import get_connection
from src.input.devig import devig_two_way, prob_to_logit
from src.process.backtest_suite import _simulate_oos_bets, evaluate_promotion_gates
from src.process.baseline_logit import FoldOffsetLogitModel
from src.process.microstructure import FEATURE_COLUMNS, build_features
from src.process.residual_lgbm import fit_residual_lgbm_temporal_split, predict_residual_lgbm

EXTRA_REAL_FEATURES: tuple[str, ...] = (
    "spread_dline_open",
    "total_dline_open",
    "soft_median_vig",
    "soft_median_shin_z",
    "soft_max_shin_z",
)


def _extract_real_features_from_kaggle_db(
    db_path: str | Path = "data/kaggle_backtest.db",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Build Experiment A (1,315 games) and Experiment B (956 matched games) feature tables
    strictly from data/kaggle_backtest.db using pure build_features().
    """
    conn = get_connection(db_path)
    try:
        matches = pd.read_sql_query(
            """
            SELECT match_id, tipoff_utc, home_team, away_team, home_score, away_score, home_win
              FROM matches
             WHERE home_win IS NOT NULL
             ORDER BY tipoff_utc ASC, match_id ASC
            """,
            conn,
        )
        all_snaps = pd.read_sql_query(
            """
            SELECT snapshot_id, match_id, captured_utc, last_seen_utc, mins_to_tipoff,
                   bookmaker, book_tier, market_type, line_value,
                   odds_home, odds_away, is_suspended
              FROM odds_snapshots
             ORDER BY match_id ASC, captured_utc ASC
            """,
            conn,
        )
    finally:
        conn.close()

    all_snaps["captured_utc"] = pd.to_datetime(all_snaps["captured_utc"], utc=True)
    all_snaps["last_seen_utc"] = pd.to_datetime(all_snaps["last_seen_utc"], utc=True)
    grouped = {mid: grp for mid, grp in all_snaps.groupby("match_id", sort=False)}

    rows_a: list[dict[str, Any]] = []
    rows_b: list[dict[str, Any]] = []

    for m in matches.itertuples(index=False):
        snaps = grouped.get(m.match_id)
        if snaps is None or snaps.empty:
            continue

        tip_ts = pd.Timestamp(m.tipoff_utc)
        if tip_ts.tzinfo is None:
            tip_ts = tip_ts.tz_localize("UTC")
        as_of_ts = tip_ts - pd.Timedelta(minutes=2)

        sharp_only = snaps[snaps["book_tier"] == "sharp"]
        sharp_h2h_close = sharp_only[
            (sharp_only["market_type"] == "h2h") & (sharp_only["mins_to_tipoff"] <= 10.0)
        ]
        if sharp_h2h_close.empty:
            continue

        c_row = sharp_h2h_close.iloc[-1]
        p_sharp_h = devig_two_way(float(c_row["odds_home"]), float(c_row["odds_away"]))["p_power"]

        # Open -> Close spread & total shifts (real non-fabricated features from CSV1)
        sp_sharp = sharp_only[sharp_only["market_type"] == "spreads"].sort_values("captured_utc")
        spread_dline = (
            float(sp_sharp.iloc[-1]["line_value"] - sp_sharp.iloc[0]["line_value"])
            if len(sp_sharp) >= 2
            else np.nan
        )
        tot_sharp = sharp_only[sharp_only["market_type"] == "totals"].sort_values("captured_utc")
        total_dline = (
            float(tot_sharp.iloc[-1]["line_value"] - tot_sharp.iloc[0]["line_value"])
            if len(tot_sharp) >= 2
            else np.nan
        )

        # --- Experiment A row (sharp_only -> consensus open->close features) ---
        feats_a = build_features(sharp_only, as_of_utc=as_of_ts, tolerance_min=15)
        vig_sim = 0.024
        rec_a: dict[str, Any] = {
            "match_id": m.match_id,
            "tipoff_utc": tip_ts,
            "home_win": int(m.home_win),
            "p_sharp_home": float(p_sharp_h),
            "p_close_home": float(p_sharp_h),
            "target_odds_home": float(1.0 / np.clip(p_sharp_h * (1.0 + vig_sim / 2.0), 0.03, 0.97)),
            "target_odds_away": float(1.0 / np.clip((1.0 - p_sharp_h) * (1.0 + vig_sim / 2.0), 0.03, 0.97)),
            "spread_dline_open": spread_dline,
            "total_dline_open": total_dline,
            "soft_median_vig": np.nan,
            "soft_median_shin_z": np.nan,
            "soft_max_shin_z": np.nan,
        }
        rec_a.update(feats_a)
        rows_a.append(rec_a)

        # --- Experiment B row (only games matched with archive 10 real books) ---
        soft_h2h = snaps[(snaps["book_tier"] == "soft") & (snaps["market_type"] == "h2h")]
        if soft_h2h.empty:
            continue

        feats_b = build_features(snaps, as_of_utc=as_of_ts, tolerance_min=15)

        soft_vigs: list[float] = []
        soft_zs: list[float] = []
        home_odds_list: list[float] = []
        away_odds_list: list[float] = []
        best_home_book = ""
        best_away_book = ""
        best_home_odds = 0.0
        best_away_odds = 0.0

        for sr in soft_h2h.itertuples(index=False):
            oh, oa = float(sr.odds_home), float(sr.odds_away)
            dv_s = devig_two_way(oh, oa)
            soft_vigs.append(dv_s["vig"])
            soft_zs.append(dv_s["shin_z"])
            home_odds_list.append(oh)
            away_odds_list.append(oa)
            if oh > best_home_odds:
                best_home_odds = oh
                best_home_book = str(sr.bookmaker)
            if oa > best_away_odds:
                best_away_odds = oa
                best_away_book = str(sr.bookmaker)

        rec_b: dict[str, Any] = {
            "match_id": m.match_id,
            "tipoff_utc": tip_ts,
            "home_win": int(m.home_win),
            "p_sharp_home": float(p_sharp_h),
            "p_close_home": float(p_sharp_h),
            "target_odds_home": best_home_odds,
            "target_odds_away": best_away_odds,
            "best_home_book": best_home_book,
            "best_away_book": best_away_book,
            "all_soft_home_odds": home_odds_list,
            "all_soft_away_odds": away_odds_list,
            "spread_dline_open": spread_dline,
            "total_dline_open": total_dline,
            "soft_median_vig": float(np.median(soft_vigs)) if soft_vigs else np.nan,
            "soft_median_shin_z": float(np.median(soft_zs)) if soft_zs else np.nan,
            "soft_max_shin_z": float(np.max(soft_zs)) if soft_zs else np.nan,
        }
        rec_b.update(feats_b)
        rows_b.append(rec_b)

    return pd.DataFrame(rows_a), pd.DataFrame(rows_b)


def _simulate_real_10book_low_vig_bets(
    df_oos: pd.DataFrame,
    p_model_home: np.ndarray,
    *,
    min_ev: float = 0.020,
    max_ev_dirty_guard: float = 0.15,
    max_odds: float = 4.50,
    min_soft_deviating: int = 2,
    kelly_fraction: float = 0.125,
    max_single_match_pct: float = 0.015,
    bankroll: float = 10000.0,
) -> pd.DataFrame:
    """
    Simulate strict low_vig_ev bets against the 10 REAL archive bookmakers:
    - Requires >= min_soft_deviating (2) real bookmakers offering EV >= min_ev on that side.
    - Executes at the best available real bookmaker odds (<= max_odds, EV <= 15% dirty guard).
    - Sizes via 1/8 Kelly capped at 1.5% per match; one bet per match.
    """
    bets: list[dict[str, Any]] = []
    for idx, row in df_oos.reset_index(drop=True).iterrows():
        pm_h = float(p_model_home[idx])
        pm_a = 1.0 - pm_h
        p_close_h = float(row["p_close_home"])
        y_home = int(row["home_win"])

        h_odds_all = row["all_soft_home_odds"]
        a_odds_all = row["all_soft_away_odds"]
        dev_h = sum(1 for o in h_odds_all if pm_h * o - 1.0 >= min_ev)
        dev_a = sum(1 for o in a_odds_all if pm_a * o - 1.0 >= min_ev)

        candidates = [
            ("home", pm_h, float(row["target_odds_home"]), row["best_home_book"], p_close_h, y_home == 1, dev_h),
            ("away", pm_a, float(row["target_odds_away"]), row["best_away_book"], 1.0 - p_close_h, y_home == 0, dev_a),
        ]

        best = None
        best_ev = -1e9
        for side, pm, odds_exec, book, p_cl, won, dev_cnt in candidates:
            ev = pm * odds_exec - 1.0
            if (
                dev_cnt >= min_soft_deviating
                and min_ev <= ev <= max_ev_dirty_guard
                and odds_exec <= max_odds
                and ev > best_ev
            ):
                best_ev = ev
                best = (side, pm, odds_exec, book, p_cl, won, ev, dev_cnt)

        if best is None:
            continue

        side, pm, odds_exec, book, p_cl, won, ev, dev_cnt = best
        full_kelly = ev / max(odds_exec - 1.0, 1e-6)
        stake_pct = min(max(full_kelly * kelly_fraction, 0.0), max_single_match_pct)
        if stake_pct <= 0.0:
            continue

        stake_amt = bankroll * stake_pct
        pnl_amt = stake_amt * (odds_exec - 1.0) if won else -stake_amt
        clv_pct = p_cl * odds_exec - 1.0
        bets.append(
            {
                "match_id": row["match_id"],
                "bookmaker": book,
                "side": side,
                "p_model": pm,
                "odds_executed": odds_exec,
                "p_close_devig": p_cl,
                "ev_alert": ev,
                "soft_deviating_count": dev_cnt,
                "clv_pct": clv_pct,
                "stake_pct": stake_pct,
                "stake_amt": stake_amt,
                "pnl_amt": pnl_amt,
            }
        )
    return pd.DataFrame(bets)


def _run_experiment(
    df: pd.DataFrame,
    feature_cols: Sequence[str],
    *,
    min_train_size: int,
    test_fold_size: int,
    use_real_10book_sim: bool,
    n_perm: int = 10000,
) -> dict[str, Any]:
    df_ord = df.sort_values("tipoff_utc", kind="mergesort").reset_index(drop=True)
    X_all = df_ord[list(feature_cols)].to_numpy(dtype=np.float64)
    y_all = df_ord["home_win"].to_numpy(dtype=np.float64)
    p_sharp_all = df_ord["p_sharp_home"].to_numpy(dtype=np.float64)

    # Audit feature availability (active vs 100% NaN due to missing intraday snapshots)
    active_features: list[str] = []
    all_nan_features: list[str] = []
    for col in feature_cols:
        non_null_ratio = float(df_ord[col].notna().mean())
        if non_null_ratio > 0.0:
            active_features.append(col)
        else:
            all_nan_features.append(col)

    oos_indices: list[int] = []
    p_t1_oos: list[float] = []
    p_t2_oos: list[float] = []
    alphas: list[float] = []
    gain_totals = np.zeros(len(feature_cols), dtype=np.float64)
    fold_count = 0

    for train_end in range(min_train_size, len(df_ord), test_fold_size):
        test_end = min(train_end + test_fold_size, len(df_ord))
        if test_end <= train_end:
            break

        X_tr, y_tr, p_tr = X_all[:train_end], y_all[:train_end], p_sharp_all[:train_end]
        X_te, p_te = X_all[train_end:test_end], p_sharp_all[train_end:test_end]

        t1 = FoldOffsetLogitModel(l2_reg=10.0).fit(X_tr, y_tr, p_tr)
        pred_t1 = t1.predict_proba(X_te, p_te)

        # Slightly smaller min_child_samples when train fold < 500 so splits remain feasible on 956-game dataset
        params_ov = {"min_child_samples": 40} if len(y_tr) < 500 else None
        booster, alpha = fit_residual_lgbm_temporal_split(X_tr, y_tr, p_tr, params_override=params_ov)
        pred_t2 = predict_residual_lgbm(booster, alpha, X_te, p_te)

        gain_totals += booster.feature_importance(importance_type="gain")
        oos_indices.extend(range(train_end, test_end))
        p_t1_oos.extend(pred_t1.tolist())
        p_t2_oos.extend(pred_t2.tolist())
        alphas.append(alpha)
        fold_count += 1

    df_oos = df_ord.iloc[oos_indices].reset_index(drop=True)
    y_oos = df_oos["home_win"].to_numpy(dtype=np.float64)
    p_sharp_oos = df_oos["p_sharp_home"].to_numpy(dtype=np.float64)
    p_t1_arr = np.asarray(p_t1_oos, dtype=np.float64)
    p_t2_arr = np.asarray(p_t2_oos, dtype=np.float64)

    if use_real_10book_sim:
        sim_bets_df = _simulate_real_10book_low_vig_bets(df_oos, p_t2_arr)
        sharp_line_shop_df = _simulate_real_10book_low_vig_bets(df_oos, p_sharp_oos)
    else:
        sim_bets_df = _simulate_oos_bets(df_oos, p_t2_arr)
        sharp_line_shop_df = pd.DataFrame()

    gate_res = evaluate_promotion_gates(
        y_oos=y_oos,
        p_sharp_oos=p_sharp_oos,
        p_models_dict={"tier1_logit": p_t1_arr, "tier2_lgbm": p_t2_arr},
        sim_bets_df=sim_bets_df,
        n_perm=n_perm,
    )

    # Top feature importance ranking (gain)
    imp_pairs = sorted(
        [(col, float(g)) for col, g in zip(feature_cols, gain_totals) if g > 0.0],
        key=lambda x: x[1],
        reverse=True,
    )

    gate_res["total_matches"] = int(len(df_ord))
    gate_res["n_folds"] = fold_count
    gate_res["mean_temp_alpha"] = float(np.mean(alphas)) if alphas else 0.0
    gate_res["fold_alphas"] = [round(a, 4) for a in alphas]
    gate_res["active_features_count"] = len(active_features)
    gate_res["active_features"] = active_features
    gate_res["nan_due_to_no_intraday_features"] = all_nan_features
    gate_res["top_lgbm_gain_features"] = [
        {"feature": col, "total_gain": round(g, 3)} for col, g in imp_pairs[:10]
    ]

    if use_real_10book_sim:
        if not sharp_line_shop_df.empty:
            s_stakes = float(sharp_line_shop_df["stake_amt"].sum())
            gate_res["sharp_fallback_10book_sim"] = {
                "n_bets": int(len(sharp_line_shop_df)),
                "obs_roi": float(sharp_line_shop_df["pnl_amt"].sum() / max(s_stakes, 1e-9)),
                "mean_clv": float(sharp_line_shop_df["clv_pct"].mean()),
                "top_books": sharp_line_shop_df["bookmaker"].value_counts().head(5).to_dict(),
            }
        if not sim_bets_df.empty:
            gate_res["tier2_top_books"] = sim_bets_df["bookmaker"].value_counts().head(5).to_dict()

    return gate_res


def main() -> None:
    db_path = "data/kaggle_backtest.db"
    df_a, df_b = _extract_real_features_from_kaggle_db(db_path)

    all_cols = list(FEATURE_COLUMNS) + list(EXTRA_REAL_FEATURES)

    exp_a = _run_experiment(
        df_a,
        feature_cols=all_cols,
        min_train_size=450,
        test_fold_size=180,
        use_real_10book_sim=False,
        n_perm=10000,
    )
    exp_b = _run_experiment(
        df_b,
        feature_cols=all_cols,
        min_train_size=350,
        test_fold_size=150,
        use_real_10book_sim=True,
        n_perm=10000,
    )

    report = {
        "data_source": "real_nba_2025_26_kaggle_dual_datasets",
        "db_path": db_path,
        "experiment_A_1315_consensus_only": exp_a,
        "experiment_B_956_merged_10books": exp_b,
    }

    out_path = Path("data/kaggle_backtest_report.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
