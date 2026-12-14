"""
scripts/train_oddspapi_model.py — Formal 20m-Grid Expanding Walk-Forward Training & GATE_PASS Exam.

Strict Scientific Rules:
1. Reads EXCLUSIVELY from data/oddspapi_nba_history.db (NEVER touches live DB).
2. Resamples tick-by-tick odds onto a strict 20-minute backward As-of grid
   (matching live 20-minute polling cadence — NEVER trains on raw tick density!).
3. Runs strict chronological Expanding Walk-Forward at BOTH T-30m and T-15m slices:
   - Pure Sharp Baseline (Pinnacle Power de-vigged)
   - Tier 1: Fold-isolated Offset L2 Logistic Regression
   - Tier 2: Residual LightGBM + Temporal 70/15/15 Split + Independent Temp Scaling alpha
   - Simulated OOS bets against REAL 5 soft books (bet365, fanduel, draftkings, betmgm, unibet)
     under strict low_vig_ev rules (min_ev=0.02, max_ev_dirty_guard=0.15, max_odds=3.00,
     min_soft_deviating=2, 1/8 Kelly, 1.5% cap), settled against Pinnacle closing line (CLV)
     and real NBA game outcomes (home_win).
4. Evaluates all 4 strict Promotion Gates (ΔLog-Loss > 0, Wilcoxon-Holm p < 0.05,
   Mean CLV > 0, 10,000-permutation p < 0.05).
5. If GATE_PASS == True, fits final production Tier 2 model on full ordered dataset and saves
   {booster, temp_alpha, feature_cols, slice_min, report_summary} to models/residual_lgbm_v1.pkl
   while keeping config/settings.yaml use_residual_booster: false for manual approval.
"""
from __future__ import annotations

import argparse
import json
import logging
import pickle
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.input.db_manager import get_connection, load_snapshots_df
from src.input.devig import devig_two_way
from src.process.backtest_suite import evaluate_promotion_gates
from src.process.baseline_logit import FoldOffsetLogitModel
from src.process.microstructure import FEATURE_COLUMNS, build_features
from src.process.residual_lgbm import fit_residual_lgbm_temporal_split, predict_residual_lgbm

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("train_oddspapi_model")


def resample_match_to_20m_grid(
    snaps: pd.DataFrame,
    tip_ts: pd.Timestamp,
    step_min: int = 20,
) -> pd.DataFrame:
    """Backward-only 20-minute polling grid resampling (zero future leakage)."""
    if snaps.empty:
        return snaps.copy()
    earliest = snaps["captured_utc"].min()
    grid_times: list[pd.Timestamp] = []
    t = tip_ts - pd.Timedelta(minutes=15)
    while t >= earliest - pd.Timedelta(minutes=step_min):
        grid_times.append(t)
        t -= pd.Timedelta(minutes=step_min)
    grid_times.reverse()
    if not grid_times:
        return snaps.copy()

    rows: list[dict[str, Any]] = []
    for (bm, tier, mtype), grp in snaps.groupby(["bookmaker", "book_tier", "market_type"], sort=False):
        g_sorted = grp.sort_values("captured_utc", kind="mergesort")
        for gt in grid_times:
            sub = g_sorted[g_sorted["captured_utc"] <= gt]
            if sub.empty:
                continue
            r = sub.iloc[-1]
            if r["last_seen_utc"] < gt:
                continue
            mtt = (tip_ts - gt).total_seconds() / 60.0
            if mtt <= 0.0:
                continue
            rows.append(
                {
                    "match_id": r["match_id"],
                    "captured_utc": gt,
                    "last_seen_utc": min(tip_ts - pd.Timedelta(seconds=1), gt + pd.Timedelta(minutes=step_min)),
                    "mins_to_tipoff": mtt,
                    "bookmaker": bm,
                    "book_tier": tier,
                    "market_type": mtype,
                    "line_value": r["line_value"],
                    "odds_home": float(r["odds_home"]),
                    "odds_away": float(r["odds_away"]),
                    "is_suspended": int(r["is_suspended"]),
                }
            )
    if not rows:
        return pd.DataFrame(columns=snaps.columns)
    return pd.DataFrame(rows).sort_values("captured_utc", kind="mergesort").reset_index(drop=True)


def build_slice_dataset(
    matches: pd.DataFrame,
    grouped_snaps: dict[str, pd.DataFrame],
    slice_min: int,
) -> pd.DataFrame:
    records: list[dict[str, Any]] = []
    for m in matches.itertuples(index=False):
        raw_g = grouped_snaps.get(m.match_id)
        if raw_g is None or raw_g.empty:
            continue
        tip_ts = pd.Timestamp(m.tipoff_utc)
        if tip_ts.tzinfo is None:
            tip_ts = tip_ts.tz_localize("UTC")
        as_of = tip_ts - pd.Timedelta(minutes=slice_min)

        # Pinnacle closing line (last pre-game sharp h2h quote) for true CLV settlement
        pin_h2h_raw = raw_g[(raw_g["bookmaker"] == "pinnacle") & (raw_g["market_type"] == "h2h") & (raw_g["is_suspended"] == 0)]
        if pin_h2h_raw.empty:
            continue
        close_row = pin_h2h_raw.iloc[-1]
        p_close_h = devig_two_way(float(close_row["odds_home"]), float(close_row["odds_away"]))["p_power"]

        # Resample to 20-minute polling grid
        g_20m = resample_match_to_20m_grid(raw_g, tip_ts, step_min=20)
        if g_20m.empty:
            continue

        # Pinnacle quote at decision time as_of
        pin_at_t = g_20m[(g_20m["bookmaker"] == "pinnacle") & (g_20m["market_type"] == "h2h") & (g_20m["captured_utc"] <= as_of) & (g_20m["is_suspended"] == 0)]
        if pin_at_t.empty:
            continue
        dec_row = pin_at_t.iloc[-1]
        p_sharp_h = devig_two_way(float(dec_row["odds_home"]), float(dec_row["odds_away"]))["p_power"]

        # Real 5 soft books quotes active at decision time as_of (for realistic low_vig_ev simulation)
        soft_at_t = g_20m[(g_20m["book_tier"] == "soft") & (g_20m["market_type"] == "h2h") & (g_20m["captured_utc"] <= as_of) & (g_20m["is_suspended"] == 0)]
        soft_latest = soft_at_t.sort_values("captured_utc").drop_duplicates(subset=["bookmaker"], keep="last")
        soft_h_odds = [float(x) for x in soft_latest["odds_home"].tolist()]
        soft_a_odds = [float(x) for x in soft_latest["odds_away"].tolist()]

        best_h = max(soft_h_odds) if soft_h_odds else float(dec_row["odds_home"])
        best_a = max(soft_a_odds) if soft_a_odds else float(dec_row["odds_away"])

        feats = build_features(g_20m, as_of_utc=as_of, tolerance_min=25)
        rec: dict[str, Any] = {
            "match_id": m.match_id,
            "tipoff_utc": tip_ts,
            "home_win": int(m.home_win),
            "p_sharp_home": float(p_sharp_h),
            "p_close_home": float(p_close_h),
            "target_odds_home": best_h,
            "target_odds_away": best_a,
            "all_soft_home_odds": soft_h_odds,
            "all_soft_away_odds": soft_a_odds,
        }
        rec.update(feats)
        records.append(rec)

    return pd.DataFrame(records)


def _simulate_real_soft_bets(
    df_oos: pd.DataFrame,
    p_model_home: np.ndarray,
    *,
    min_ev: float = 0.020,
    max_ev_dirty_guard: float = 0.15,
    max_odds: float = 3.00,
    min_soft_deviating: int = 2,
    kelly_fraction: float = 0.125,
    max_single_match_pct: float = 0.015,
    bankroll: float = 10000.0,
) -> pd.DataFrame:
    bets: list[dict[str, Any]] = []
    for idx, row in df_oos.reset_index(drop=True).iterrows():
        pm_h = float(p_model_home[idx])
        pm_a = 1.0 - pm_h
        p_cl_h = float(row["p_close_home"])
        y_h = int(row["home_win"])

        h_all = row["all_soft_home_odds"]
        a_all = row["all_soft_away_odds"]
        dev_h = sum(1 for o in h_all if pm_h * o - 1.0 >= min_ev)
        dev_a = sum(1 for o in a_all if pm_a * o - 1.0 >= min_ev)

        cands = [
            ("home", pm_h, float(row["target_odds_home"]), p_cl_h, y_h == 1, dev_h),
            ("away", pm_a, float(row["target_odds_away"]), 1.0 - p_cl_h, y_h == 0, dev_a),
        ]
        best = None
        best_ev = -1e9
        for side, pm, o_exec, p_cl, won, dcnt in cands:
            ev = pm * o_exec - 1.0
            if dcnt >= min_soft_deviating and min_ev <= ev <= max_ev_dirty_guard and o_exec <= max_odds and ev > best_ev:
                best_ev = ev
                best = (side, pm, o_exec, p_cl, won, ev)
        if best is None:
            continue
        side, pm, o_exec, p_cl, won, ev = best
        full_k = ev / max(o_exec - 1.0, 1e-6)
        stake_pct = min(max(full_k * kelly_fraction, 0.0), max_single_match_pct)
        if stake_pct <= 0.0:
            continue
        stake_amt = bankroll * stake_pct
        pnl_amt = stake_amt * (o_exec - 1.0) if won else -stake_amt
        bets.append(
            {
                "match_id": row["match_id"],
                "side": side,
                "p_model": pm,
                "odds_executed": o_exec,
                "p_close_devig": p_cl,
                "ev_alert": ev,
                "clv_pct": p_cl * o_exec - 1.0,
                "stake_pct": stake_pct,
                "stake_amt": stake_amt,
                "pnl_amt": pnl_amt,
            }
        )
    return pd.DataFrame(bets)


def run_slice_walk_forward(
    df_slice: pd.DataFrame,
    slice_min: int,
    *,
    min_train_size: int = 350,
    test_fold_size: int = 120,
    n_perm: int = 10000,
) -> tuple[dict[str, Any], pd.DataFrame]:
    df_ord = df_slice.sort_values("tipoff_utc", kind="mergesort").reset_index(drop=True)
    X_all = df_ord[list(FEATURE_COLUMNS)].to_numpy(dtype=np.float64)
    y_all = df_ord["home_win"].to_numpy(dtype=np.float64)
    p_sharp_all = df_ord["p_sharp_home"].to_numpy(dtype=np.float64)

    eff_min_train = min(min_train_size, max(120, int(len(df_ord) * 0.40)))
    oos_idx: list[int] = []
    p_t1: list[float] = []
    p_t2: list[float] = []
    alphas: list[float] = []
    gain_totals = np.zeros(len(FEATURE_COLUMNS), dtype=np.float64)
    folds = 0

    for tr_end in range(eff_min_train, len(df_ord), test_fold_size):
        te_end = min(tr_end + test_fold_size, len(df_ord))
        if te_end <= tr_end:
            break
        X_tr, y_tr, p_tr = X_all[:tr_end], y_all[:tr_end], p_sharp_all[:tr_end]
        X_te, p_te = X_all[tr_end:te_end], p_sharp_all[tr_end:te_end]

        t1 = FoldOffsetLogitModel(l2_reg=10.0).fit(X_tr, y_tr, p_tr)
        pred1 = t1.predict_proba(X_te, p_te)

        params_ov = {"min_child_samples": 40} if len(y_tr) < 500 else None
        booster, alpha = fit_residual_lgbm_temporal_split(X_tr, y_tr, p_tr, params_override=params_ov)
        pred2 = predict_residual_lgbm(booster, alpha, X_te, p_te)

        gain_totals += booster.feature_importance(importance_type="gain")
        oos_idx.extend(range(tr_end, te_end))
        p_t1.extend(pred1.tolist())
        p_t2.extend(pred2.tolist())
        alphas.append(alpha)
        folds += 1

    df_oos = df_ord.iloc[oos_idx].reset_index(drop=True)
    y_oos = df_oos["home_win"].to_numpy(dtype=np.float64)
    p_sh_oos = df_oos["p_sharp_home"].to_numpy(dtype=np.float64)
    p1_arr = np.asarray(p_t1, dtype=np.float64)
    p2_arr = np.asarray(p_t2, dtype=np.float64)

    sim_bets = _simulate_real_soft_bets(df_oos, p2_arr)
    gate = evaluate_promotion_gates(
        y_oos=y_oos,
        p_sharp_oos=p_sh_oos,
        p_models_dict={"tier1_logit": p1_arr, "tier2_lgbm": p2_arr},
        sim_bets_df=sim_bets,
        n_perm=n_perm,
    )
    imp = sorted(
        [(c, round(float(g), 3)) for c, g in zip(FEATURE_COLUMNS, gain_totals) if g > 0.0],
        key=lambda x: x[1],
        reverse=True,
    )
    gate["slice_min"] = slice_min
    gate["total_matches"] = int(len(df_ord))
    gate["n_folds"] = folds
    gate["mean_temp_alpha"] = float(np.mean(alphas)) if alphas else 0.0
    gate["fold_alphas"] = [round(a, 4) for a in alphas]
    gate["top_lgbm_gain_features"] = [{"feature": c, "gain": g} for c, g in imp[:10]]
    return gate, df_ord


def main() -> None:
    parser = argparse.ArgumentParser(description="Formal 20m-Grid Expanding Walk-Forward Exam on OddsPapi NBA History")
    parser.add_argument("--db", default="data/oddspapi_nba_history.db")
    parser.add_argument("--report-out", default="data/oddspapi_backtest_report.json")
    parser.add_argument("--model-out", default="models/residual_lgbm_v1.pkl")
    args = parser.parse_args()

    conn = get_connection(args.db)
    try:
        matches = pd.read_sql_query(
            "SELECT * FROM matches WHERE home_win IS NOT NULL ORDER BY tipoff_utc ASC, match_id ASC",
            conn,
        )
        all_snaps = load_snapshots_df(conn)
    finally:
        conn.close()

    logger.info("Loaded %d settled matches and %d snapshots from %s", len(matches), len(all_snaps), args.db)
    grouped = {mid: grp for mid, grp in all_snaps.groupby("match_id", sort=False)}

    report: dict[str, Any] = {
        "data_source": "real_oddspapi_nba_high_frequency_20m_grid",
        "db_path": args.db,
        "settled_matches_in_db": int(len(matches)),
        "slices": {},
        "model_saved": False,
        "model_path": None,
    }

    best_pass_slice: tuple[int, pd.DataFrame, dict[str, Any]] | None = None
    for s_min in (30, 15):
        logger.info("Building 20m-grid feature table for slice T-%dm...", s_min)
        df_s = build_slice_dataset(matches, grouped, slice_min=s_min)
        logger.info("Slice T-%dm ready: %d usable matches. Running Expanding Walk-Forward...", s_min, len(df_s))
        res_s, df_ord = run_slice_walk_forward(df_s, slice_min=s_min)
        report["slices"][f"T-{s_min}m"] = res_s
        if res_s["GATE_PASS"]:
            if best_pass_slice is None or res_s["models"]["tier2_lgbm"]["delta_logloss"] > best_pass_slice[2]["models"]["tier2_lgbm"]["delta_logloss"]:
                best_pass_slice = (s_min, df_ord, res_s)

    if best_pass_slice is not None:
        s_min, df_ord, res_s = best_pass_slice
        X_full = df_ord[list(FEATURE_COLUMNS)].to_numpy(dtype=np.float64)
        y_full = df_ord["home_win"].to_numpy(dtype=np.float64)
        p_full = df_ord["p_sharp_home"].to_numpy(dtype=np.float64)
        booster, alpha = fit_residual_lgbm_temporal_split(X_full, y_full, p_full)

        model_path = Path(args.model_out)
        model_path.parent.mkdir(parents=True, exist_ok=True)
        with model_path.open("wb") as f:
            pickle.dump(
                {
                    "booster": booster,
                    "temp_alpha": alpha,
                    "feature_cols": list(FEATURE_COLUMNS),
                    "slice_min": s_min,
                    "gate_summary": res_s,
                },
                f,
            )
        report["model_saved"] = True
        report["model_path"] = str(model_path)
        logger.info("GATE_PASS == True! Saved model to %s (alpha=%.4f). Keeping use_residual_booster=false in settings.yaml pending approval.", model_path, alpha)
    else:
        logger.info("GATE_PASS == False on both T-30m and T-15m. No model saved; keeping Pinnacle fallback safety lock.")

    out_path = Path(args.report_out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
