"""
scripts/train_spreads_totals_model.py — Expanding Walk-Forward Residual Exam for Spreads & Totals.

Strict Scientific & Safety Guarantees:
1. Reads EXCLUSIVELY read-only from isolated multi-line DB (never touches live DB or settings.yaml).
2. Resamples multi-line ticks onto a strict 20-minute backward As-of grid grouped by
   (bookmaker, book_tier, market_type, line_value).
3. At each decision slice (T-30m, T-15m), determines Pinnacle's main line L_t strictly causally
   at as_of_utc (argmin |odds_home - odds_away|) and extracts zero-leakage features.
4. Differentiated Push handling:
   - Model Training & Log-Loss / Brier / ECE / Wilcoxon-Holm / DM-HAC: strictly EXCLUDES Push
     samples (because devigged two-way odds represent conditional P(Win | Not Push)), while
     reporting n_push_train, n_push_oos, and push_rate.
   - Strategy Backtest (1/8 Kelly, 1.5% cap) & 10,000-Permutation Test: RETAINS Push samples
     settled at PnL = 0.0, using 3-tier CLV alignment (exact_close drives GATE_PASS) and
     Push-conditioned permutation testing.
5. Never modifies config/settings.yaml launch safety locks regardless of GATE_PASS outcome.
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from statsmodels.stats.multitest import multipletests

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from scripts._spreads_totals_common import (
    SOFT_BOOKS,
    ST_FEATURE_COLUMNS,
    build_pinnacle_close_map,
    build_st_features_causal,
    get_active_lines_causal,
    load_multiline_db_readonly,
    perm_p_conditioned_on_non_push,
    pick_main_line,
    resample_multiline_to_20m_grid,
    resolve_closing_clv_tiered,
    settle_outcome,
)
from src.process.backtest_suite import (
    brier_score,
    diebold_mariano_hac,
    expected_calibration_error,
    per_sample_logloss,
)
from src.process.baseline_logit import FoldOffsetLogitModel
from src.process.residual_lgbm import fit_residual_lgbm_temporal_split, predict_residual_lgbm

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("train_spreads_totals_model")

DEFAULT_MULTILINE_DB = ROOT_DIR / "data" / "oddspapi_nba_multiline_history.db"
DEFAULT_REPORT_OUT = ROOT_DIR / "data" / "spreads_totals_backtest_report.json"


def build_st_slice_dataset(
    matches: pd.DataFrame,
    grouped_snaps: dict[str, pd.DataFrame],
    market_type: str,
    slice_min: int,
) -> pd.DataFrame:
    records: list[dict[str, Any]] = []
    first_side = "home" if market_type == "spreads" else "over"

    for m in matches.itertuples(index=False):
        raw_g = grouped_snaps.get(m.match_id)
        if raw_g is None or raw_g.empty:
            continue
        tip_ts = pd.Timestamp(m.tipoff_utc)
        if tip_ts.tzinfo is None:
            tip_ts = tip_ts.tz_localize("UTC")
        as_of = tip_ts - pd.Timedelta(minutes=slice_min)

        pin_raw = raw_g[raw_g["bookmaker"] == "pinnacle"]
        if pin_raw.empty:
            continue
        close_map = build_pinnacle_close_map(pin_raw, tip_ts, close_window_min=15.0)

        g_20m = resample_multiline_to_20m_grid(raw_g, tip_ts, step_min=20)
        if g_20m.empty:
            continue

        feats, main_line, q_pin = build_st_features_causal(
            g_20m, as_of, tip_ts, market_type=market_type, tolerance_min=25.0
        )
        if main_line is None or q_pin is None:
            continue

        # Collect same-line soft book quotes active at as_of (strictly <= as_of)
        soft_first_odds: list[float] = []
        soft_second_odds: list[float] = []
        for bm in SOFT_BOOKS:
            bm_lines = get_active_lines_causal(
                g_20m[g_20m["bookmaker"] == bm], as_of, tolerance_min=25.0
            )
            if main_line in bm_lines:
                sq = bm_lines[main_line]
                soft_first_odds.append(sq.odds_home)
                soft_second_odds.append(sq.odds_away)

        best_first = max(soft_first_odds) if soft_first_odds else q_pin.odds_home
        best_second = max(soft_second_odds) if soft_second_odds else q_pin.odds_away

        status_first = settle_outcome(
            market_type, first_side, main_line, int(m.home_score), int(m.away_score)
        )
        is_push = 1 if status_first == "PUSH" else 0
        y_first = np.nan if is_push else (1.0 if status_first == "WON" else 0.0)

        p_cl_first, _, clv_tier = resolve_closing_clv_tiered(
            close_map, main_line, first_side, q_pin.odds_home
        )

        rec: dict[str, Any] = {
            "match_id": m.match_id,
            "tipoff_utc": tip_ts,
            "main_line": float(main_line),
            "is_push": is_push,
            "y_first": y_first,
            "p_sharp_first": float(q_pin.p_power),
            "p_close_first": float(p_cl_first) if p_cl_first is not None else np.nan,
            "close_tier": clv_tier,
            "target_odds_first": float(best_first),
            "target_odds_second": float(best_second),
            "all_soft_first_odds": soft_first_odds,
            "all_soft_second_odds": soft_second_odds,
        }
        rec.update(feats)
        records.append(rec)

    return pd.DataFrame(records)


def _simulate_st_bets(
    df_oos: pd.DataFrame,
    p_model_first: np.ndarray,
    market_type: str,
    *,
    min_ev: float = 0.030,
    max_ev_dirty_guard: float = 0.12,
    max_odds: float = 3.00,
    min_soft_deviating: int = 1,
    kelly_fraction: float = 0.125,
    max_single_match_pct: float = 0.015,
    bankroll: float = 10000.0,
) -> pd.DataFrame:
    side_names = ("home", "away") if market_type == "spreads" else ("over", "under")
    bets: list[dict[str, Any]] = []

    for idx, row in df_oos.reset_index(drop=True).iterrows():
        pm1 = float(p_model_first[idx])
        pm2 = 1.0 - pm1
        p_cl1 = float(row["p_close_first"]) if np.isfinite(row["p_close_first"]) else np.nan
        is_push = int(row["is_push"]) == 1
        y1 = row["y_first"]

        o1_all = row["all_soft_first_odds"]
        o2_all = row["all_soft_second_odds"]
        dev1 = sum(1 for o in o1_all if pm1 * o - 1.0 >= min_ev)
        dev2 = sum(1 for o in o2_all if pm2 * o - 1.0 >= min_ev)

        cands = [
            (
                side_names[0],
                pm1,
                float(row["target_odds_first"]),
                p_cl1,
                "PUSH" if is_push else ("WON" if y1 == 1.0 else "LOST"),
                dev1,
            ),
            (
                side_names[1],
                pm2,
                float(row["target_odds_second"]),
                (1.0 - p_cl1) if np.isfinite(p_cl1) else np.nan,
                "PUSH" if is_push else ("WON" if y1 == 0.0 else "LOST"),
                dev2,
            ),
        ]

        best = None
        best_ev = -1e9
        for side, pm, o_exec, p_cl, status, dcnt in cands:
            ev = pm * o_exec - 1.0
            if (
                dcnt >= min_soft_deviating
                and min_ev <= ev <= max_ev_dirty_guard
                and o_exec <= max_odds
                and ev > best_ev
            ):
                best_ev = ev
                best = (side, pm, o_exec, p_cl, status, ev)

        if best is None:
            continue
        side, pm, o_exec, p_cl, status, ev = best
        full_k = ev / max(o_exec - 1.0, 1e-6)
        stake_pct = min(max(full_k * kelly_fraction, 0.0), max_single_match_pct)
        if stake_pct <= 0.0:
            continue
        stake_amt = bankroll * stake_pct
        pnl_amt = 0.0 if status == "PUSH" else (stake_amt * (o_exec - 1.0) if status == "WON" else -stake_amt)
        clv_pct = (p_cl * o_exec - 1.0) if np.isfinite(p_cl) else np.nan

        bets.append(
            {
                "match_id": row["match_id"],
                "side": side,
                "line_value": float(row["main_line"]),
                "p_model": pm,
                "odds_executed": o_exec,
                "p_close_devig": p_cl,
                "close_tier": row["close_tier"],
                "ev_alert": ev,
                "clv_pct": clv_pct,
                "status": status,
                "stake_pct": stake_pct,
                "stake_amt": stake_amt,
                "pnl_amt": pnl_amt,
            }
        )
    return pd.DataFrame(bets)


def run_st_walk_forward(
    df_slice: pd.DataFrame,
    market_type: str,
    slice_min: int,
    *,
    min_train_size: int = 350,
    test_fold_size: int = 120,
    n_perm: int = 10000,
) -> dict[str, Any]:
    if len(df_slice) < 80:
        return {
            "slice_min": slice_min,
            "total_matches": int(len(df_slice)),
            "status": "INSUFFICIENT_SAMPLES",
            "GATE_PASS": False,
        }

    df_ord = df_slice.sort_values("tipoff_utc", kind="mergesort").reset_index(drop=True)
    X_all = df_ord[list(ST_FEATURE_COLUMNS)].to_numpy(dtype=np.float64)
    y_all = df_ord["y_first"].to_numpy(dtype=np.float64)
    push_all = df_ord["is_push"].to_numpy(dtype=int) == 1
    p_sharp_all = df_ord["p_sharp_first"].to_numpy(dtype=np.float64)

    eff_min_train = min(min_train_size, max(100, int(len(df_ord) * 0.40)))
    eff_fold = min(test_fold_size, max(40, int((len(df_ord) - eff_min_train) / 4)))

    oos_idx: list[int] = []
    p_t1: list[float] = []
    p_t2: list[float] = []
    alphas: list[float] = []
    gain_totals = np.zeros(len(ST_FEATURE_COLUMNS), dtype=np.float64)
    folds = 0
    n_push_train_total = 0

    for tr_end in range(eff_min_train, len(df_ord), eff_fold):
        te_end = min(tr_end + eff_fold, len(df_ord))
        if te_end <= tr_end:
            break

        # Strictly EXCLUDE Push samples from training fit
        tr_valid = ~push_all[:tr_end]
        n_push_train_total += int(np.sum(push_all[:tr_end]))
        X_tr = X_all[:tr_end][tr_valid]
        y_tr = y_all[:tr_end][tr_valid]
        p_tr = p_sharp_all[:tr_end][tr_valid]
        if len(y_tr) < 60:
            continue

        X_te = X_all[tr_end:te_end]
        p_te = p_sharp_all[tr_end:te_end]

        t1 = FoldOffsetLogitModel(l2_reg=10.0).fit(X_tr, y_tr, p_tr)
        pred1 = t1.predict_proba(X_te, p_te)

        params_ov = {"min_child_samples": 30} if len(y_tr) < 400 else None
        booster, alpha = fit_residual_lgbm_temporal_split(X_tr, y_tr, p_tr, params_override=params_ov)
        pred2 = predict_residual_lgbm(booster, alpha, X_te, p_te)

        gain_totals += booster.feature_importance(importance_type="gain")
        oos_idx.extend(range(tr_end, te_end))
        p_t1.extend(pred1.tolist())
        p_t2.extend(pred2.tolist())
        alphas.append(alpha)
        folds += 1

    if not oos_idx:
        return {
            "slice_min": slice_min,
            "total_matches": int(len(df_ord)),
            "status": "NO_OOS_FOLDS",
            "GATE_PASS": False,
        }

    df_oos = df_ord.iloc[oos_idx].reset_index(drop=True)
    p1_arr = np.asarray(p_t1, dtype=np.float64)
    p2_arr = np.asarray(p_t2, dtype=np.float64)

    # Log-Loss / Brier / ECE / Wilcoxon / DM-HAC strictly on NON-PUSH OOS samples
    oos_non_push = df_oos["is_push"].to_numpy(dtype=int) == 0
    n_push_oos = int(np.sum(~oos_non_push))
    y_np = df_oos.loc[oos_non_push, "y_first"].to_numpy(dtype=np.float64)
    p_sh_np = df_oos.loc[oos_non_push, "p_sharp_first"].to_numpy(dtype=np.float64)
    p1_np = p1_arr[oos_non_push]
    p2_np = p2_arr[oos_non_push]

    loss_base = per_sample_logloss(y_np, p_sh_np)
    models_summary: dict[str, dict[str, float]] = {
        "pure_sharp": {
            "logloss": float(np.mean(loss_base)),
            "delta_logloss": 0.0,
            "brier": brier_score(y_np, p_sh_np),
            "ece": expected_calibration_error(y_np, p_sh_np),
        }
    }
    raw_pvals: list[float] = []
    mnames: list[str] = []
    for name, p_m in (("tier1_logit", p1_np), ("tier2_lgbm", p2_np)):
        loss_m = per_sample_logloss(y_np, p_m)
        diff = loss_base - loss_m
        p_wilc = 1.0 if np.allclose(diff, 0.0) else float(wilcoxon(diff, alternative="two-sided")[1])
        dm_stat, p_dm = diebold_mariano_hac(diff)
        raw_pvals.append(p_wilc)
        mnames.append(name)
        models_summary[name] = {
            "logloss": float(np.mean(loss_m)),
            "delta_logloss": float(np.mean(diff)),
            "brier": brier_score(y_np, p_m),
            "ece": expected_calibration_error(y_np, p_m),
            "wilcoxon_p_raw": p_wilc,
            "dm_stat": float(dm_stat),
            "dm_p": float(p_dm),
        }

    _, p_holm, _, _ = multipletests(raw_pvals, method="holm")
    for name, ph in zip(mnames, p_holm):
        models_summary[name]["wilcoxon_p_holm"] = float(ph)

    # Strategy Backtest RETAINS Push samples (PnL = 0.0)
    sim_bets = _simulate_st_bets(df_oos, p2_arr, market_type=market_type)
    if sim_bets.empty:
        n_bets = 0
        n_bet_push = 0
        obs_roi = 0.0
        exact_cov = 0.0
        mean_exact_clv = 0.0
        perm_p_close = 1.0
        perm_p_fair = 1.0
    else:
        n_bets = int(len(sim_bets))
        n_bet_push = int((sim_bets["status"] == "PUSH").sum())
        stakes = sim_bets["stake_amt"].to_numpy(dtype=np.float64)
        odds = sim_bets["odds_executed"].to_numpy(dtype=np.float64)
        statuses = sim_bets["status"].to_numpy(dtype=object)
        obs_roi = float(sim_bets["pnl_amt"].sum() / max(stakes.sum(), 1e-9))

        exact_sub = sim_bets[sim_bets["close_tier"] == "exact_close"]
        exact_cov = float(len(exact_sub) / n_bets)
        mean_exact_clv = float(exact_sub["clv_pct"].mean()) if not exact_sub.empty else 0.0

        p_cl_arr = sim_bets["p_close_devig"].to_numpy(dtype=np.float64)
        p_fair_arr = 1.0 / odds
        p_cl_perm = np.where(np.isfinite(p_cl_arr), p_cl_arr, p_fair_arr)
        perm_p_close = perm_p_conditioned_on_non_push(
            odds, statuses, p_cl_perm, stakes_arr=stakes, n_perm=n_perm
        )
        perm_p_fair = perm_p_conditioned_on_non_push(
            odds, statuses, p_fair_arr, stakes_arr=stakes, n_perm=n_perm
        )

    t2 = models_summary["tier2_lgbm"]
    gate_pass = bool(
        (t2["delta_logloss"] > 0.0)
        and (t2["wilcoxon_p_holm"] < 0.05)
        and (mean_exact_clv > 0.0)
        and (exact_cov >= 0.50)
        and (perm_p_close < 0.05)
    )

    imp = sorted(
        [(c, round(float(g), 3)) for c, g in zip(ST_FEATURE_COLUMNS, gain_totals) if g > 0.0],
        key=lambda x: x[1],
        reverse=True,
    )

    return {
        "slice_min": slice_min,
        "total_matches": int(len(df_ord)),
        "n_folds": folds,
        "n_oos_matches_all": int(len(df_oos)),
        "n_oos_non_push": int(np.sum(oos_non_push)),
        "n_oos_push": n_push_oos,
        "oos_push_rate": round(n_push_oos / max(len(df_oos), 1), 4),
        "models": models_summary,
        "n_sim_bets": n_bets,
        "n_sim_bets_push": n_bet_push,
        "obs_roi": round(obs_roi, 5),
        "exact_clv_coverage": round(exact_cov, 4),
        "mean_exact_clv": round(mean_exact_clv, 5),
        "perm_p_vs_close": round(perm_p_close, 4),
        "perm_p_vs_fair": round(perm_p_fair, 4),
        "mean_temp_alpha": round(float(np.mean(alphas)), 4) if alphas else 0.0,
        "fold_alphas": [round(a, 4) for a in alphas],
        "top_lgbm_gain_features": [{"feature": c, "gain": g} for c, g in imp[:10]],
        "GATE_PASS": gate_pass,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Expanding Walk-Forward Residual Exam for NBA Spreads & Totals"
    )
    parser.add_argument("--db", default=str(DEFAULT_MULTILINE_DB), help="Isolated multi-line SQLite DB")
    parser.add_argument("--report-out", default=str(DEFAULT_REPORT_OUT), help="Output JSON report path")
    parser.add_argument("--n-perm", type=int, default=10000, help="Permutation draws")
    args = parser.parse_args()

    db_path = Path(args.db)
    matches, all_snaps = load_multiline_db_readonly(db_path, market_types=("spreads", "totals"))
    logger.info("Loaded %d settled matches and %d snapshots from %s", len(matches), len(all_snaps), db_path)

    report: dict[str, Any] = {
        "db_path": str(db_path),
        "settled_matches_in_db": int(len(matches)),
        "markets": {},
    }

    for mtype in ("spreads", "totals"):
        sub = all_snaps[all_snaps["market_type"] == mtype]
        grouped = {mid: grp for mid, grp in sub.groupby("match_id", sort=False)}
        report["markets"][mtype] = {}
        for s_min in (30, 15):
            logger.info("[%s] Building 20m-grid causal dataset for T-%dm...", mtype, s_min)
            df_s = build_st_slice_dataset(matches, grouped, market_type=mtype, slice_min=s_min)
            logger.info("[%s] T-%dm ready: %d usable matches. Running Walk-Forward...", mtype, s_min, len(df_s))
            report["markets"][mtype][f"T-{s_min}m"] = run_st_walk_forward(
                df_s, market_type=mtype, slice_min=s_min, n_perm=args.n_perm
            )

    out_path = Path(args.report_out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved report to {out_path}")


if __name__ == "__main__":
    main()
