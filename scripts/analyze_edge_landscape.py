"""
scripts/analyze_edge_landscape.py — 3-Part Fast Diagnostic Analysis on 957 Real NBA Games.

Reads EXCLUSIVELY from data/oddspapi_nba_history.db (0 API quota, never modifies live DB or tests):
  1. Pure Sharp (booster=None) Cross-Book Line-Shopping Sensitivity across
     T-6h, T-3h, T-1h, T-30m, T-15m under Rules A / B / C + per-bookmaker breakdown.
  2. Multi-Horizon Mid-Game Residual Audit at T-6h and T-3h:
     - Task 2a: home_win ΔLog-Loss (Pure Sharp vs Tier 1 Logit vs Tier 2 LGBM)
     - Task 2b: High-SNR CLV Regression (delta_logit = logit_close - logit_now) via
                Ridge & Shallow LightGBM -> OOS directional accuracy, Pearson r,
                early-positioning Mean CLV, Flat ROI, and 10,000-permutation p-value.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.stats import pearsonr
from sklearn.linear_model import Ridge

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.input.db_manager import get_connection, load_snapshots_df
from src.input.devig import devig_two_way, prob_to_logit
from src.process.backtest_suite import evaluate_promotion_gates
from src.process.baseline_logit import FoldOffsetLogitModel
from src.process.microstructure import FEATURE_COLUMNS, build_features
from src.process.residual_lgbm import fit_residual_lgbm_temporal_split, predict_residual_lgbm

SOFT_BOOKS = ("bet365", "fanduel", "draftkings", "betmgm", "unibet")


def _perm_p_flat_roi(
    odds_arr: np.ndarray,
    won_arr: np.ndarray,
    p_null_arr: np.ndarray,
    n_perm: int = 10000,
    seed: int = 42,
) -> float:
    if len(odds_arr) == 0:
        return 1.0
    rng = np.random.default_rng(seed)
    obs_roi = float(np.mean(np.where(won_arr, odds_arr - 1.0, -1.0)))
    draws = rng.random((n_perm, len(odds_arr))) < p_null_arr[None, :]
    sim_roi = np.mean(np.where(draws, odds_arr[None, :] - 1.0, -1.0), axis=1)
    return float(np.mean(sim_roi >= obs_roi))


def _active_quote_row(df_sub: pd.DataFrame, as_of: pd.Timestamp) -> pd.Series | None:
    sub = df_sub[df_sub["captured_utc"] <= as_of]
    if sub.empty:
        return None
    r = sub.iloc[-1]
    if r["last_seen_utc"] < as_of:
        return None
    if int(r["is_suspended"]) != 0:
        return None
    return r


# ---------------------------------------------------------------------------
# Experiment 1: Pure Sharp Cross-Book Line-Shopping Sensitivity
# ---------------------------------------------------------------------------

def run_experiment_1(
    matches: pd.DataFrame,
    grouped_h2h: dict[str, pd.DataFrame],
) -> dict[str, Any]:
    slices_min = [360, 180, 60, 30, 15]
    rules = {
        "Rule_A_strict": {"min_ev": 0.02, "max_ev": 0.15, "max_odds": 3.00, "min_dev": 2},
        "Rule_B_single_2pct": {"min_ev": 0.02, "max_ev": 0.12, "max_odds": 3.00, "min_dev": 1},
        "Rule_C_single_3pct": {"min_ev": 0.03, "max_ev": 0.15, "max_odds": 3.00, "min_dev": 1},
    }

    # Pre-compute Pinnacle closing prob per match
    p_close_map: dict[str, float] = {}
    for mid, grp in grouped_h2h.items():
        pin = grp[(grp["bookmaker"] == "pinnacle") & (grp["is_suspended"] == 0)]
        if pin.empty:
            continue
        cr = pin.iloc[-1]
        p_close_map[mid] = devig_two_way(float(cr["odds_home"]), float(cr["odds_away"]))["p_power"]

    summary_grid: dict[str, dict[str, Any]] = {}
    book_breakdown: dict[str, dict[str, Any]] = {}

    for s_min in slices_min:
        s_label = f"T-{s_min // 60}h" if s_min >= 60 else f"T-{s_min}m"
        summary_grid[s_label] = {}
        bets_by_rule: dict[str, list[dict[str, Any]]] = {rname: [] for rname in rules}

        for m in matches.itertuples(index=False):
            mid = m.match_id
            if mid not in p_close_map:
                continue
            grp = grouped_h2h.get(mid)
            if grp is None or grp.empty:
                continue
            tip_ts = pd.Timestamp(m.tipoff_utc)
            if tip_ts.tzinfo is None:
                tip_ts = tip_ts.tz_localize("UTC")
            as_of = tip_ts - pd.Timedelta(minutes=s_min)

            pin_r = _active_quote_row(grp[grp["bookmaker"] == "pinnacle"], as_of)
            if pin_r is None:
                continue
            p_sh_h = devig_two_way(float(pin_r["odds_home"]), float(pin_r["odds_away"]))["p_power"]
            p_sh_a = 1.0 - p_sh_h
            p_cl_h = p_close_map[mid]
            y_h = int(m.home_win)

            soft_quotes: list[tuple[str, float, float]] = []
            for bm in SOFT_BOOKS:
                sr = _active_quote_row(grp[grp["bookmaker"] == bm], as_of)
                if sr is not None:
                    soft_quotes.append((bm, float(sr["odds_home"]), float(sr["odds_away"])))
            if not soft_quotes:
                continue

            for rname, rcfg in rules.items():
                min_ev, max_ev, max_o, min_dev = rcfg["min_ev"], rcfg["max_ev"], rcfg["max_odds"], rcfg["min_dev"]
                dev_h = sum(1 for _, oh, _ in soft_quotes if p_sh_h * oh - 1.0 >= min_ev)
                dev_a = sum(1 for _, _, oa in soft_quotes if p_sh_a * oa - 1.0 >= min_ev)

                best_cand = None
                best_ev = -1e9
                for bm, oh, oa in soft_quotes:
                    # Home side
                    ev_h = p_sh_h * oh - 1.0
                    if dev_h >= min_dev and min_ev <= ev_h <= max_ev and oh <= max_o and ev_h > best_ev:
                        best_ev = ev_h
                        best_cand = (bm, "home", oh, p_cl_h, y_h == 1, ev_h)
                    # Away side
                    ev_a = p_sh_a * oa - 1.0
                    if dev_a >= min_dev and min_ev <= ev_a <= max_ev and oa <= max_o and ev_a > best_ev:
                        best_ev = ev_a
                        best_cand = (bm, "away", oa, 1.0 - p_cl_h, y_h == 0, ev_a)

                if best_cand is not None:
                    bm, side, o_exec, p_cl, won, ev = best_cand
                    bets_by_rule[rname].append(
                        {
                            "match_id": mid,
                            "bookmaker": bm,
                            "side": side,
                            "odds": o_exec,
                            "p_close": p_cl,
                            "won": won,
                            "ev": ev,
                            "clv": p_cl * o_exec - 1.0,
                            "pnl_unit": (o_exec - 1.0) if won else -1.0,
                        }
                    )

        for rname, blist in bets_by_rule.items():
            if not blist:
                summary_grid[s_label][rname] = {
                    "n_bets": 0, "mean_clv": 0.0, "win_rate": 0.0, "flat_roi": 0.0,
                    "perm_p_vs_close": 1.0, "perm_p_vs_fair": 1.0,
                }
                continue
            bdf = pd.DataFrame(blist)
            odds_arr = bdf["odds"].to_numpy(dtype=float)
            won_arr = bdf["won"].to_numpy(dtype=bool)
            p_cl_arr = bdf["p_close"].to_numpy(dtype=float)
            summary_grid[s_label][rname] = {
                "n_bets": int(len(bdf)),
                "mean_clv": round(float(bdf["clv"].mean()), 5),
                "win_rate": round(float(bdf["won"].mean()), 4),
                "flat_roi": round(float(bdf["pnl_unit"].mean()), 5),
                "perm_p_vs_close": round(_perm_p_flat_roi(odds_arr, won_arr, p_cl_arr), 4),
                "perm_p_vs_fair": round(_perm_p_flat_roi(odds_arr, won_arr, 1.0 / odds_arr), 4),
            }

        # Bookmaker breakdown on Rule B (single-book 2%-12%)
        bdf_b = pd.DataFrame(bets_by_rule["Rule_B_single_2pct"])
        if not bdf_b.empty:
            bk_stats: dict[str, Any] = {}
            for bm in SOFT_BOOKS:
                sub = bdf_b[bdf_b["bookmaker"] == bm]
                if sub.empty:
                    bk_stats[bm] = {"n_bets": 0, "mean_clv": 0.0, "flat_roi": 0.0, "win_rate": 0.0}
                else:
                    bk_stats[bm] = {
                        "n_bets": int(len(sub)),
                        "mean_clv": round(float(sub["clv"].mean()), 5),
                        "flat_roi": round(float(sub["pnl_unit"].mean()), 5),
                        "win_rate": round(float(sub["won"].mean()), 4),
                    }
            book_breakdown[s_label] = bk_stats

    return {"slice_rule_grid": summary_grid, "rule_B_bookmaker_breakdown": book_breakdown}


# ---------------------------------------------------------------------------
# Experiment 2: Mid-Game T-6h & T-3h Residual Audit (Task 2a + Task 2b CLV Reg)
# ---------------------------------------------------------------------------

def _fit_predict_fold_ridge(X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray, alpha: float = 50.0) -> np.ndarray:
    d = X_tr.shape[1]
    X_tr_i = X_tr.copy()
    X_te_i = X_te.copy()
    for j in range(d):
        fin = np.isfinite(X_tr_i[:, j])
        med = float(np.median(X_tr_i[fin, j])) if fin.any() else 0.0
        X_tr_i[~fin, j] = med
        X_te_i[~np.isfinite(X_te_i[:, j]), j] = med
    mu = np.mean(X_tr_i, axis=0)
    sd = np.std(X_tr_i, axis=0)
    sd = np.where(sd < 1e-8, 1.0, sd)
    model = Ridge(alpha=alpha)
    model.fit((X_tr_i - mu) / sd, y_tr)
    return model.predict((X_te_i - mu) / sd)


def _fit_predict_fold_lgbm_reg(X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray) -> np.ndarray:
    n = len(y_tr)
    cut = int(n * 0.80)
    params = {
        "objective": "regression",
        "metric": "rmse",
        "learning_rate": 0.02,
        "num_leaves": 7,
        "max_depth": 3,
        "min_child_samples": 40,
        "lambda_l2": 25.0,
        "feature_fraction": 0.75,
        "bagging_fraction": 0.80,
        "bagging_freq": 1,
        "verbose": -1,
        "seed": 42,
    }
    dtr = lgb.Dataset(X_tr[:cut], label=y_tr[:cut])
    dva = lgb.Dataset(X_tr[cut:], label=y_tr[cut:], reference=dtr)
    booster = lgb.train(
        params,
        dtr,
        num_boost_round=300,
        valid_sets=[dva],
        callbacks=[lgb.early_stopping(30, verbose=False)],
    )
    return booster.predict(X_te)


def run_experiment_2(
    matches: pd.DataFrame,
    grouped_all: dict[str, pd.DataFrame],
) -> dict[str, Any]:
    out: dict[str, Any] = {}

    for s_min, s_label in ((360, "T-6h"), (180, "T-3h")):
        rows: list[dict[str, Any]] = []
        for m in matches.itertuples(index=False):
            grp = grouped_all.get(m.match_id)
            if grp is None or grp.empty:
                continue
            tip_ts = pd.Timestamp(m.tipoff_utc)
            if tip_ts.tzinfo is None:
                tip_ts = tip_ts.tz_localize("UTC")
            as_of = tip_ts - pd.Timedelta(minutes=s_min)

            pin_h2h = grp[(grp["bookmaker"] == "pinnacle") & (grp["market_type"] == "h2h") & (grp["is_suspended"] == 0)]
            if pin_h2h.empty:
                continue
            close_r = pin_h2h.iloc[-1]
            p_close_h = devig_two_way(float(close_r["odds_home"]), float(close_r["odds_away"]))["p_power"]

            dec_r = _active_quote_row(pin_h2h, as_of)
            if dec_r is None:
                continue
            p_sharp_h = devig_two_way(float(dec_r["odds_home"]), float(dec_r["odds_away"]))["p_power"]
            delta_logit = prob_to_logit(p_close_h) - prob_to_logit(p_sharp_h)

            feats = build_features(grp, as_of_utc=as_of, tolerance_min=30)
            rec: dict[str, Any] = {
                "match_id": m.match_id,
                "tipoff_utc": tip_ts,
                "home_win": int(m.home_win),
                "p_sharp_home": float(p_sharp_h),
                "p_close_home": float(p_close_h),
                "pin_odds_home_now": float(dec_r["odds_home"]),
                "pin_odds_away_now": float(dec_r["odds_away"]),
                "delta_logit": float(delta_logit),
            }
            rec.update(feats)
            rows.append(rec)

        df_s = pd.DataFrame(rows).sort_values("tipoff_utc", kind="mergesort").reset_index(drop=True)
        X_all = df_s[list(FEATURE_COLUMNS)].to_numpy(dtype=np.float64)
        y_win = df_s["home_win"].to_numpy(dtype=np.float64)
        y_dl = df_s["delta_logit"].to_numpy(dtype=np.float64)
        p_sh = df_s["p_sharp_home"].to_numpy(dtype=np.float64)

        min_tr = min(350, max(150, int(len(df_s) * 0.40)))
        fold_sz = 120

        oos_idx: list[int] = []
        p_t1_list, p_t2_list = [], []
        pred_dl_ridge, pred_dl_lgbm = [], []

        for tr_end in range(min_tr, len(df_s), fold_sz):
            te_end = min(tr_end + fold_sz, len(df_s))
            if te_end <= tr_end:
                break
            X_tr, X_te = X_all[:tr_end], X_all[tr_end:te_end]

            # Task 2a: home_win residual models
            t1 = FoldOffsetLogitModel(l2_reg=10.0).fit(X_tr, y_win[:tr_end], p_sh[:tr_end])
            p_t1_list.extend(t1.predict_proba(X_te, p_sh[tr_end:te_end]).tolist())

            ov = {"min_child_samples": 40} if tr_end < 500 else None
            b2, a2 = fit_residual_lgbm_temporal_split(X_tr, y_win[:tr_end], p_sh[:tr_end], params_override=ov)
            p_t2_list.extend(predict_residual_lgbm(b2, a2, X_te, p_sh[tr_end:te_end]).tolist())

            # Task 2b: delta_logit regression (Ridge & shallow LightGBM)
            pred_dl_ridge.extend(_fit_predict_fold_ridge(X_tr, y_dl[:tr_end], X_te).tolist())
            pred_dl_lgbm.extend(_fit_predict_fold_lgbm_reg(X_tr, y_dl[:tr_end], X_te).tolist())

            oos_idx.extend(range(tr_end, te_end))

        df_oos = df_s.iloc[oos_idx].reset_index(drop=True)
        y_win_oos = df_oos["home_win"].to_numpy(dtype=float)
        y_dl_oos = df_oos["delta_logit"].to_numpy(dtype=float)
        p_sh_oos = df_oos["p_sharp_home"].to_numpy(dtype=float)

        # Task 2a evaluation
        gate_2a = evaluate_promotion_gates(
            y_oos=y_win_oos,
            p_sharp_oos=p_sh_oos,
            p_models_dict={"tier1_logit": np.asarray(p_t1_list), "tier2_lgbm": np.asarray(p_t2_list)},
            sim_bets_df=pd.DataFrame(),
            n_perm=1000,
        )

        # Task 2b evaluation (Ridge & LGBM)
        reg_eval: dict[str, Any] = {}
        for mname, preds in (("ridge", np.asarray(pred_dl_ridge)), ("shallow_lgbm", np.asarray(pred_dl_lgbm))):
            nz = np.abs(y_dl_oos) > 1e-4
            dir_acc = float(np.mean(np.sign(preds[nz]) == np.sign(y_dl_oos[nz]))) if nz.any() else 0.5
            r_val, r_p = pearsonr(preds, y_dl_oos) if np.std(preds) > 1e-12 else (0.0, 1.0)

            # Early positioning on Pinnacle for top 30% strongest predicted moves
            thr = float(np.quantile(np.abs(preds), 0.70))
            sel_mask = np.abs(preds) >= max(thr, 1e-4)
            clv_list, odds_list, won_list, p_cl_list = [], [], [], []
            for i in np.where(sel_mask)[0]:
                buy_home = preds[i] > 0.0
                o_now = float(df_oos.loc[i, "pin_odds_home_now"] if buy_home else df_oos.loc[i, "pin_odds_away_now"])
                p_cl = float(df_oos.loc[i, "p_close_home"] if buy_home else (1.0 - df_oos.loc[i, "p_close_home"]))
                won = (int(df_oos.loc[i, "home_win"]) == 1) if buy_home else (int(df_oos.loc[i, "home_win"]) == 0)
                clv_list.append(p_cl * o_now - 1.0)
                odds_list.append(o_now)
                won_list.append(won)
                p_cl_list.append(p_cl)

            odds_a = np.asarray(odds_list, dtype=float)
            won_a = np.asarray(won_list, dtype=bool)
            p_cl_a = np.asarray(p_cl_list, dtype=float)
            flat_roi = float(np.mean(np.where(won_a, odds_a - 1.0, -1.0))) if len(odds_a) else 0.0

            reg_eval[mname] = {
                "dir_accuracy": round(dir_acc, 4),
                "pearson_r": round(float(r_val), 4),
                "pearson_p": round(float(r_p), 4),
                "top30pct_n_bets": int(len(odds_a)),
                "top30pct_mean_clv_on_pin": round(float(np.mean(clv_list)), 5) if clv_list else 0.0,
                "top30pct_flat_roi_on_pin": round(flat_roi, 5),
                "top30pct_perm_p_vs_fair": round(_perm_p_flat_roi(odds_a, won_a, 1.0 / odds_a), 4),
            }

        out[s_label] = {
            "usable_matches": int(len(df_s)),
            "oos_matches": int(len(df_oos)),
            "task_2a_home_win": gate_2a["models"],
            "task_2b_clv_regression": reg_eval,
        }

    return out


def main() -> None:
    db_path = ROOT_DIR / "data" / "oddspapi_nba_history.db"
    conn = get_connection(db_path)
    try:
        matches = pd.read_sql_query(
            "SELECT match_id, tipoff_utc, home_team, away_team, home_win FROM matches WHERE home_win IS NOT NULL ORDER BY tipoff_utc ASC",
            conn,
        )
        all_snaps = load_snapshots_df(conn)
    finally:
        conn.close()

    all_snaps = all_snaps.sort_values("captured_utc", kind="mergesort")
    grouped_all = {mid: grp for mid, grp in all_snaps.groupby("match_id", sort=False)}
    h2h_snaps = all_snaps[all_snaps["market_type"] == "h2h"]
    grouped_h2h = {mid: grp for mid, grp in h2h_snaps.groupby("match_id", sort=False)}

    exp1 = run_experiment_1(matches, grouped_h2h)
    exp2 = run_experiment_2(matches, grouped_all)

    report = {
        "db_path": str(db_path),
        "total_settled_matches": int(len(matches)),
        "experiment_1_pure_sharp_sensitivity": exp1,
        "experiment_2_midgame_residual_and_clv_reg": exp2,
    }
    out_file = ROOT_DIR / "data" / "edge_landscape_report.json"
    out_file.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
