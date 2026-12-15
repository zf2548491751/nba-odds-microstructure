"""
scripts/research_midgame_movement.py — Rigorous Mid-Game Movement Prediction Exam (T-6h / T-3h / T-1h)
for NBA Spreads & Totals on 957 Real Multi-Line Games.

Strict Zero-Leakage & Safety Guarantees:
1. Reads EXCLUSIVELY read-only from:
   - data/oddspapi_nba_multiline_history.db (spreads & totals multi-line snapshots)
   - data/oddspapi_nba_history.db (H2H Pinnacle snapshots for cross-market spreads divergence)
   NEVER modifies live DB data/nba_odds_market.db, config/settings.yaml, or any safety locks.
2. Prediction Targets (strictly anchored to as_of_utc Pinnacle main line L_t; NEVER closing-selected):
   - Primary target:   delta_p = p_close(L_t) - p_t(L_t) (exact_close preferred; adjacent-line
                       Logit interpolation fallback with exact_coverage explicitly reported).
   - Auxiliary target: delta_L = L_close - L_t (and directional >=0.5pt line jump accuracy).
3. Pure-Causal Features (first-line physical cutoff captured_utc <= as_of_utc):
   - Cross-market divergence (spreads only): fold-isolated linear mapping from H2H Pinnacle
     logit(p_home) -> implied_spread_from_h2h - current_pin_spread_line (NEVER global fit!).
   - Jump pressure & Steam velocity: line_pressure (p_t - 0.5), abs_line_pressure,
     Pinnacle & market 15m-vs-60m tick velocity burst ratio, 6-book main-line std,
     soft_line_lag_pts (mean & max abs), sharp_soft_gap_now, sharp_vig_now, shin_z_now.
   - Historical shifts: causal 30m / 60m / 180m main-line shifts & same-line Logit shifts.
4. Expanding Walk-Forward (Ridge vs Shallow LightGBM) + Practical Trading Backtests:
   - Strategy (a) Pure Trend Betting: |pred_delta_p| >= 0.02 / 0.03 on fresh live soft books.
   - Strategy (b) Dual-Signal Stacking: static EV in [0.5%, 2.0%] + pred_delta_p -> total >= 3.0%
     (capped <= 12% dirty guard) on fresh live soft books.
   - All bets settled against real exact_close CLV, flat ROI (Push=0.0), ex_post_alive_rate,
     and 10,000 Push-conditioned Monte Carlo permutations.
"""
from __future__ import annotations

import argparse
import json
import logging
import sqlite3
import sys
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.linear_model import Ridge

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from scripts._spreads_totals_common import (
    SOFT_BOOKS,
    ActiveQuote,
    build_pinnacle_close_map,
    get_active_lines_causal,
    load_multiline_db_readonly,
    perm_p_conditioned_on_non_push,
    pick_main_line,
    resolve_closing_clv_tiered,
    settle_outcome,
)
from src.input.devig import devig_two_way, prob_to_logit

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("research_midgame_movement")

DEFAULT_MULTILINE_DB = ROOT_DIR / "data" / "oddspapi_nba_multiline_history.db"
DEFAULT_H2H_DB = ROOT_DIR / "data" / "oddspapi_nba_history.db"
DEFAULT_REPORT_OUT = ROOT_DIR / "data" / "midgame_movement_report.json"

MIDGAME_SLICES: tuple[tuple[int, str], ...] = ((360, "T-6h"), (180, "T-3h"), (60, "T-1h"))

BASE_MOVEMENT_FEATURES: tuple[str, ...] = (
    # Jump pressure & Steam velocity
    "line_pressure",
    "abs_line_pressure",
    "steam_vel_pin_15m_vs_60m",
    "steam_vel_mkt_15m_vs_60m",
    "pin_ticks_15m",
    "mkt_ticks_15m",
    "all_books_main_line_std",
    "soft_line_lag_pts_mean",
    "soft_line_lag_pts_max_abs",
    "sharp_soft_gap_now",
    "sharp_vig_now",
    "shin_z_now",
    "active_soft_count",
    # Causal historical shifts (30m / 60m / 180m)
    "sharp_line_shift_30m",
    "sharp_line_shift_60m",
    "sharp_line_shift_180m",
    "sharp_dlogit_30m",
    "sharp_dlogit_60m",
    "sharp_dlogit_180m",
    # Structural line properties
    "is_integer_line",
    "abs_main_line",
)


def load_pinnacle_h2h_readonly(h2h_db: Path) -> dict[str, pd.DataFrame]:
    """Load Pinnacle pre-game H2H snapshots read-only from oddspapi_nba_history.db."""
    if not h2h_db.exists():
        logger.warning("H2H DB not found at %s; cross-market H2H feature will be NaN.", h2h_db)
        return {}
    conn = sqlite3.connect(f"file:{h2h_db.resolve()}?mode=ro", uri=True)
    try:
        df = pd.read_sql_query(
            """
            SELECT match_id, captured_utc, last_seen_utc, odds_home, odds_away, is_suspended
              FROM odds_snapshots
             WHERE market_type = 'h2h'
               AND bookmaker = 'pinnacle'
               AND mins_to_tipoff > 0
             ORDER BY match_id ASC, captured_utc ASC
            """,
            conn,
        )
    finally:
        conn.close()
    if df.empty:
        return {}
    df["captured_utc"] = pd.to_datetime(df["captured_utc"], utc=True)
    df["last_seen_utc"] = pd.to_datetime(df["last_seen_utc"], utc=True)
    df["odds_home"] = df["odds_home"].astype(float)
    df["odds_away"] = df["odds_away"].astype(float)
    df["is_suspended"] = df["is_suspended"].astype(int)
    return {mid: grp for mid, grp in df.groupby("match_id", sort=False)}


def get_pinnacle_h2h_logit_causal(
    df_h2h_pin: pd.DataFrame | None,
    as_of: pd.Timestamp,
) -> float:
    """Pure-causal Pinnacle H2H home win logit at as_of (strictly captured_utc <= as_of <= last_seen_utc)."""
    if df_h2h_pin is None or df_h2h_pin.empty:
        return float("nan")
    sub = df_h2h_pin[df_h2h_pin["captured_utc"] <= as_of]
    if sub.empty:
        return float("nan")
    r = sub.iloc[-1]
    if r["last_seen_utc"] < as_of or int(r["is_suspended"]) != 0:
        return float("nan")
    oh, oa = float(r["odds_home"]), float(r["odds_away"])
    if not (1.01 < oh < 50.0 and 1.01 < oa < 50.0):
        return float("nan")
    p_h = devig_two_way(oh, oa)["p_power"]
    return float(prob_to_logit(p_h))


def extract_midgame_features_and_targets(
    snaps_match: pd.DataFrame,
    df_h2h_pin: pd.DataFrame | None,
    as_of: pd.Timestamp,
    tip_ts: pd.Timestamp,
    *,
    market_type: str,
) -> dict[str, Any] | None:
    """
    Build one match's strictly causal mid-game feature vector at as_of, plus
    exact/interpolated closing targets anchored to as_of's Pinnacle main line L_t.
    """
    # --- TARGETS (closing state at tipoff - 1s, strictly separated from features) ---
    pin_all = snaps_match[snaps_match["bookmaker"] == "pinnacle"]
    if pin_all.empty:
        return None
    close_ts = tip_ts - pd.Timedelta(seconds=1)
    pin_close_lines = get_active_lines_causal(pin_all, close_ts, tolerance_min=15.0)
    l_close = pick_main_line(pin_close_lines)
    if l_close is None:
        return None
    pin_close_map = {lv: q.p_power for lv, q in pin_close_lines.items()}

    # --- MANDATORY PHYSICAL CUTOFF FOR ALL FEATURES: captured_utc <= as_of ---
    df_causal = snaps_match[snaps_match["captured_utc"] <= as_of]
    if df_causal.empty:
        return None

    df_pin_c = df_causal[df_causal["bookmaker"] == "pinnacle"]
    pin_now_lines = get_active_lines_causal(df_pin_c, as_of, tolerance_min=0.0)
    l_now = pick_main_line(pin_now_lines)
    if l_now is None:
        return None
    q_now = pin_now_lines[l_now]
    p_now = float(q_now.p_power)
    logit_now = float(prob_to_logit(p_now))

    # Resolve closing probability for the SAME line l_now (exact_close preferred, else interp_close)
    first_side = "home" if market_type == "spreads" else "over"
    p_close_lt, _, close_tier = resolve_closing_clv_tiered(
        pin_close_map, l_now, first_side, q_now.odds_home, max_interp_gap=2.0
    )
    if p_close_lt is None:
        return None

    delta_p = float(p_close_lt - p_now)
    delta_L = float(l_close - l_now)

    feats: dict[str, float] = {c: float("nan") for c in BASE_MOVEMENT_FEATURES}
    feats["line_pressure"] = float(p_now - 0.5)
    feats["abs_line_pressure"] = float(abs(p_now - 0.5))
    feats["sharp_vig_now"] = float(q_now.vig)
    feats["shin_z_now"] = float(q_now.shin_z)
    feats["is_integer_line"] = 1.0 if abs(l_now - round(l_now)) < 1e-6 else 0.0
    feats["abs_main_line"] = float(abs(l_now))

    # Steam velocity: tick update rate in last 15m vs average 15m rate in last 60m
    t_15 = as_of - pd.Timedelta(minutes=15)
    t_60 = as_of - pd.Timedelta(minutes=60)
    pin_15 = int(((df_pin_c["captured_utc"] >= t_15) & (df_pin_c["is_suspended"] == 0)).sum())
    pin_60 = int(((df_pin_c["captured_utc"] >= t_60) & (df_pin_c["is_suspended"] == 0)).sum())
    mkt_15 = int(((df_causal["captured_utc"] >= t_15) & (df_causal["is_suspended"] == 0)).sum())
    mkt_60 = int(((df_causal["captured_utc"] >= t_60) & (df_causal["is_suspended"] == 0)).sum())

    feats["pin_ticks_15m"] = float(pin_15)
    feats["mkt_ticks_15m"] = float(mkt_15)
    feats["steam_vel_pin_15m_vs_60m"] = float(pin_15 / max(pin_60 / 4.0, 0.25))
    feats["steam_vel_mkt_15m_vs_60m"] = float(mkt_15 / max(mkt_60 / 4.0, 0.25))

    # Causal historical shifts (30m / 60m / 180m)
    for mins, label in ((30, "30m"), (60, "60m"), (180, "180m")):
        ts_past = as_of - pd.Timedelta(minutes=mins)
        past_lines = get_active_lines_causal(df_pin_c, ts_past, tolerance_min=0.0)
        l_past = pick_main_line(past_lines)
        if l_past is not None:
            feats[f"sharp_line_shift_{label}"] = float(l_now - l_past)
        if l_now in past_lines:
            feats[f"sharp_dlogit_{label}"] = float(logit_now - prob_to_logit(past_lines[l_now].p_power))

    # Cross-book main-line dispersion & soft-book quotes for practical trading backtest
    all_main_lines: list[float] = [l_now]
    soft_lags: list[float] = []
    soft_same_logits: list[float] = []
    soft_candidates: list[dict[str, Any]] = []

    for bm in SOFT_BOOKS:
        bm_all = snaps_match[snaps_match["bookmaker"] == bm]
        bm_c = df_causal[df_causal["bookmaker"] == bm]
        s_lines = get_active_lines_causal(bm_c, as_of, tolerance_min=0.0)
        s_ml = pick_main_line(s_lines)
        if s_ml is not None:
            all_main_lines.append(s_ml)
            soft_lags.append(float(l_now - s_ml))
        if l_now in s_lines:
            sq: ActiveQuote = s_lines[l_now]
            soft_same_logits.append(float(prob_to_logit(sq.p_power)))
            age_min = (as_of - sq.captured_utc).total_seconds() / 60.0
            ex_post_alive = not bm_all[(bm_all["line_value"] == l_now) & (bm_all["captured_utc"] > as_of)].empty
            soft_candidates.append(
                {
                    "bookmaker": bm,
                    "odds_first": sq.odds_home,
                    "odds_second": sq.odds_away,
                    "age_min": float(age_min),
                    "ex_post_alive": bool(ex_post_alive),
                }
            )

    feats["active_soft_count"] = float(len(soft_lags))
    if len(all_main_lines) >= 2:
        feats["all_books_main_line_std"] = float(np.std(all_main_lines, ddof=0))
    if soft_lags:
        feats["soft_line_lag_pts_mean"] = float(np.mean(soft_lags))
        feats["soft_line_lag_pts_max_abs"] = float(np.max(np.abs(soft_lags)))
    if soft_same_logits:
        feats["sharp_soft_gap_now"] = float(logit_now - float(np.mean(soft_same_logits)))

    h2h_logit = get_pinnacle_h2h_logit_causal(df_h2h_pin, as_of) if market_type == "spreads" else float("nan")

    return {
        "l_now": float(l_now),
        "l_close": float(l_close),
        "p_now": p_now,
        "p_close_lt": float(p_close_lt),
        "close_tier": close_tier,
        "delta_p": delta_p,
        "delta_L": delta_L,
        "h2h_logit_causal": h2h_logit,
        "soft_candidates": soft_candidates,
        "features": feats,
    }


def _fit_fold_h2h_divergence(
    h2h_tr: np.ndarray,
    spread_tr: np.ndarray,
    h2h_te: np.ndarray,
    spread_te: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Strictly fold-isolated linear mapping: implied_spread = a * h2h_logit + b
    fitted ONLY on training fold, returning divergence = implied_spread - current_spread.
    """
    valid = np.isfinite(h2h_tr) & np.isfinite(spread_tr)
    if np.sum(valid) < 30:
        return np.full(len(h2h_tr), np.nan), np.full(len(h2h_te), np.nan)
    coef = np.polyfit(h2h_tr[valid], spread_tr[valid], deg=1)
    a, b = float(coef[0]), float(coef[1])
    div_tr = np.where(np.isfinite(h2h_tr), (a * h2h_tr + b) - spread_tr, np.nan)
    div_te = np.where(np.isfinite(h2h_te), (a * h2h_te + b) - spread_te, np.nan)
    return div_tr, div_te


def _fit_predict_ridge(X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray, alpha: float = 100.0) -> np.ndarray:
    X_tr_i = X_tr.copy()
    X_te_i = X_te.copy()
    for j in range(X_tr.shape[1]):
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


def _fit_predict_lgbm_reg(X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    n = len(y_tr)
    cut = int(n * 0.80)
    params = {
        "objective": "regression",
        "metric": "rmse",
        "learning_rate": 0.02,
        "num_leaves": 7,
        "max_depth": 3,
        "min_child_samples": 35,
        "lambda_l2": 30.0,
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
    return booster.predict(X_te), booster.feature_importance(importance_type="gain")


def _eval_regression_metrics(y_true: np.ndarray, y_pred: np.ndarray, is_line_target: bool = False) -> dict[str, Any]:
    r_val, r_p = pearsonr(y_pred, y_true) if np.std(y_pred) > 1e-12 else (0.0, 1.0)
    rho_val, rho_p = spearmanr(y_pred, y_true) if np.std(y_pred) > 1e-12 else (0.0, 1.0)

    nz = np.abs(y_true) > (0.25 if is_line_target else 1e-4)
    dir_acc_all = float(np.mean(np.sign(y_pred[nz]) == np.sign(y_true[nz]))) if nz.any() else 0.5

    thr20 = float(np.quantile(np.abs(y_pred), 0.80))
    top20 = (np.abs(y_pred) >= max(thr20, 1e-6)) & nz
    top20_acc = float(np.mean(np.sign(y_pred[top20]) == np.sign(y_true[top20]))) if top20.any() else 0.5

    res: dict[str, Any] = {
        "pearson_r": round(float(r_val), 4),
        "pearson_p": round(float(r_p), 4),
        "spearman_rho": round(float(rho_val), 4),
        "spearman_p": round(float(rho_p), 4),
        "dir_acc_all": round(dir_acc_all, 4),
        "top20pct_dir_acc": round(top20_acc, 4),
        "top20pct_n": int(np.sum(top20)),
    }
    if is_line_target:
        jump_mask = np.abs(y_true) >= 0.5
        jump_acc = float(np.mean(np.sign(y_pred[jump_mask]) == np.sign(y_true[jump_mask]))) if jump_mask.any() else 0.5
        res["jump_ge_05_n"] = int(np.sum(jump_mask))
        res["jump_ge_05_dir_acc"] = round(jump_acc, 4)
    return res


def _summarize_strategy_bets(blist: list[dict[str, Any]], n_perm: int = 10000) -> dict[str, Any]:
    if not blist:
        return {
            "n_bets": 0,
            "push_rate": 0.0,
            "exact_clv_coverage": 0.0,
            "mean_exact_clv": None,
            "flat_roi_all": 0.0,
            "ex_post_alive_rate": 0.0,
            "perm_p_vs_close": 1.0,
            "perm_p_vs_fair": 1.0,
        }
    bdf = pd.DataFrame(blist)
    n = len(bdf)
    n_push = int((bdf["status"] == "PUSH").sum())
    exact_sub = bdf[bdf["close_tier"] == "exact_close"]
    odds_arr = bdf["odds"].to_numpy(dtype=np.float64)
    status_arr = bdf["status"].to_numpy(dtype=object)
    p_fair = 1.0 / odds_arr
    p_cl = bdf["p_close"].to_numpy(dtype=np.float64)
    p_cl_perm = np.where(np.isfinite(p_cl), p_cl, p_fair)

    return {
        "n_bets": int(n),
        "push_rate": round(n_push / n, 4),
        "exact_clv_coverage": round(len(exact_sub) / n, 4),
        "mean_exact_clv": round(float(exact_sub["clv"].mean()), 5) if not exact_sub.empty else None,
        "flat_roi_all": round(float(bdf["pnl_unit"].mean()), 5),
        "ex_post_alive_rate": round(float(bdf["ex_post_alive"].mean()), 4),
        "perm_p_vs_close": round(perm_p_conditioned_on_non_push(odds_arr, status_arr, p_cl_perm, n_perm=n_perm), 4),
        "perm_p_vs_fair": round(perm_p_conditioned_on_non_push(odds_arr, status_arr, p_fair, n_perm=n_perm), 4),
    }


def _simulate_midgame_strategies(
    df_oos: pd.DataFrame,
    pred_dp: np.ndarray,
    market_type: str,
    *,
    fresh_min: float = 60.0,
    n_perm: int = 10000,
) -> dict[str, Any]:
    side_names = ("home", "away") if market_type == "spreads" else ("over", "under")
    strat_bets: dict[str, list[dict[str, Any]]] = {
        "A1_pure_trend_2pct": [],
        "A2_pure_trend_3pct": [],
        "B_dual_signal_stack_3pct": [],
    }

    for i, row in df_oos.reset_index(drop=True).iterrows():
        dp_hat = float(pred_dp[i])
        p_now = float(row["p_now"])
        p_cl = float(row["p_close_lt"])
        l_now = float(row["l_now"])
        hs, aws = int(row["home_score"]), int(row["away_score"])
        close_tier = str(row["close_tier"])

        cands = [c for c in row["soft_candidates"] if c["age_min"] <= fresh_min]
        if not cands:
            continue

        # Strategy A: Pure trend prediction (|dp_hat| >= 0.02 or >= 0.03) -> pick highest odds soft book on predicted side
        for thr, key in ((0.02, "A1_pure_trend_2pct"), (0.03, "A2_pure_trend_3pct")):
            if abs(dp_hat) >= thr:
                buy_first = dp_hat > 0.0
                sname = side_names[0] if buy_first else side_names[1]
                best_c = max(cands, key=lambda c: c["odds_first"] if buy_first else c["odds_second"])
                o_ex = float(best_c["odds_first"] if buy_first else best_c["odds_second"])
                if o_ex <= 3.00:
                    p_cl_side = p_cl if buy_first else (1.0 - p_cl)
                    st = settle_outcome(market_type, sname, l_now, hs, aws)
                    pnl_u = 0.0 if st == "PUSH" else ((o_ex - 1.0) if st == "WON" else -1.0)
                    strat_bets[key].append(
                        {
                            "odds": o_ex,
                            "p_close": p_cl_side,
                            "clv": p_cl_side * o_ex - 1.0,
                            "close_tier": close_tier,
                            "status": st,
                            "pnl_unit": pnl_u,
                            "ex_post_alive": best_c["ex_post_alive"],
                        }
                    )

        # Strategy B: Dual-Signal Stacking (static_ev in [0.5%, 2.0%] + pred_dp -> total_ev >= 3.0%, <= 12%)
        best_dual = None
        best_total_ev = -1e9
        for c in cands:
            for side_idx, sname in enumerate(side_names):
                buy_first = side_idx == 0
                p_sh = p_now if buy_first else (1.0 - p_now)
                o_ex = float(c["odds_first"] if buy_first else c["odds_second"])
                if o_ex > 3.00:
                    continue
                static_ev = p_sh * o_ex - 1.0
                dp_side = dp_hat if buy_first else -dp_hat
                total_ev = (p_sh + dp_side) * o_ex - 1.0
                if 0.005 <= static_ev <= 0.020 and 0.030 <= total_ev <= 0.12 and total_ev > best_total_ev:
                    best_total_ev = total_ev
                    best_dual = (c, sname, buy_first, o_ex)

        if best_dual is not None:
            c, sname, buy_first, o_ex = best_dual
            p_cl_side = p_cl if buy_first else (1.0 - p_cl)
            st = settle_outcome(market_type, sname, l_now, hs, aws)
            pnl_u = 0.0 if st == "PUSH" else ((o_ex - 1.0) if st == "WON" else -1.0)
            strat_bets["B_dual_signal_stack_3pct"].append(
                {
                    "odds": o_ex,
                    "p_close": p_cl_side,
                    "clv": p_cl_side * o_ex - 1.0,
                    "close_tier": close_tier,
                    "status": st,
                    "pnl_unit": pnl_u,
                    "ex_post_alive": c["ex_post_alive"],
                }
            )

    return {k: _summarize_strategy_bets(v, n_perm=n_perm) for k, v in strat_bets.items()}


def run_midgame_market_study(
    matches: pd.DataFrame,
    snaps_market: pd.DataFrame,
    h2h_map: dict[str, pd.DataFrame],
    market_type: str,
    *,
    min_train_size: int = 350,
    test_fold_size: int = 120,
    n_perm: int = 10000,
) -> dict[str, Any]:
    grouped = {mid: grp for mid, grp in snaps_market.groupby("match_id", sort=False)}
    matches_ord = matches.sort_values(["tipoff_utc", "match_id"], kind="mergesort").reset_index(drop=True)
    out: dict[str, Any] = {}

    for s_min, s_label in MIDGAME_SLICES:
        rows: list[dict[str, Any]] = []
        for m in matches_ord.itertuples(index=False):
            grp = grouped.get(m.match_id)
            if grp is None or grp.empty:
                continue
            tip_ts = pd.Timestamp(m.tipoff_utc)
            if tip_ts.tzinfo is None:
                tip_ts = tip_ts.tz_localize("UTC")
            as_of = tip_ts - pd.Timedelta(minutes=s_min)
            rec = extract_midgame_features_and_targets(
                grp, h2h_map.get(m.match_id), as_of, tip_ts, market_type=market_type
            )
            if rec is None:
                continue
            row = {
                "match_id": m.match_id,
                "tipoff_utc": tip_ts,
                "home_score": int(m.home_score),
                "away_score": int(m.away_score),
                "l_now": rec["l_now"],
                "l_close": rec["l_close"],
                "p_now": rec["p_now"],
                "p_close_lt": rec["p_close_lt"],
                "close_tier": rec["close_tier"],
                "delta_p": rec["delta_p"],
                "delta_L": rec["delta_L"],
                "h2h_logit_causal": rec["h2h_logit_causal"],
                "soft_candidates": rec["soft_candidates"],
            }
            row.update(rec["features"])
            rows.append(row)

        df_s = pd.DataFrame(rows)
        if len(df_s) < 150:
            out[s_label] = {"usable_matches": int(len(df_s)), "status": "INSUFFICIENT_SAMPLES"}
            continue

        feature_names = list(BASE_MOVEMENT_FEATURES) + (
            ["h2h_spread_divergence"] if market_type == "spreads" else []
        )
        X_base = df_s[list(BASE_MOVEMENT_FEATURES)].to_numpy(dtype=np.float64)
        h2h_all = df_s["h2h_logit_causal"].to_numpy(dtype=np.float64)
        lnow_all = df_s["l_now"].to_numpy(dtype=np.float64)
        y_dp = df_s["delta_p"].to_numpy(dtype=np.float64)
        y_dL = df_s["delta_L"].to_numpy(dtype=np.float64)

        eff_min_tr = min(min_train_size, max(120, int(len(df_s) * 0.40)))
        oos_idx: list[int] = []
        pred_dp_ridge: list[float] = []
        pred_dp_lgbm: list[float] = []
        pred_dL_ridge: list[float] = []
        pred_dL_lgbm: list[float] = []
        gain_totals = np.zeros(len(feature_names), dtype=np.float64)

        for tr_end in range(eff_min_tr, len(df_s), test_fold_size):
            te_end = min(tr_end + test_fold_size, len(df_s))
            if te_end <= tr_end:
                break

            if market_type == "spreads":
                div_tr, div_te = _fit_fold_h2h_divergence(
                    h2h_all[:tr_end], lnow_all[:tr_end], h2h_all[tr_end:te_end], lnow_all[tr_end:te_end]
                )
                X_tr = np.column_stack([X_base[:tr_end], div_tr])
                X_te = np.column_stack([X_base[tr_end:te_end], div_te])
            else:
                X_tr = X_base[:tr_end]
                X_te = X_base[tr_end:te_end]

            pred_dp_ridge.extend(_fit_predict_ridge(X_tr, y_dp[:tr_end], X_te).tolist())
            p_lgb_dp, gains = _fit_predict_lgbm_reg(X_tr, y_dp[:tr_end], X_te)
            pred_dp_lgbm.extend(p_lgb_dp.tolist())
            gain_totals += gains

            pred_dL_ridge.extend(_fit_predict_ridge(X_tr, y_dL[:tr_end], X_te).tolist())
            p_lgb_dL, _ = _fit_predict_lgbm_reg(X_tr, y_dL[:tr_end], X_te)
            pred_dL_lgbm.extend(p_lgb_dL.tolist())

            oos_idx.extend(range(tr_end, te_end))

        df_oos = df_s.iloc[oos_idx].reset_index(drop=True)
        y_dp_oos = df_oos["delta_p"].to_numpy(dtype=np.float64)
        y_dL_oos = df_oos["delta_L"].to_numpy(dtype=np.float64)
        exact_cov = float((df_oos["close_tier"] == "exact_close").mean())

        p_dp_r = np.asarray(pred_dp_ridge, dtype=np.float64)
        p_dp_l = np.asarray(pred_dp_lgbm, dtype=np.float64)
        p_dL_r = np.asarray(pred_dL_ridge, dtype=np.float64)
        p_dL_l = np.asarray(pred_dL_lgbm, dtype=np.float64)

        top_feats = sorted(
            [(c, round(float(g), 4)) for c, g in zip(feature_names, gain_totals) if g > 0.0],
            key=lambda x: x[1],
            reverse=True,
        )[:10]

        out[s_label] = {
            "usable_matches": int(len(df_s)),
            "oos_matches": int(len(df_oos)),
            "target_exact_close_coverage": round(exact_cov, 4),
            "target_delta_p_std": round(float(np.std(y_dp_oos)), 5),
            "target_delta_L_std": round(float(np.std(y_dL_oos)), 4),
            "delta_p_models": {
                "ridge": _eval_regression_metrics(y_dp_oos, p_dp_r, is_line_target=False),
                "lgbm": _eval_regression_metrics(y_dp_oos, p_dp_l, is_line_target=False),
            },
            "delta_L_models": {
                "ridge": _eval_regression_metrics(y_dL_oos, p_dL_r, is_line_target=True),
                "lgbm": _eval_regression_metrics(y_dL_oos, p_dL_l, is_line_target=True),
            },
            "trading_backtest_Fresh60m": {
                "ridge": _simulate_midgame_strategies(df_oos, p_dp_r, market_type, fresh_min=60.0, n_perm=n_perm),
                "lgbm": _simulate_midgame_strategies(df_oos, p_dp_l, market_type, fresh_min=60.0, n_perm=n_perm),
            },
            "trading_backtest_Fresh30m": {
                "ridge": _simulate_midgame_strategies(df_oos, p_dp_r, market_type, fresh_min=30.0, n_perm=n_perm),
                "lgbm": _simulate_midgame_strategies(df_oos, p_dp_l, market_type, fresh_min=30.0, n_perm=n_perm),
            },
            "top_lgbm_gain_features": [{"feature": c, "gain": g} for c, g in top_feats],
        }
        logger.info(
            "[%s %s] OOS=%d | exact_cov=%.1f%% | delta_p Ridge r=%.4f / LGBM r=%.4f | delta_L Ridge r=%.4f",
            market_type,
            s_label,
            len(df_oos),
            exact_cov * 100.0,
            out[s_label]["delta_p_models"]["ridge"]["pearson_r"],
            out[s_label]["delta_p_models"]["lgbm"]["pearson_r"],
            out[s_label]["delta_L_models"]["ridge"]["pearson_r"],
        )

    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Mid-Game Movement Prediction Exam (T-6h / T-3h / T-1h)")
    parser.add_argument("--db", default=str(DEFAULT_MULTILINE_DB))
    parser.add_argument("--h2h-db", default=str(DEFAULT_H2H_DB))
    parser.add_argument("--report-out", default=str(DEFAULT_REPORT_OUT))
    parser.add_argument("--n-perm", type=int, default=10000)
    args = parser.parse_args()

    matches, all_snaps = load_multiline_db_readonly(Path(args.db), market_types=("spreads", "totals"))
    h2h_map = load_pinnacle_h2h_readonly(Path(args.h2h_db))
    logger.info("Loaded %d matches, %d multiline snaps, %d H2H matches", len(matches), len(all_snaps), len(h2h_map))

    report: dict[str, Any] = {
        "db_path": str(args.db),
        "h2h_db_path": str(args.h2h_db),
        "total_settled_matches": int(len(matches)),
        "markets": {},
    }
    for mtype in ("spreads", "totals"):
        sub = all_snaps[all_snaps["market_type"] == mtype]
        report["markets"][mtype] = run_midgame_market_study(
            matches, sub, h2h_map, market_type=mtype, n_perm=args.n_perm
        )

    out_path = Path(args.report_out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved mid-game movement report to {out_path}")


if __name__ == "__main__":
    main()
