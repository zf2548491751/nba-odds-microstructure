"""
src/process/backtest_suite.py — Zero-Leakage Expanding Walk-Forward & Statistical Promotion Gates.

Implements AI_AGENT_SPEC v2.0 Section 2.3 [PR-3]:
- per_sample_logloss(), diebold_mariano_hac() (Newey-West HAC), evaluate_promotion_gates()
  (Wilcoxon signed-rank + Holm-Bonferroni, DM-HAC, 10,000 Monte Carlo Permutation test).
- Strict 4-condition GATE_PASS verdict:
    delta_logloss > 0 AND wilcoxon_p_holm < 0.05 AND mean_clv > 0 AND perm_p < 0.05
- Expanding Walk-Forward evaluation comparing:
    Pure Sharp Baseline vs Tier 1 Offset L2 Logit vs Tier 2 Residual LightGBM
- Real SQLite WAL dataset loader + deterministic synthetic benchmark generator for 0-paid testing.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
from scipy.stats import norm, wilcoxon
from statsmodels.stats.multitest import multipletests

from src.input.db_manager import DEFAULT_DB_PATH, get_connection, load_snapshots_df
from src.input.devig import devig_two_way
from src.process.baseline_logit import FoldOffsetLogitModel, logit, sigmoid
from src.process.microstructure import FEATURE_COLUMNS, build_features
from src.process.residual_lgbm import fit_residual_lgbm_temporal_split, predict_residual_lgbm


def per_sample_logloss(y: np.ndarray, p: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    pc = np.clip(np.asarray(p, dtype=np.float64), eps, 1.0 - eps)
    y_arr = np.asarray(y, dtype=np.float64)
    return -(y_arr * np.log(pc) + (1.0 - y_arr) * np.log(1.0 - pc))


def brier_score(y: np.ndarray, p: np.ndarray) -> float:
    return float(np.mean((np.asarray(p, dtype=np.float64) - np.asarray(y, dtype=np.float64)) ** 2))


def expected_calibration_error(y: np.ndarray, p: np.ndarray, n_bins: int = 10) -> float:
    y_arr = np.asarray(y, dtype=np.float64)
    p_arr = np.asarray(p, dtype=np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_arr)
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        mask = (p_arr >= lo) & (p_arr <= hi if i == n_bins - 1 else p_arr < hi)
        if mask.any():
            ece += (mask.sum() / n) * abs(float(np.mean(y_arr[mask])) - float(np.mean(p_arr[mask])))
    return float(ece)


def diebold_mariano_hac(d: np.ndarray, max_lag: int = 5) -> tuple[float, float]:
    """Two-sided DM test on loss differential d_i = L_base,i - L_model,i with Newey-West HAC variance."""
    d_arr = np.asarray(d, dtype=np.float64)
    n = len(d_arr)
    d_mean = float(np.mean(d_arr))
    dc = d_arr - d_mean
    gamma0 = float(np.dot(dc, dc) / n)
    var_hac = gamma0
    for lag in range(1, min(max_lag, n - 1) + 1):
        w = 1.0 - lag / (max_lag + 1.0)
        cov = float(np.dot(dc[lag:], dc[:-lag]) / n)
        var_hac += 2.0 * w * cov
    se = float(np.sqrt(max(var_hac, 1e-15) / n))
    dm_stat = d_mean / se
    p_val = float(2.0 * (1.0 - norm.cdf(abs(dm_stat))))
    return float(dm_stat), p_val


def evaluate_promotion_gates(
    y_oos: np.ndarray,
    p_sharp_oos: np.ndarray,
    p_models_dict: dict[str, np.ndarray],
    sim_bets_df: pd.DataFrame,
    n_perm: int = 10000,
) -> dict[str, Any]:
    """
    Compare Sharp baseline against candidate models (Tier1 Logit, Tier2 LGBM) on strict OOS Walk-Forward folds.
    Returns PASS/FAIL promotion verdict.
    """
    y_arr = np.asarray(y_oos, dtype=np.float64)
    p_base = np.asarray(p_sharp_oos, dtype=np.float64)
    loss_base = per_sample_logloss(y_arr, p_base)

    raw_pvals: list[float] = []
    model_names: list[str] = []
    summary: dict[str, dict[str, float]] = {
        "pure_sharp": {
            "logloss": float(np.mean(loss_base)),
            "delta_logloss": 0.0,
            "brier": brier_score(y_arr, p_base),
            "ece": expected_calibration_error(y_arr, p_base),
        }
    }

    for name, p_mod in p_models_dict.items():
        p_m = np.asarray(p_mod, dtype=np.float64)
        loss_mod = per_sample_logloss(y_arr, p_m)
        diff = loss_base - loss_mod  # Positive = model beats Sharp baseline
        if np.allclose(diff, 0.0):
            p_wilc = 1.0
        else:
            _, p_wilc = wilcoxon(diff, alternative="two-sided")
        dm_stat, p_dm = diebold_mariano_hac(diff)
        raw_pvals.append(float(p_wilc))
        model_names.append(name)
        summary[name] = {
            "logloss": float(np.mean(loss_mod)),
            "delta_logloss": float(np.mean(diff)),
            "brier": brier_score(y_arr, p_m),
            "ece": expected_calibration_error(y_arr, p_m),
            "wilcoxon_p_raw": float(p_wilc),
            "dm_stat": float(dm_stat),
            "dm_p": float(p_dm),
        }

    # Holm-Bonferroni correction across all candidate models
    if raw_pvals:
        _, p_holm, _, _ = multipletests(raw_pvals, method="holm")
        for name, ph in zip(model_names, p_holm):
            summary[name]["wilcoxon_p_holm"] = float(ph)

    # Monte Carlo Permutation Test on simulated ROI under zero-edge null (win_prob = p_close_devig)
    if sim_bets_df.empty:
        obs_roi = 0.0
        mean_clv = 0.0
        perm_p = 1.0
        n_bets = 0
    else:
        rng = np.random.default_rng(42)
        stakes = sim_bets_df["stake_amt"].to_numpy(dtype=np.float64)
        odds = sim_bets_df["odds_executed"].to_numpy(dtype=np.float64)
        p_null = sim_bets_df["p_close_devig"].to_numpy(dtype=np.float64)
        obs_roi = float(sim_bets_df["pnl_amt"].sum() / max(stakes.sum(), 1e-9))

        draws = rng.random((n_perm, len(stakes))) < p_null[None, :]
        sim_pnl = np.where(draws, stakes[None, :] * (odds[None, :] - 1.0), -stakes[None, :]).sum(axis=1)
        sim_roi = sim_pnl / max(stakes.sum(), 1e-9)
        perm_p = float(np.mean(sim_roi >= obs_roi))
        mean_clv = float(sim_bets_df["clv_pct"].mean())
        n_bets = int(len(sim_bets_df))

    # STRICT PROMOTION GATE (ALL 4 MUST HOLD TO PROMOTE TO LIVE PAPER TRADING)
    best = summary["tier2_lgbm"]
    passed = bool(
        (best["delta_logloss"] > 0.0)
        and (best["wilcoxon_p_holm"] < 0.05)
        and (mean_clv > 0.0)
        and (perm_p < 0.05)
    )
    return {
        "models": summary,
        "n_oos_matches": int(len(y_arr)),
        "n_sim_bets": n_bets,
        "obs_roi": obs_roi,
        "mean_clv": mean_clv,
        "perm_p": perm_p,
        "GATE_PASS": passed,
    }


def _simulate_oos_bets(
    df_oos: pd.DataFrame,
    p_model_home: np.ndarray,
    *,
    min_ev: float = 0.020,
    max_ev_dirty_guard: float = 0.15,
    max_odds: float = 4.50,
    kelly_fraction: float = 0.125,
    max_single_match_pct: float = 0.015,
    bankroll: float = 10000.0,
) -> pd.DataFrame:
    """Simulate fractional-Kelly paper bets with Pinnacle closing-line CLV settlement."""
    bets: list[dict[str, Any]] = []
    for idx, row in df_oos.reset_index(drop=True).iterrows():
        pm_h = float(p_model_home[idx])
        pm_a = 1.0 - pm_h
        oh = float(row["target_odds_home"])
        oa = float(row["target_odds_away"])
        p_close_h = float(row["p_close_home"])
        y_home = int(row["home_win"])

        candidates = [
            ("home", pm_h, oh, p_close_h, y_home == 1),
            ("away", pm_a, oa, 1.0 - p_close_h, y_home == 0),
        ]
        # One bet per match: pick side with highest EV passing guards
        best_cand = None
        best_ev = -1e9
        for side, pm, odds_exec, p_cl, won in candidates:
            ev = pm * odds_exec - 1.0
            if min_ev <= ev <= max_ev_dirty_guard and odds_exec <= max_odds and ev > best_ev:
                best_ev = ev
                best_cand = (side, pm, odds_exec, p_cl, won, ev)

        if best_cand is None:
            continue

        side, pm, odds_exec, p_cl, won, ev = best_cand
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
                "side": side,
                "p_model": pm,
                "odds_executed": odds_exec,
                "p_close_devig": p_cl,
                "ev_alert": ev,
                "clv_pct": clv_pct,
                "stake_pct": stake_pct,
                "stake_amt": stake_amt,
                "pnl_amt": pnl_amt,
            }
        )
    return pd.DataFrame(bets)


def run_expanding_walk_forward(
    df_samples: pd.DataFrame,
    feature_cols: Sequence[str] = FEATURE_COLUMNS,
    *,
    min_train_size: int = 500,
    test_fold_size: int = 200,
    l2_reg: float = 10.0,
    n_perm: int = 10000,
) -> dict[str, Any]:
    """
    Execute strict chronological Expanding Walk-Forward backtest:
    - Zero shuffling; folds strictly ordered by tipoff_utc.
    - Each fold fits Tier 1 (Offset L2 Logit) and Tier 2 (Residual LightGBM 70/15/15 + alpha)
      exclusively on past matches and predicts on the next unseen fold.
    """
    df_ord = df_samples.sort_values("tipoff_utc", kind="mergesort").reset_index(drop=True)
    n_total = len(df_ord)
    if n_total < min_train_size + 50:
        raise ValueError(
            f"Need at least {min_train_size + 50} settled matches for Walk-Forward; got {n_total}."
        )

    X_all = df_ord[list(feature_cols)].to_numpy(dtype=np.float64)
    y_all = df_ord["home_win"].to_numpy(dtype=np.float64)
    p_sharp_all = df_ord["p_sharp_home"].to_numpy(dtype=np.float64)

    oos_indices: list[int] = []
    p_tier1_oos: list[float] = []
    p_tier2_oos: list[float] = []
    alphas: list[float] = []
    fold_count = 0

    for train_end in range(min_train_size, n_total, test_fold_size):
        test_end = min(train_end + test_fold_size, n_total)
        if test_end <= train_end:
            break

        X_tr, y_tr, p_tr = X_all[:train_end], y_all[:train_end], p_sharp_all[:train_end]
        X_te, p_te = X_all[train_end:test_end], p_sharp_all[train_end:test_end]

        # Tier 1: Fold-isolated Offset L2 Logit
        t1_model = FoldOffsetLogitModel(l2_reg=l2_reg).fit(X_tr, y_tr, p_tr)
        pred_t1 = t1_model.predict_proba(X_te, p_te)

        # Tier 2: Residual LightGBM + Temporal 70/15/15 Split + Independent Alpha Shrinkage
        booster, alpha = fit_residual_lgbm_temporal_split(X_tr, y_tr, p_tr)
        pred_t2 = predict_residual_lgbm(booster, alpha, X_te, p_te)

        oos_indices.extend(range(train_end, test_end))
        p_tier1_oos.extend(pred_t1.tolist())
        p_tier2_oos.extend(pred_t2.tolist())
        alphas.append(alpha)
        fold_count += 1

    df_oos = df_ord.iloc[oos_indices].reset_index(drop=True)
    y_oos = df_oos["home_win"].to_numpy(dtype=np.float64)
    p_sharp_oos = df_oos["p_sharp_home"].to_numpy(dtype=np.float64)
    p_t1_arr = np.asarray(p_tier1_oos, dtype=np.float64)
    p_t2_arr = np.asarray(p_tier2_oos, dtype=np.float64)

    sim_bets_df = _simulate_oos_bets(df_oos, p_t2_arr)
    gate_res = evaluate_promotion_gates(
        y_oos=y_oos,
        p_sharp_oos=p_sharp_oos,
        p_models_dict={"tier1_logit": p_t1_arr, "tier2_lgbm": p_t2_arr},
        sim_bets_df=sim_bets_df,
        n_perm=n_perm,
    )
    gate_res["n_folds"] = fold_count
    gate_res["mean_temp_alpha"] = float(np.mean(alphas)) if alphas else 0.0
    gate_res["fold_alphas"] = [round(a, 4) for a in alphas]
    return gate_res


def build_dataset_from_db(
    db_path: str | Path = DEFAULT_DB_PATH,
    decision_mins_before_tip: int = 30,
) -> pd.DataFrame:
    """
    Build Walk-Forward sample table from settled matches in SQLite WAL using
    the exact same pure function build_features().
    """
    conn = get_connection(db_path)
    try:
        matches = pd.read_sql_query(
            """
            SELECT match_id, tipoff_utc, home_win
              FROM matches
             WHERE home_win IS NOT NULL
             ORDER BY tipoff_utc ASC
            """,
            conn,
        )
        if matches.empty:
            return pd.DataFrame()

        records: list[dict[str, Any]] = []
        for m in matches.itertuples(index=False):
            snaps = load_snapshots_df(conn, match_id=m.match_id)
            if snaps.empty:
                continue
            tip_ts = pd.Timestamp(m.tipoff_utc)
            if tip_ts.tzinfo is None:
                tip_ts = tip_ts.tz_localize("UTC")
            as_of_ts = tip_ts - pd.Timedelta(minutes=decision_mins_before_tip)

            h2h_sharp = snaps[(snaps["market_type"] == "h2h") & (snaps["book_tier"] == "sharp")]
            h2h_at_t = h2h_sharp[h2h_sharp["captured_utc"] <= as_of_ts]
            if h2h_at_t.empty:
                continue

            dec_row = h2h_at_t.iloc[-1]
            close_row = h2h_sharp.iloc[-1]
            p_sharp_now = devig_two_way(float(dec_row["odds_home"]), float(dec_row["odds_away"]))["p_power"]
            p_close_h = devig_two_way(float(close_row["odds_home"]), float(close_row["odds_away"]))["p_power"]

            feats = build_features(snaps, as_of_utc=as_of_ts)
            rec: dict[str, Any] = {
                "match_id": m.match_id,
                "tipoff_utc": tip_ts,
                "home_win": int(m.home_win),
                "p_sharp_home": float(p_sharp_now),
                "p_close_home": float(p_close_h),
                "target_odds_home": float(dec_row["odds_home"]),
                "target_odds_away": float(dec_row["odds_away"]),
            }
            rec.update(feats)
            records.append(rec)
    finally:
        conn.close()
    return pd.DataFrame(records)


def generate_synthetic_nba_benchmark(
    n_matches: int = 1600,
    seed: int = 42,
) -> pd.DataFrame:
    """
    Deterministic synthetic NBA pure-odds microstructure dataset for end-to-end
    Walk-Forward & statistical gate verification during the 0-paid testing phase
    before historical SQLite snapshots accumulate.
    """
    rng = np.random.default_rng(seed)
    base_tip = pd.Timestamp("2025-10-20T00:00:00Z")

    # Realistic sharp pre-game probabilities (mostly 0.25..0.75)
    l_sharp = rng.normal(0.0, 0.65, size=n_matches)
    p_sharp = sigmoid(l_sharp)

    # Generate 23 realistic microstructure features (with realistic NaNs in optional spread/target cols)
    sharp_d15 = rng.normal(0.0, 0.08, size=n_matches)
    sharp_d60 = sharp_d15 + rng.normal(0.0, 0.14, size=n_matches)
    sharp_d240 = sharp_d60 + rng.normal(0.0, 0.18, size=n_matches)
    sharp_dopen = sharp_d240 + rng.normal(0.0, 0.12, size=n_matches)
    jump_int = np.abs(sharp_d15) / (np.abs(sharp_d60) + 1e-4)
    reversal = ((np.sign(sharp_dopen - sharp_d60) != np.sign(sharp_d60)) & (np.abs(sharp_d60) > 0.08)).astype(float)

    steam_sync = np.clip(0.5 + 1.5 * np.abs(sharp_d15) + rng.normal(0.0, 0.2, size=n_matches), 0.0, 1.0)
    sharp_lead = rng.normal(0.0, 0.10, size=n_matches)
    cross_std = np.abs(rng.normal(0.04, 0.02, size=n_matches))
    active_cnt = rng.integers(5, 11, size=n_matches).astype(float)

    sharp_soft_gap = rng.normal(0.0, 0.11, size=n_matches)
    sharp_soft_gap_d60 = rng.normal(0.0, 0.08, size=n_matches)
    sharp_target_gap = sharp_soft_gap + rng.normal(0.0, 0.05, size=n_matches)
    rlm_score = sharp_d60 * rng.normal(0.0, 0.18, size=n_matches)

    sharp_vig = np.clip(rng.normal(0.026, 0.004, size=n_matches), 0.015, 0.045)
    sharp_vig_d60 = rng.normal(0.0, 0.003, size=n_matches)
    soft_vig_exp = rng.normal(0.002, 0.008, size=n_matches)
    shin_z = np.clip(rng.normal(0.018, 0.007, size=n_matches), 0.0, 0.08)
    power_shin_diff = rng.normal(0.0, 0.008, size=n_matches)

    tw_mom = sharp_d60 / np.sqrt(30.0 + 5.0)
    key_cross = (rng.random(n_matches) < 0.18).astype(float)
    spread_ml_gap = rng.normal(0.0, 0.09, size=n_matches)
    soft_susp = np.clip(rng.exponential(0.06, size=n_matches), 0.0, 0.6)

    # Inject realistic missingness (~10%) on soft/spread features to verify native LightGBM NaN handling
    spread_ml_gap[rng.random(n_matches) < 0.10] = np.nan
    sharp_target_gap[rng.random(n_matches) < 0.10] = np.nan

    # True latent late-market residual (non-linear sharp momentum + RLM + sharp-soft divergence)
    true_residual = (
        0.55 * sharp_d60
        + 0.45 * sharp_soft_gap
        + 0.35 * np.tanh(2.5 * sharp_lead)
        + 0.25 * np.clip(rlm_score * 8.0, -0.4, 0.4)
        + 0.15 * (steam_sync - 0.5) * np.sign(sharp_d15)
    )
    l_close = l_sharp + true_residual + rng.normal(0.0, 0.05, size=n_matches)
    p_close = sigmoid(l_close)
    y_true = (rng.random(n_matches) < p_close).astype(int)

    # Target book quotes at decision time T (2.5% low-vig book pricing near P_sharp)
    vig_t = 0.024
    target_odds_home = 1.0 / np.clip(p_sharp * (1.0 + vig_t / 2.0), 0.05, 0.96)
    target_odds_away = 1.0 / np.clip((1.0 - p_sharp) * (1.0 + vig_t / 2.0), 0.05, 0.96)

    tipoffs = [base_tip + pd.Timedelta(hours=int(i * 3)) for i in range(n_matches)]
    return pd.DataFrame(
        {
            "match_id": [f"syn_nba_{i:04d}" for i in range(n_matches)],
            "tipoff_utc": tipoffs,
            "home_win": y_true,
            "p_sharp_home": p_sharp,
            "p_close_home": p_close,
            "target_odds_home": target_odds_home,
            "target_odds_away": target_odds_away,
            "sharp_dlogit_15m": sharp_d15,
            "sharp_dlogit_60m": sharp_d60,
            "sharp_dlogit_240m": sharp_d240,
            "sharp_dlogit_open": sharp_dopen,
            "sharp_jump_intensity_60m": jump_int,
            "sharp_reversal_flag": reversal,
            "steam_sync_ratio_15m": steam_sync,
            "sharp_lead_soft_30m": sharp_lead,
            "cross_book_std_logit": cross_std,
            "active_book_count": active_cnt,
            "sharp_soft_gap_now": sharp_soft_gap,
            "sharp_soft_gap_d60m": sharp_soft_gap_d60,
            "sharp_target_gap_now": sharp_target_gap,
            "rlm_score": rlm_score,
            "sharp_vig_now": sharp_vig,
            "sharp_vig_d60m": sharp_vig_d60,
            "soft_vig_expansion_60m": soft_vig_exp,
            "shin_z_now": shin_z,
            "power_shin_diff": power_shin_diff,
            "time_weighted_mom_60m": tw_mom,
            "key_num_cross_flag": key_cross,
            "spread_ml_gap_now": spread_ml_gap,
            "soft_suspended_ratio": soft_susp,
        }
    )
