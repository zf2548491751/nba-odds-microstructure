"""
tests/test_positive_signal_recovery.py — Anti-Silent-Bug Positive Signal Recovery Test.

Verifies that when a clear, strong microstructure residual signal truly exists in the
data-generating process:
  1. Tier 1 Offset L2 Logit achieves delta_logloss > 0 (offset sign & gradient verified).
  2. Tier 2 Residual LightGBM achieves delta_logloss > 0 and wilcoxon_p_holm < 0.05
     (init_score + raw_score + temp_alpha shrinkage pipeline verified).
  3. Simulated OOS bets achieve mean_clv > 0 and 10,000-permutation perm_p < 0.05.
  4. evaluate_promotion_gates() returns GATE_PASS == True.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.process.backtest_suite import run_expanding_walk_forward
from src.process.baseline_logit import sigmoid


def _generate_strong_signal_dataset(n_matches: int = 1600, seed: int = 2026) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    base_tip = pd.Timestamp("2025-10-20T00:00:00Z")

    l_sharp = rng.normal(0.0, 0.55, size=n_matches)
    p_sharp = sigmoid(l_sharp)

    sharp_d15 = rng.normal(0.0, 0.12, size=n_matches)
    sharp_d60 = sharp_d15 + rng.normal(0.0, 0.22, size=n_matches)
    sharp_d240 = sharp_d60 + rng.normal(0.0, 0.18, size=n_matches)
    sharp_dopen = sharp_d240 + rng.normal(0.0, 0.12, size=n_matches)
    jump_int = np.abs(sharp_d15) / (np.abs(sharp_d60) + 1e-4)
    reversal = ((np.sign(sharp_dopen - sharp_d60) != np.sign(sharp_d60)) & (np.abs(sharp_d60) > 0.08)).astype(float)

    steam_sync = np.clip(0.5 + 1.5 * np.abs(sharp_d15) + rng.normal(0.0, 0.15, size=n_matches), 0.0, 1.0)
    sharp_lead = rng.normal(0.0, 0.20, size=n_matches)
    cross_std = np.abs(rng.normal(0.04, 0.02, size=n_matches))
    active_cnt = rng.integers(6, 11, size=n_matches).astype(float)

    sharp_soft_gap = rng.normal(0.0, 0.22, size=n_matches)
    sharp_soft_gap_d60 = rng.normal(0.0, 0.10, size=n_matches)
    sharp_target_gap = sharp_soft_gap + rng.normal(0.0, 0.05, size=n_matches)
    rlm_score = sharp_d60 * rng.normal(0.0, 0.18, size=n_matches)

    sharp_vig = np.clip(rng.normal(0.024, 0.003, size=n_matches), 0.015, 0.04)
    sharp_vig_d60 = rng.normal(0.0, 0.002, size=n_matches)
    soft_vig_exp = rng.normal(0.002, 0.006, size=n_matches)
    shin_z = np.clip(rng.normal(0.018, 0.006, size=n_matches), 0.0, 0.06)
    power_shin_diff = rng.normal(0.0, 0.006, size=n_matches)

    tw_mom = sharp_d60 / np.sqrt(35.0)
    key_cross = (rng.random(n_matches) < 0.20).astype(float)
    spread_ml_gap = rng.normal(0.0, 0.10, size=n_matches)
    soft_susp = np.clip(rng.exponential(0.05, size=n_matches), 0.0, 0.5)

    # Strong, unambiguous ground-truth residual in log-odds space:
    # Closing line partially incorporates the microstructure move (positive CLV),
    # while true outcome probability reflects the full residual (beating closing line too).
    true_residual = (
        1.80 * sharp_d60
        + 1.60 * sharp_soft_gap
        + 1.20 * np.tanh(2.5 * sharp_lead)
    )
    l_close = l_sharp + 0.45 * true_residual
    p_close = sigmoid(l_close)
    p_true = sigmoid(l_sharp + true_residual)
    y_true = (rng.random(n_matches) < p_true).astype(int)

    # Target book quotes at decision time T (2.4% vig anchored on P_sharp before late move)
    vig_t = 0.024
    target_odds_home = 1.0 / np.clip(p_sharp * (1.0 + vig_t / 2.0), 0.05, 0.96)
    target_odds_away = 1.0 / np.clip((1.0 - p_sharp) * (1.0 + vig_t / 2.0), 0.05, 0.96)

    tipoffs = [base_tip + pd.Timedelta(hours=int(i * 3)) for i in range(n_matches)]
    return pd.DataFrame(
        {
            "match_id": [f"pos_sig_{i:04d}" for i in range(n_matches)],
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


def test_positive_signal_recovery_gate_passes() -> None:
    df = _generate_strong_signal_dataset(n_matches=1600, seed=2026)
    res = run_expanding_walk_forward(
        df,
        min_train_size=500,
        test_fold_size=220,
        n_perm=10000,
    )

    t1 = res["models"]["tier1_logit"]
    t2 = res["models"]["tier2_lgbm"]

    assert t1["delta_logloss"] > 0.0, f"Tier 1 offset logit failed to recover positive signal: {t1}"
    assert t2["delta_logloss"] > 0.0, f"Tier 2 residual LGBM failed to recover positive signal: {t2}"
    assert t2["wilcoxon_p_holm"] < 0.05, f"Wilcoxon-Holm p not significant: {t2}"
    assert res["mean_clv"] > 0.0, f"Mean CLV not positive: {res['mean_clv']}"
    assert res["perm_p"] < 0.05, f"10k permutation p not significant: {res['perm_p']}"
    assert res["GATE_PASS"] is True, f"Expected GATE_PASS=True under strong planted signal: {res}"
