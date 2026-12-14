"""
src/process/microstructure.py — Pure Microstructure Feature Engine (5 Clusters, 23 Features).

Implements AI_AGENT_SPEC v2.0 Section 2.1 [PR-1]:
- Signature: build_features(snapshots_df: pd.DataFrame, as_of_utc: pd.Timestamp) -> dict
- FIRST LINE physical cutoff: snapshots_df = snapshots_df[snapshots_df["captured_utc"] <= as_of_utc]
  (plus last_seen_utc clipped at as_of_utc for deduplicated rows).
- All feature shifts computed strictly in Log-Odds space.
- Missing soft books remain np.nan (NEVER zero-filled; LightGBM handles NaN natively).
- Pure function shared identically by backtest and live inference.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.input.cleaner import sanitize_snapshots
from src.input.devig import devig_two_way, prob_to_logit, spread_to_implied_ml_prob

SHARP_PRIORITY: tuple[str, ...] = ("pinnacle", "circa", "bookmaker", "betfair_ex_eu")
KEY_SPREAD_NUMBERS: tuple[float, ...] = (-7.5, -5.5, -3.5, 3.5, 5.5, 7.5)

FEATURE_COLUMNS: tuple[str, ...] = (
    # Cluster A: Sharp Momentum & Jump Shock (6)
    "sharp_dlogit_15m",
    "sharp_dlogit_60m",
    "sharp_dlogit_240m",
    "sharp_dlogit_open",
    "sharp_jump_intensity_60m",
    "sharp_reversal_flag",
    # Cluster B: Cross-Book Sync & Lead-Lag (4)
    "steam_sync_ratio_15m",
    "sharp_lead_soft_30m",
    "cross_book_std_logit",
    "active_book_count",
    # Cluster C: Sharp-Soft RLM Divergence (4)
    "sharp_soft_gap_now",
    "sharp_soft_gap_d60m",
    "sharp_target_gap_now",
    "rlm_score",
    # Cluster D: Vig Dynamics & Informed Flow (5)
    "sharp_vig_now",
    "sharp_vig_d60m",
    "soft_vig_expansion_60m",
    "shin_z_now",
    "power_shin_diff",
    # Cluster E: Time-Decay & Cross-Market Signals (4)
    "time_weighted_mom_60m",
    "key_num_cross_flag",
    "spread_ml_gap_now",
    "soft_suspended_ratio",
)


def _to_utc_ts(ts: Any) -> pd.Timestamp:
    t = pd.Timestamp(ts)
    if t.tzinfo is None:
        return t.tz_localize("UTC")
    return t.tz_convert("UTC")


def _active_quote_at(
    df_book: pd.DataFrame,
    target_ts: pd.Timestamp,
    tolerance: pd.Timedelta,
) -> pd.Series | None:
    """
    Return the latest quote for one bookmaker with captured_utc <= target_ts
    and last_seen_utc >= target_ts - tolerance. Returns None if stale/absent.
    """
    if df_book.empty:
        return None
    sub = df_book[df_book["captured_utc"] <= target_ts]
    if sub.empty:
        return None
    row = sub.iloc[-1]
    if row["last_seen_utc"] < (target_ts - tolerance):
        return None
    return row


def _devig_row(row: pd.Series | None) -> dict[str, float] | None:
    if row is None:
        return None
    dv = devig_two_way(float(row["odds_home"]), float(row["odds_away"]))
    dv["l_power"] = prob_to_logit(dv["p_power"])
    dv["l_shin"] = prob_to_logit(dv["p_shin"])
    return dv


def _select_sharp_book(df_h2h_sharp: pd.DataFrame) -> pd.DataFrame:
    """Pick the primary sharp anchor bookmaker (Pinnacle first) for clean time series."""
    if df_h2h_sharp.empty:
        return df_h2h_sharp
    present = set(df_h2h_sharp["bookmaker"].unique())
    for preferred in SHARP_PRIORITY:
        if preferred in present:
            return df_h2h_sharp[df_h2h_sharp["bookmaker"] == preferred]
    first_book = sorted(present)[0]
    return df_h2h_sharp[df_h2h_sharp["bookmaker"] == first_book]


def build_features(
    snapshots_df: pd.DataFrame,
    as_of_utc: pd.Timestamp,
    *,
    tolerance_min: int = 15,
    target_book: str | None = None,
    total_soft_books: int | None = None,
) -> dict[str, float]:
    """
    Pure microstructure feature extraction function.
    Guarantees physical zero-leakage cutoff at as_of_utc.
    """
    as_of_ts = _to_utc_ts(as_of_utc)
    feats: dict[str, float] = {col: np.nan for col in FEATURE_COLUMNS}

    if snapshots_df is None or snapshots_df.empty:
        return feats

    # --- MANDATORY PHYSICAL CUTOFF: ZERO FUTURE DATA ACCESS ---
    df = snapshots_df.copy()
    df["captured_utc"] = pd.to_datetime(df["captured_utc"], utc=True)
    df = df[df["captured_utc"] <= as_of_ts]
    if df.empty:
        return feats

    if "last_seen_utc" in df.columns:
        df["last_seen_utc"] = pd.to_datetime(df["last_seen_utc"], utc=True).fillna(df["captured_utc"])
        df["last_seen_utc"] = df["last_seen_utc"].clip(upper=as_of_ts)
    else:
        df["last_seen_utc"] = df["captured_utc"]

    # Track total observed soft bookmakers up to as_of_ts BEFORE dropping suspended rows
    h2h_all_observed = df[df["market_type"] == "h2h"]
    observed_soft_books = set(
        h2h_all_observed.loc[h2h_all_observed["book_tier"] == "soft", "bookmaker"].unique()
    )

    df_clean = sanitize_snapshots(df)
    if df_clean.empty:
        return feats
    df_clean = df_clean.sort_values("captured_utc", kind="mergesort")

    tol = pd.Timedelta(minutes=tolerance_min)
    t_15 = as_of_ts - pd.Timedelta(minutes=15)
    t_30 = as_of_ts - pd.Timedelta(minutes=30)
    t_60 = as_of_ts - pd.Timedelta(minutes=60)
    t_240 = as_of_ts - pd.Timedelta(minutes=240)

    df_h2h = df_clean[df_clean["market_type"] == "h2h"]
    df_spreads = df_clean[df_clean["market_type"] == "spreads"]

    # --- Primary Sharp Anchor (H2H) ---
    df_sharp_all = df_h2h[df_h2h["book_tier"] == "sharp"]
    df_sharp = _select_sharp_book(df_sharp_all)

    s_now_row = _active_quote_at(df_sharp, as_of_ts, tol)
    s_15_row = _active_quote_at(df_sharp, t_15, tol)
    s_30_row = _active_quote_at(df_sharp, t_30, tol)
    s_60_row = _active_quote_at(df_sharp, t_60, tol)
    s_240_row = _active_quote_at(df_sharp, t_240, tol)
    s_open_row = df_sharp.iloc[0] if not df_sharp.empty else None

    dv_now = _devig_row(s_now_row)
    dv_15 = _devig_row(s_15_row)
    dv_30 = _devig_row(s_30_row)
    dv_60 = _devig_row(s_60_row)
    dv_240 = _devig_row(s_240_row)
    dv_open = _devig_row(s_open_row)

    l_now = dv_now["l_power"] if dv_now else np.nan
    l_15 = dv_15["l_power"] if dv_15 else np.nan
    l_30 = dv_30["l_power"] if dv_30 else np.nan
    l_60 = dv_60["l_power"] if dv_60 else np.nan
    l_240 = dv_240["l_power"] if dv_240 else np.nan
    l_open = dv_open["l_power"] if dv_open else np.nan

    # --- Cluster A: Sharp Momentum & Jump Shock (6) ---
    d15 = l_now - l_15 if np.isfinite(l_now) and np.isfinite(l_15) else np.nan
    d30 = l_now - l_30 if np.isfinite(l_now) and np.isfinite(l_30) else np.nan
    d60 = l_now - l_60 if np.isfinite(l_now) and np.isfinite(l_60) else np.nan
    d240 = l_now - l_240 if np.isfinite(l_now) and np.isfinite(l_240) else np.nan
    dopen = l_now - l_open if np.isfinite(l_now) and np.isfinite(l_open) else np.nan

    feats["sharp_dlogit_15m"] = float(d15) if np.isfinite(d15) else np.nan
    feats["sharp_dlogit_60m"] = float(d60) if np.isfinite(d60) else np.nan
    feats["sharp_dlogit_240m"] = float(d240) if np.isfinite(d240) else np.nan
    feats["sharp_dlogit_open"] = float(dopen) if np.isfinite(dopen) else np.nan

    # Jump intensity over [T-60m, T]
    if not df_sharp.empty and np.isfinite(d60):
        win_60 = df_sharp[df_sharp["captured_utc"] >= t_60]
        logits_seq: list[float] = []
        if s_60_row is not None and (win_60.empty or win_60.iloc[0]["captured_utc"] > t_60):
            logits_seq.append(l_60)
        for _, r in win_60.iterrows():
            logits_seq.append(prob_to_logit(devig_two_way(float(r["odds_home"]), float(r["odds_away"]))["p_power"]))
        if len(logits_seq) >= 2:
            steps = np.abs(np.diff(np.asarray(logits_seq, dtype=float)))
            feats["sharp_jump_intensity_60m"] = float(np.max(steps) / (abs(d60) + 1e-4))
        else:
            feats["sharp_jump_intensity_60m"] = 0.0

    # Reversal flag: sign(dlogit_open_to_T60) != sign(dlogit_60m) and |dlogit_60m| > 0.08
    if np.isfinite(l_60) and np.isfinite(l_open) and np.isfinite(d60):
        d_open_to_60 = l_60 - l_open
        if d_open_to_60 != 0.0 and np.sign(d_open_to_60) != np.sign(d60) and abs(d60) > 0.08:
            feats["sharp_reversal_flag"] = 1.0
        else:
            feats["sharp_reversal_flag"] = 0.0

    # --- Per-book active quotes for Cluster B, C, D ---
    all_active_logits_now: list[float] = []
    soft_logits_now: list[float] = []
    soft_logits_60: list[float] = []
    soft_d15_list: list[float] = []
    soft_d30_list: list[float] = []
    soft_open_to_60_list: list[float] = []
    soft_vig_d60_list: list[float] = []
    active_soft_count = 0

    for bm, grp in df_h2h.groupby("bookmaker", sort=False):
        tier = str(grp.iloc[-1]["book_tier"])
        r_now = _active_quote_at(grp, as_of_ts, tol)
        dv_b_now = _devig_row(r_now)
        if dv_b_now is not None:
            all_active_logits_now.append(dv_b_now["l_power"])

        if tier == "soft":
            if dv_b_now is not None:
                active_soft_count += 1
                soft_logits_now.append(dv_b_now["l_power"])

            r_15 = _active_quote_at(grp, t_15, tol)
            r_30 = _active_quote_at(grp, t_30, tol)
            r_60 = _active_quote_at(grp, t_60, tol)
            r_open = grp.iloc[0]

            dv_b_15 = _devig_row(r_15)
            dv_b_30 = _devig_row(r_30)
            dv_b_60 = _devig_row(r_60)
            dv_b_open = _devig_row(r_open)

            if dv_b_now is not None and dv_b_15 is not None:
                soft_d15_list.append(dv_b_now["l_power"] - dv_b_15["l_power"])
            if dv_b_now is not None and dv_b_30 is not None:
                soft_d30_list.append(dv_b_now["l_power"] - dv_b_30["l_power"])
            if dv_b_60 is not None:
                soft_logits_60.append(dv_b_60["l_power"])
                if dv_b_open is not None:
                    soft_open_to_60_list.append(dv_b_60["l_power"] - dv_b_open["l_power"])
                if dv_b_now is not None:
                    soft_vig_d60_list.append(dv_b_now["vig"] - dv_b_60["vig"])

    # --- Cluster B: Cross-Book Sync & Lead-Lag (4) ---
    if soft_d15_list and np.isfinite(d15):
        sharp_sign = np.sign(d15)
        if sharp_sign == 0.0:
            feats["steam_sync_ratio_15m"] = 0.0
        else:
            synced = [
                1.0 if (np.sign(sd) == sharp_sign and abs(sd) > 0.02) else 0.0
                for sd in soft_d15_list
            ]
            feats["steam_sync_ratio_15m"] = float(np.mean(synced))

    if soft_d30_list and np.isfinite(d30):
        feats["sharp_lead_soft_30m"] = float(d30 - np.median(soft_d30_list))

    if len(all_active_logits_now) >= 2:
        feats["cross_book_std_logit"] = float(np.std(all_active_logits_now, ddof=0))
    feats["active_book_count"] = float(len(all_active_logits_now))

    # --- Cluster C: Sharp-Soft RLM Divergence (4) ---
    gap_now = np.nan
    if np.isfinite(l_now) and soft_logits_now:
        gap_now = float(l_now - np.median(soft_logits_now))
        feats["sharp_soft_gap_now"] = gap_now

    if np.isfinite(gap_now) and np.isfinite(l_60) and soft_logits_60:
        gap_60 = float(l_60 - np.median(soft_logits_60))
        feats["sharp_soft_gap_d60m"] = float(gap_now - gap_60)

    # Target book gap
    if np.isfinite(l_now):
        if target_book is not None:
            df_target = df_h2h[df_h2h["bookmaker"] == target_book.lower()]
        else:
            df_target = df_h2h[df_h2h["book_tier"] == "target"]
        if not df_target.empty:
            r_tgt = _active_quote_at(df_target, as_of_ts, tol)
            dv_tgt = _devig_row(r_tgt)
            if dv_tgt is not None:
                feats["sharp_target_gap_now"] = float(l_now - dv_tgt["l_power"])

    if np.isfinite(d60) and soft_open_to_60_list:
        feats["rlm_score"] = float(d60 * (-float(np.median(soft_open_to_60_list))))

    # --- Cluster D: Vig Dynamics & Informed Flow (5) ---
    if dv_now is not None:
        feats["sharp_vig_now"] = float(dv_now["vig"])
        feats["shin_z_now"] = float(dv_now["shin_z"])
        feats["power_shin_diff"] = float(dv_now["l_power"] - dv_now["l_shin"])
        if dv_60 is not None:
            feats["sharp_vig_d60m"] = float(dv_now["vig"] - dv_60["vig"])

    if soft_vig_d60_list:
        feats["soft_vig_expansion_60m"] = float(np.median(soft_vig_d60_list))

    # --- Cluster E: Time-Decay & Cross-Market Signals (4) ---
    if np.isfinite(d60) and s_now_row is not None:
        t_mins = max(float(s_now_row["mins_to_tipoff"]), 0.0)
        feats["time_weighted_mom_60m"] = float(d60 / np.sqrt(t_mins + 5.0))

    # Spreads cross-market signals (key_num_cross_flag & spread_ml_gap_now)
    if not df_spreads.empty:
        df_sp_sharp = _select_sharp_book(df_spreads[df_spreads["book_tier"] == "sharp"])
        df_sp_ref = df_sp_sharp if not df_sp_sharp.empty else df_spreads

        sp_now_row = _active_quote_at(df_sp_ref, as_of_ts, tol)
        if sp_now_row is not None and pd.notna(sp_now_row["line_value"]) and np.isfinite(l_now):
            p_sp_ml = spread_to_implied_ml_prob(float(sp_now_row["line_value"]), sigma_pts=12.0)
            feats["spread_ml_gap_now"] = float(prob_to_logit(p_sp_ml) - l_now)

        sp_60_row = _active_quote_at(df_sp_ref, t_60, tol)
        sp_win = df_sp_ref[df_sp_ref["captured_utc"] >= t_60]
        lines_60: list[float] = []
        if sp_60_row is not None and pd.notna(sp_60_row["line_value"]):
            lines_60.append(float(sp_60_row["line_value"]))
        for v in sp_win["line_value"].dropna().tolist():
            lines_60.append(float(v))
        if lines_60:
            lo, hi = min(lines_60), max(lines_60)
            crossed = any((lo < kn < hi) or (lo <= kn <= hi and lo < hi) for kn in KEY_SPREAD_NUMBERS)
            feats["key_num_cross_flag"] = 1.0 if crossed else 0.0

    denom_soft = total_soft_books if total_soft_books is not None else len(observed_soft_books)
    if denom_soft > 0:
        feats["soft_suspended_ratio"] = float(max(0.0, 1.0 - (active_soft_count / denom_soft)))

    return feats
