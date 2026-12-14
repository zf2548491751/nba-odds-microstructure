"""
src/input/cleaner.py — Snapshot Sanitization Guard & Strict Zero-Leakage Backward As-Of Alignment.

Implements AI_AGENT_SPEC v2.0 Section 1.3 [IN-3] + Testing-Phase Deduplication Patch:
- sanitize_snapshots(): drops live quotes (mins_to_tipoff <= 0), suspended quotes,
  extreme glitches (odds outside (1.01, 50.0)), and abnormal vig/arbitrage spikes
  (overround outside [0.99, 1.25]).
- align_cross_book_panel(): strict backward pd.merge_asof(..., direction='backward') WITHOUT
  captured_utc tolerance truncation; determines quote liveness at decision time via:
      last_seen_utc >= as_of_utc - pd.Timedelta(minutes=tolerance_min)
  Any inactive/stale quote is masked to NaN, and active rows cap last_seen_utc at as_of_utc
  to guarantee zero future timestamp leakage.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def sanitize_snapshots(df: pd.DataFrame) -> pd.DataFrame:
    """Drop live quotes, extreme glitches, arbitrage errors, and abnormal vig spikes."""
    if df.empty:
        return df.copy()

    odds_h = pd.to_numeric(df["odds_home"], errors="coerce")
    odds_a = pd.to_numeric(df["odds_away"], errors="coerce")
    mtt = pd.to_numeric(df["mins_to_tipoff"], errors="coerce")
    susp = pd.to_numeric(df["is_suspended"], errors="coerce")

    finite_mask = np.isfinite(odds_h) & np.isfinite(odds_a) & np.isfinite(mtt) & np.isfinite(susp)
    overround = (1.0 / odds_h) + (1.0 / odds_a)

    valid = (
        finite_mask
        & (mtt > 0.0)
        & (susp == 0)
        & (odds_h > 1.01) & (odds_h < 50.0)
        & (odds_a > 1.01) & (odds_a < 50.0)
        & (overround >= 0.99) & (overround <= 1.25)
    )
    return df.loc[valid].copy()


def align_cross_book_panel(
    df_clean: pd.DataFrame,
    grid_timestamps: pd.DataFrame,
    tolerance_min: int = 15,
) -> pd.DataFrame:
    """
    Align cleaned (and deduplicated) multi-bookmaker snapshots onto a target decision-time grid.

    FORBIDDEN: bfill(), interpolate(), or joining on future timestamps.
    REQUIRED:
      1. pd.merge_asof(..., left_on='as_of_utc', right_on='captured_utc',
                       by=['match_id', 'bookmaker', 'market_type'], direction='backward')
         (NO tolerance truncation on captured_utc so long-running flat quotes are preserved.)
      2. Liveness check: last_seen_utc >= as_of_utc - pd.Timedelta(minutes=tolerance_min).
         Quotes failing this check MUST be masked to NaN (stale/offline/suspended).
      3. For active quotes, cap last_seen_utc <= as_of_utc so no future timestamp leaks.
    """
    df_work = df_clean.copy()
    grid_work = grid_timestamps.copy()

    df_work["captured_utc"] = pd.to_datetime(df_work["captured_utc"], utc=True)
    if "last_seen_utc" in df_work.columns:
        df_work["last_seen_utc"] = pd.to_datetime(df_work["last_seen_utc"], utc=True).fillna(
            df_work["captured_utc"]
        )
    else:
        df_work["last_seen_utc"] = df_work["captured_utc"]

    grid_work["as_of_utc"] = pd.to_datetime(grid_work["as_of_utc"], utc=True)

    df_sorted = df_work.sort_values("captured_utc", kind="mergesort").reset_index(drop=True)
    grid_sorted = grid_work.sort_values("as_of_utc", kind="mergesort").reset_index(drop=True)

    aligned = pd.merge_asof(
        grid_sorted,
        df_sorted,
        left_on="as_of_utc",
        right_on="captured_utc",
        by=["match_id", "bookmaker", "market_type"],
        direction="backward",
    )

    tol = pd.Timedelta(minutes=tolerance_min)
    is_active = aligned["last_seen_utc"].notna() & (
        aligned["last_seen_utc"] >= (aligned["as_of_utc"] - tol)
    )

    grid_cols = set(grid_sorted.columns)
    snapshot_cols = [c for c in aligned.columns if c not in grid_cols]

    if (~is_active).any():
        for col in snapshot_cols:
            if pd.api.types.is_datetime64_any_dtype(aligned[col]):
                aligned.loc[~is_active, col] = pd.NaT
            elif pd.api.types.is_integer_dtype(aligned[col]):
                aligned[col] = aligned[col].astype("float64")
                aligned.loc[~is_active, col] = np.nan
            else:
                aligned.loc[~is_active, col] = np.nan

    # Cap active rows' last_seen_utc at as_of_utc to eliminate any future-timestamp leakage
    if is_active.any():
        over_asof = is_active & (aligned["last_seen_utc"] > aligned["as_of_utc"])
        if over_asof.any():
            aligned.loc[over_asof, "last_seen_utc"] = aligned.loc[over_asof, "as_of_utc"]

    return aligned
