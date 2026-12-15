"""
scripts/_spreads_totals_common.py — Shared Zero-Leakage Primitives for Spreads & Totals Research.

Strictly offline research utilities (never touches live DB or production src/ config).
Provides:
- Pure-causal active-line extraction (captured_utc <= as_of <= last_seen_utc)
- Pure-causal main-line selection (argmin |odds_home - odds_away|)
- Exact Push-aware outcome settlement for spreads & totals
- 3-tier CLV closing-line alignment (exact_close > interp_close > unmatched)
- Push-conditioned Monte Carlo permutation test (10,000 draws)
- Multi-line 20-minute backward As-of grid resampling & causal microstructure features
"""
from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.stats import norm

from src.input.devig import devig_two_way, prob_to_logit
from src.process.baseline_logit import sigmoid as logit_to_prob

SOFT_BOOKS: tuple[str, ...] = ("bet365", "fanduel", "draftkings", "betmgm", "unibet")
KEY_SPREAD_NUMBERS: tuple[float, ...] = (-7.5, -5.5, -3.5, 3.5, 5.5, 7.5)

ST_FEATURE_COLUMNS: tuple[str, ...] = (
    # Cluster A: Sharp Price & Line Momentum (8)
    "sharp_dlogit_15m",
    "sharp_dlogit_60m",
    "sharp_dlogit_240m",
    "sharp_dlogit_open",
    "sharp_line_shift_15m",
    "sharp_line_shift_60m",
    "sharp_line_shift_240m",
    "sharp_line_shift_open",
    # Cluster B: Sharp Jump, Vig & Informed Flow (6)
    "sharp_jump_intensity_60m",
    "sharp_vig_now",
    "sharp_vig_d60m",
    "shin_z_now",
    "power_shin_diff",
    "time_weighted_mom_60m",
    # Cluster C: Cross-Book Same-Line & Line-Lag Divergence (7)
    "active_soft_same_line_count",
    "active_soft_any_line_count",
    "cross_book_std_logit",
    "sharp_soft_gap_now",
    "soft_line_lag_pts_mean",
    "soft_line_lag_pts_max_abs",
    "soft_vig_now_mean",
    # Cluster D: Structural Line Properties (3)
    "is_integer_line",
    "abs_main_line",
    "key_num_cross_flag",
)


@dataclass(frozen=True)
class ActiveQuote:
    line_value: float
    odds_home: float
    odds_away: float
    captured_utc: pd.Timestamp
    last_seen_utc: pd.Timestamp
    p_power: float
    p_shin: float
    shin_z: float
    vig: float


def load_multiline_db_readonly(
    db_path: Path,
    market_types: tuple[str, ...] = ("spreads", "totals"),
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load settled matches and pre-game snapshots read-only from isolated multi-line DB."""
    conn = sqlite3.connect(f"file:{db_path.resolve()}?mode=ro", uri=True)
    try:
        matches = pd.read_sql_query(
            """
            SELECT match_id, league, season, tipoff_utc, home_team, away_team,
                   home_score, away_score, home_win
              FROM matches
             WHERE home_score IS NOT NULL AND away_score IS NOT NULL AND home_win IS NOT NULL
             ORDER BY tipoff_utc ASC, match_id ASC
            """,
            conn,
        )
        placeholders = ",".join("?" for _ in market_types)
        snaps = pd.read_sql_query(
            f"""
            SELECT match_id, captured_utc, last_seen_utc, mins_to_tipoff,
                   bookmaker, book_tier, market_type, line_value,
                   odds_home, odds_away, is_suspended
              FROM odds_snapshots
             WHERE market_type IN ({placeholders})
               AND mins_to_tipoff > 0
               AND line_value IS NOT NULL
             ORDER BY match_id ASC, captured_utc ASC
            """,
            conn,
            params=list(market_types),
        )
    finally:
        conn.close()

    if not snaps.empty:
        snaps["captured_utc"] = pd.to_datetime(snaps["captured_utc"], utc=True)
        snaps["last_seen_utc"] = pd.to_datetime(snaps["last_seen_utc"], utc=True)
        snaps["line_value"] = snaps["line_value"].astype(float)
        snaps["odds_home"] = snaps["odds_home"].astype(float)
        snaps["odds_away"] = snaps["odds_away"].astype(float)
        snaps["is_suspended"] = snaps["is_suspended"].astype(int)
    return matches, snaps


def get_active_lines_causal(
    df_bm: pd.DataFrame,
    as_of: pd.Timestamp,
    *,
    tolerance_min: float = 0.0,
) -> dict[float, ActiveQuote]:
    """
    Pure-causal extraction of all active lines for one bookmaker at as_of.
    Enforces captured_utc <= as_of AND last_seen_utc >= as_of - tolerance AND is_suspended == 0.
    """
    if df_bm is None or df_bm.empty:
        return {}
    sub = df_bm[df_bm["captured_utc"] <= as_of]
    if sub.empty:
        return {}
    latest = sub.drop_duplicates(subset=["line_value"], keep="last")
    cutoff_ls = as_of - pd.Timedelta(minutes=tolerance_min) if tolerance_min > 0.0 else as_of
    active = latest[(latest["last_seen_utc"] >= cutoff_ls) & (latest["is_suspended"] == 0)]
    if active.empty:
        return {}

    out: dict[float, ActiveQuote] = {}
    for r in active.itertuples(index=False):
        oh = float(r.odds_home)
        oa = float(r.odds_away)
        if not (1.01 < oh < 50.0 and 1.01 < oa < 50.0):
            continue
        dv = devig_two_way(oh, oa)
        lv = float(r.line_value)
        out[lv] = ActiveQuote(
            line_value=lv,
            odds_home=oh,
            odds_away=oa,
            captured_utc=r.captured_utc,
            last_seen_utc=r.last_seen_utc,
            p_power=float(dv["p_power"]),
            p_shin=float(dv["p_shin"]),
            shin_z=float(dv["shin_z"]),
            vig=float(dv["vig"]),
        )
    return out


def pick_main_line(active_lines: dict[float, ActiveQuote]) -> float | None:
    """
    Pure-causal main-line selection at as_of:
    argmin |odds_home - odds_away|, tie-breaking by most recent captured_utc.
    """
    if not active_lines:
        return None
    return min(
        active_lines.values(),
        key=lambda q: (abs(q.odds_home - q.odds_away), -q.captured_utc.value),
    ).line_value


def settle_outcome(
    market_type: str,
    side: str,
    line_value: float,
    home_score: int,
    away_score: int,
) -> str:
    """
    Settle spreads/totals bet against real NBA final scores.
    Returns 'WON', 'LOST', or 'PUSH'.
    - spreads: side in ('home', 'away'), margin = (home_score + line_value) - away_score
    - totals:  side in ('over', 'under'), margin = (home_score + away_score) - line_value
    """
    if market_type == "spreads":
        margin = (float(home_score) + float(line_value)) - float(away_score)
        if abs(margin) < 1e-9:
            return "PUSH"
        if side == "home":
            return "WON" if margin > 0.0 else "LOST"
        if side == "away":
            return "WON" if margin < 0.0 else "LOST"
    elif market_type == "totals":
        margin = (float(home_score) + float(away_score)) - float(line_value)
        if abs(margin) < 1e-9:
            return "PUSH"
        if side in ("over", "home"):
            return "WON" if margin > 0.0 else "LOST"
        if side in ("under", "away"):
            return "WON" if margin < 0.0 else "LOST"
    raise ValueError(f"Unsupported market_type={market_type!r} / side={side!r}")


def build_pinnacle_close_map(
    df_pin: pd.DataFrame,
    tip_ts: pd.Timestamp,
    close_window_min: float = 15.0,
) -> dict[float, float]:
    """
    Build {line_value: p_close_home_or_over} for Pinnacle closing active lines
    within the final close_window_min before tipoff.
    """
    if df_pin is None or df_pin.empty:
        return {}
    close_ts = tip_ts - pd.Timedelta(seconds=1)
    active_close = get_active_lines_causal(df_pin, close_ts, tolerance_min=close_window_min)
    return {lv: q.p_power for lv, q in active_close.items()}


def resolve_closing_clv_tiered(
    pin_close_map: dict[float, float],
    line_bet: float,
    side: str,
    odds_exec: float,
    *,
    max_interp_gap: float = 2.0,
) -> tuple[float | None, float | None, str]:
    """
    3-Tier CLV closing-line alignment:
      Tier 1 ('exact_close'): Exact same line_value at Pinnacle close.
      Tier 2 ('interp_close'): Logit-space linear interpolation between bracketing close lines
                               L1 < line_bet < L2 with (L2 - L1) <= max_interp_gap.
      Tier 3 ('unmatched'): Outside closing ladder -> returns (None, None, 'unmatched').
    Returns (p_close_side, clv_pct, match_tier).
    """
    if not pin_close_map:
        return None, None, "unmatched"

    is_first_side = side in ("home", "over")

    # Tier 1: Exact same-line match
    for lv, p_first in pin_close_map.items():
        if abs(lv - line_bet) < 1e-6:
            p_side = p_first if is_first_side else (1.0 - p_first)
            return float(p_side), float(p_side * odds_exec - 1.0), "exact_close"

    # Tier 2: Bracketing adjacent lines in Logit space
    sorted_lines = sorted(pin_close_map.keys())
    lower = [lv for lv in sorted_lines if lv < line_bet]
    upper = [lv for lv in sorted_lines if lv > line_bet]
    if lower and upper:
        l1 = lower[-1]
        l2 = upper[0]
        gap = l2 - l1
        if 1e-6 < gap <= max_interp_gap:
            w = (line_bet - l1) / gap
            logit1 = prob_to_logit(pin_close_map[l1])
            logit2 = prob_to_logit(pin_close_map[l2])
            p_first_interp = float(logit_to_prob(logit1 + w * (logit2 - logit1)))
            p_side = p_first_interp if is_first_side else (1.0 - p_first_interp)
            return float(p_side), float(p_side * odds_exec - 1.0), "interp_close"

    return None, None, "unmatched"


def perm_p_conditioned_on_non_push(
    odds_arr: np.ndarray,
    status_arr: np.ndarray,
    p_null_arr: np.ndarray,
    *,
    stakes_arr: np.ndarray | None = None,
    n_perm: int = 10000,
    seed: int = 42,
) -> float:
    """
    Conditioned-on-non-push Monte Carlo permutation test for flat or stake-weighted ROI.
    Push bets remain fixed at 0.0 PnL; non-push bets are drawn from Bernoulli(p_null).
    """
    n = len(odds_arr)
    if n == 0:
        return 1.0
    stakes = np.ones(n, dtype=np.float64) if stakes_arr is None else np.asarray(stakes_arr, dtype=np.float64)
    total_stake = float(np.sum(stakes))
    if total_stake <= 1e-12:
        return 1.0

    is_push = status_arr == "PUSH"
    is_won = status_arr == "WON"
    non_push_mask = ~is_push
    if not np.any(non_push_mask):
        return 1.0

    obs_pnl = np.where(is_push, 0.0, np.where(is_won, stakes * (odds_arr - 1.0), -stakes))
    obs_roi = float(np.sum(obs_pnl) / total_stake)

    # Filter to valid non-push entries with finite p_null
    valid_np = non_push_mask & np.isfinite(p_null_arr)
    if not np.any(valid_np):
        return 1.0

    o_np = odds_arr[valid_np]
    s_np = stakes[valid_np]
    p_np = np.clip(p_null_arr[valid_np], 1e-6, 1.0 - 1e-6)

    rng = np.random.default_rng(seed)
    draws = rng.random((n_perm, len(o_np))) < p_np[None, :]
    sim_pnl = np.where(draws, s_np[None, :] * (o_np[None, :] - 1.0), -s_np[None, :]).sum(axis=1)
    sim_roi = sim_pnl / total_stake
    return float(np.mean(sim_roi >= obs_roi))


def resample_multiline_to_20m_grid(
    snaps: pd.DataFrame,
    tip_ts: pd.Timestamp,
    step_min: int = 20,
) -> pd.DataFrame:
    """
    Strict backward-only 20-minute polling grid resampling for multi-line spreads/totals.
    Groups by (bookmaker, book_tier, market_type, line_value) so multiple lines never overwrite each other.
    """
    if snaps.empty:
        return snaps.copy()
    earliest = snaps["captured_utc"].min()
    grid_times: list[pd.Timestamp] = []
    t = tip_ts - pd.Timedelta(minutes=15)
    min_t = max(earliest - pd.Timedelta(minutes=step_min), tip_ts - pd.Timedelta(minutes=720))
    while t >= min_t:
        grid_times.append(t)
        t -= pd.Timedelta(minutes=step_min)
    grid_times.reverse()
    if not grid_times:
        return snaps.copy()

    grid_ns = np.array([gt.value for gt in grid_times], dtype=np.int64)
    tip_ns = tip_ts.value
    step_ns = int(step_min * 60 * 1_000_000_000)
    one_sec_ns = 1_000_000_000

    rows: list[dict[str, Any]] = []
    for (bm, tier, mtype, lv), grp in snaps.groupby(
        ["bookmaker", "book_tier", "market_type", "line_value"], sort=False
    ):
        g_sorted = grp.sort_values("captured_utc", kind="mergesort")
        cap_ns = g_sorted["captured_utc"].astype("int64").to_numpy()
        ls_ns = g_sorted["last_seen_utc"].astype("int64").to_numpy()
        oh_arr = g_sorted["odds_home"].to_numpy()
        oa_arr = g_sorted["odds_away"].to_numpy()
        susp_arr = g_sorted["is_suspended"].to_numpy()
        mid = g_sorted["match_id"].iloc[0]

        idxs = np.searchsorted(cap_ns, grid_ns, side="right") - 1
        for gi, ridx in enumerate(idxs):
            if ridx < 0:
                continue
            gt_ns = grid_ns[gi]
            if ls_ns[ridx] < gt_ns:
                continue
            mtt = (tip_ns - gt_ns) / 60_000_000_000.0
            if mtt <= 0.0:
                continue
            gt_ts = grid_times[gi]
            ls_grid_ts = pd.Timestamp(min(tip_ns - one_sec_ns, gt_ns + step_ns), tz="UTC")
            rows.append(
                {
                    "match_id": mid,
                    "captured_utc": gt_ts,
                    "last_seen_utc": ls_grid_ts,
                    "mins_to_tipoff": mtt,
                    "bookmaker": bm,
                    "book_tier": tier,
                    "market_type": mtype,
                    "line_value": float(lv),
                    "odds_home": float(oh_arr[ridx]),
                    "odds_away": float(oa_arr[ridx]),
                    "is_suspended": int(susp_arr[ridx]),
                }
            )
    if not rows:
        return pd.DataFrame(columns=snaps.columns)
    return pd.DataFrame(rows).sort_values("captured_utc", kind="mergesort").reset_index(drop=True)


def build_st_features_causal(
    snaps_market: pd.DataFrame,
    as_of_utc: pd.Timestamp,
    tip_ts: pd.Timestamp,
    *,
    market_type: str,
    tolerance_min: float = 25.0,
) -> tuple[dict[str, float], float | None, ActiveQuote | None]:
    """
    Pure-causal microstructure feature extraction for spreads or totals at as_of_utc.
    MANDATORY FIRST-LINE CUTOFF: snaps_market[captured_utc <= as_of_utc].
    Returns (features_dict, pin_main_line, pin_main_quote).
    """
    feats: dict[str, float] = {c: np.nan for c in ST_FEATURE_COLUMNS}
    if snaps_market is None or snaps_market.empty:
        return feats, None, None

    # --- MANDATORY PHYSICAL CUTOFF: ZERO FUTURE DATA ACCESS ---
    df = snaps_market[snaps_market["captured_utc"] <= as_of_utc]
    if df.empty:
        return feats, None, None

    df_pin = df[df["bookmaker"] == "pinnacle"]
    pin_now_lines = get_active_lines_causal(df_pin, as_of_utc, tolerance_min=tolerance_min)
    main_line = pick_main_line(pin_now_lines)
    if main_line is None:
        return feats, None, None
    q_now = pin_now_lines[main_line]
    l_now = prob_to_logit(q_now.p_power)

    # Historical lookbacks on Pinnacle (strictly <= as_of_utc)
    def _pin_state_at(ts: pd.Timestamp) -> tuple[float | None, ActiveQuote | None]:
        lines = get_active_lines_causal(df_pin, ts, tolerance_min=tolerance_min)
        if not lines:
            return None, None
        ml = pick_main_line(lines)
        q_same = lines.get(main_line)
        return ml, q_same

    t_15 = as_of_utc - pd.Timedelta(minutes=15)
    t_60 = as_of_utc - pd.Timedelta(minutes=60)
    t_240 = as_of_utc - pd.Timedelta(minutes=240)
    t_open = df_pin["captured_utc"].min()

    for label, ts in (("15m", t_15), ("60m", t_60), ("240m", t_240), ("open", t_open)):
        ml_past, q_same_past = _pin_state_at(ts)
        if ml_past is not None:
            feats[f"sharp_line_shift_{label}"] = float(main_line - ml_past)
        if q_same_past is not None:
            feats[f"sharp_dlogit_{label}"] = float(l_now - prob_to_logit(q_same_past.p_power))

    # Jump intensity on Pinnacle main line over last 60m
    pin_main_60 = df_pin[
        (df_pin["line_value"] == main_line)
        & (df_pin["captured_utc"] >= t_60)
        & (df_pin["is_suspended"] == 0)
    ]
    if len(pin_main_60) >= 2:
        logits_60 = [
            prob_to_logit(devig_two_way(float(r.odds_home), float(r.odds_away))["p_power"])
            for r in pin_main_60.itertuples(index=False)
        ]
        feats["sharp_jump_intensity_60m"] = float(np.sum(np.abs(np.diff(logits_60))))
    else:
        feats["sharp_jump_intensity_60m"] = 0.0

    # Vig & Shin dynamics
    feats["sharp_vig_now"] = float(q_now.vig)
    feats["shin_z_now"] = float(q_now.shin_z)
    feats["power_shin_diff"] = float(q_now.p_power - q_now.p_shin)
    _, q_same_60 = _pin_state_at(t_60)
    if q_same_60 is not None:
        feats["sharp_vig_d60m"] = float(q_now.vig - q_same_60.vig)

    mtt = max((tip_ts - as_of_utc).total_seconds() / 60.0, 1.0)
    if np.isfinite(feats["sharp_dlogit_60m"]):
        feats["time_weighted_mom_60m"] = float(feats["sharp_dlogit_60m"] / np.sqrt(mtt))

    # Cross-book soft quotes at as_of_utc
    same_line_logits: list[float] = [l_now]
    soft_same_logits: list[float] = []
    soft_vigs: list[float] = []
    soft_line_lags: list[float] = []
    active_soft_any = 0

    for bm in SOFT_BOOKS:
        bm_df = df[df["bookmaker"] == bm]
        bm_lines = get_active_lines_causal(bm_df, as_of_utc, tolerance_min=tolerance_min)
        if not bm_lines:
            continue
        active_soft_any += 1
        s_ml = pick_main_line(bm_lines)
        if s_ml is not None:
            soft_line_lags.append(float(main_line - s_ml))
            soft_vigs.append(float(bm_lines[s_ml].vig))
        if main_line in bm_lines:
            sl_logit = prob_to_logit(bm_lines[main_line].p_power)
            same_line_logits.append(sl_logit)
            soft_same_logits.append(sl_logit)

    feats["active_soft_same_line_count"] = float(len(soft_same_logits))
    feats["active_soft_any_line_count"] = float(active_soft_any)
    if len(same_line_logits) >= 2:
        feats["cross_book_std_logit"] = float(np.std(same_line_logits, ddof=0))
    if soft_same_logits:
        feats["sharp_soft_gap_now"] = float(l_now - float(np.mean(soft_same_logits)))
    if soft_line_lags:
        feats["soft_line_lag_pts_mean"] = float(np.mean(soft_line_lags))
        feats["soft_line_lag_pts_max_abs"] = float(np.max(np.abs(soft_line_lags)))
    if soft_vigs:
        feats["soft_vig_now_mean"] = float(np.mean(soft_vigs))

    # Structural line properties
    feats["is_integer_line"] = 1.0 if abs(main_line - round(main_line)) < 1e-6 else 0.0
    feats["abs_main_line"] = float(abs(main_line))
    if market_type == "spreads" and np.isfinite(feats["sharp_line_shift_open"]):
        ml_open = main_line - feats["sharp_line_shift_open"]
        lo, hi = min(ml_open, main_line), max(ml_open, main_line)
        feats["key_num_cross_flag"] = 1.0 if any(lo < kn < hi for kn in KEY_SPREAD_NUMBERS) else 0.0
    else:
        feats["key_num_cross_flag"] = 0.0

    return feats, main_line, q_now


def _cond_win_prob_at_threshold(mu: float, sigma: float, threshold: float, is_integer: bool) -> float:
    """
    Conditional P(Y > threshold | Y != threshold) for integer score Y ~ Normal(mu, sigma^2)
    using +/-0.5 continuity correction when threshold is an integer line.
    """
    if not is_integer:
        # Half-point line (e.g., 4.5 or 225.5): no integer push possible
        return float(np.clip(1.0 - norm.cdf((threshold - mu) / sigma), 1e-6, 1.0 - 1e-6))
    p_win = float(1.0 - norm.cdf((threshold + 0.5 - mu) / sigma))
    p_loss = float(norm.cdf((threshold - 0.5 - mu) / sigma))
    denom = p_win + p_loss
    if denom <= 1e-12:
        return 0.5
    return float(np.clip(p_win / denom, 1e-6, 1.0 - 1e-6))


def proxy_prob_from_main_line(
    market_type: str,
    l_pin: float,
    p_pin_first: float,
    l_soft: float,
    sigma_hist: float,
) -> float:
    """
    Zero-leakage Main-Line-Only Proxy:
    Converts Pinnacle's single main line (l_pin, p_pin_first) into an arbitrage-free
    conditional win probability at a nearby soft-book main line l_soft using ONLY a
    historically estimated standard deviation sigma_hist (from strictly earlier games).

    - spreads: Y = home_score - away_score; first side ('home') wins iff Y > -line.
    - totals:  Y = home_score + away_score; first side ('over') wins iff Y > line.
    - Exact identity: l_soft == l_pin -> returns p_pin_first exactly.
    - Continuity correction (+/-0.5) handles integer-line Push probability cleanly.
    """
    p_clamped = float(np.clip(p_pin_first, 1e-5, 1.0 - 1e-5))
    if abs(l_soft - l_pin) < 1e-9:
        return p_clamped

    sig = max(float(sigma_hist), 1.0)
    t_pin = -float(l_pin) if market_type == "spreads" else float(l_pin)
    t_soft = -float(l_soft) if market_type == "spreads" else float(l_soft)
    pin_is_int = abs(t_pin - round(t_pin)) < 1e-6
    soft_is_int = abs(t_soft - round(t_soft)) < 1e-6

    # Step 1: Invert latent mean mu from (t_pin, p_pin_first, sig)
    if not pin_is_int:
        mu = t_pin + sig * float(norm.ppf(p_clamped))
    else:
        lo, hi = t_pin - 6.0 * sig, t_pin + 6.0 * sig
        mu = float(
            brentq(
                lambda m: _cond_win_prob_at_threshold(m, sig, t_pin, True) - p_clamped,
                lo,
                hi,
                xtol=1e-9,
                maxiter=100,
            )
        )

    # Step 2: Evaluate conditional win probability at target soft line t_soft
    return _cond_win_prob_at_threshold(mu, sig, t_soft, soft_is_int)

