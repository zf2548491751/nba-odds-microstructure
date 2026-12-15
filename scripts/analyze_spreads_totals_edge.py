"""
scripts/analyze_spreads_totals_edge.py — Pure Sharp Cross-Book Alpha, Causal Freshness
Sensitivity, Bookmaker Attribution & Main-Line-Only Proxy Audit for NBA Spreads & Totals.

Strictly follows all scientific & safety rules:
1. Reads EXCLUSIVELY read-only from isolated multi-line DB (never touches live DB).
2. Strict separation of CAUSAL live filters (<= as_of_utc only) vs EX-POST audit metric:
   - Raw_Active:         captured_utc <= as_of <= last_seen_utc & is_suspended == 0
   - Fresh_60m:          Raw_Active + soft quote updated within 60m before as_of (100% causal)
   - Fresh_30m:          Raw_Active + soft quote updated within 30m before as_of (100% causal)
   - Fresh_15m:          Raw_Active + soft quote updated within 15m before as_of (100% causal)
   - Live_Filter_Strict: Raw_Active + updated within 20m before as_of + >=2 updates in last 60m
   - ex_post_alive_rate: Ex-post audit ONLY (whether soft book's line changed at least once
                         after as_of before tipoff); NEVER used to filter bets!
3. Splits same-line attribution (All_SoftMain / Main_to_Main_Only / Pin_Alt_to_Soft_Main_Only)
   while keeping at most ONE best-EV bet per match.
4. Main-Line-Only Proxy Experiment (Zero-Leakage Expanding OOS):
   - Uses ONLY Pinnacle's single main line + expanding historical residual std (tipoff < cur)
     to price nearby soft main lines (|L_soft - L_pin| <= 2.0), settling CLV strictly against
     real Pinnacle exact_close, and comparing overlap/CLV/ROI/p-values vs Oracle Alt pricing.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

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
    proxy_prob_from_main_line,
    resolve_closing_clv_tiered,
    settle_outcome,
)

DEFAULT_MULTILINE_DB = ROOT_DIR / "data" / "oddspapi_nba_multiline_history.db"
DEFAULT_REPORT_OUT = ROOT_DIR / "data" / "spreads_totals_edge_report.json"

SLICES_MIN: tuple[int, ...] = (360, 180, 60, 30, 15)
RULES: dict[str, dict[str, Any]] = {
    "Rule_A_strict": {"min_ev": 0.02, "max_ev": 0.15, "max_odds": 3.00, "min_dev": 2},
    "Rule_B_single_2pct": {"min_ev": 0.02, "max_ev": 0.12, "max_odds": 3.00, "min_dev": 1},
    "Rule_C_single_3pct": {"min_ev": 0.03, "max_ev": 0.12, "max_odds": 3.00, "min_dev": 1},
}
LIVE_FILTERS: tuple[str, ...] = (
    "Raw_Active",
    "Fresh_60m",
    "Fresh_30m",
    "Fresh_15m",
    "Live_Filter_Strict",
)
MATCH_MODES: tuple[str, ...] = ("All_SoftMain", "Main_to_Main_Only", "Pin_Alt_to_Soft_Main_Only")
EV_BUCKETS: tuple[tuple[str, float, float], ...] = (
    ("1%-2%", 0.01, 0.02),
    ("2%-3%", 0.02, 0.03),
    ("3%-5%", 0.03, 0.05),
    ("5%-8%", 0.05, 0.08),
    ("8%-12%", 0.08, 0.12),
    (">12%", 0.12, 1.00),
)


def _passes_causal_live_filter(
    df_bm: pd.DataFrame,
    quote: ActiveQuote,
    as_of: pd.Timestamp,
    filter_name: str,
) -> bool:
    """100% CAUSAL live-quote check using ONLY timestamps <= as_of."""
    if filter_name == "Raw_Active":
        return True
    age_min = (as_of - quote.captured_utc).total_seconds() / 60.0
    if filter_name == "Fresh_60m":
        return age_min <= 60.0
    if filter_name == "Fresh_30m":
        return age_min <= 30.0
    if filter_name == "Fresh_15m":
        return age_min <= 15.0
    if filter_name == "Live_Filter_Strict":
        if age_min > 20.0:
            return False
        t_60 = as_of - pd.Timedelta(minutes=60)
        recent = df_bm[
            (df_bm["line_value"] == quote.line_value)
            & (df_bm["captured_utc"] >= t_60)
            & (df_bm["captured_utc"] <= as_of)
            & (df_bm["is_suspended"] == 0)
        ]
        return len(recent) >= 2
    raise ValueError(f"Unknown live filter: {filter_name}")


def _audit_ex_post_alive(
    df_bm: pd.DataFrame,
    line_value: float,
    as_of: pd.Timestamp,
) -> bool:
    """
    EX-POST AUDIT ONLY (never used for bet selection!):
    Returns True if this soft book's line had at least one quote update strictly after as_of
    before tipoff (i.e., was not frozen/dead all the way to tipoff).
    """
    after = df_bm[(df_bm["line_value"] == line_value) & (df_bm["captured_utc"] > as_of)]
    return not after.empty


def _summarize_bets(blist: list[dict[str, Any]], n_perm: int = 10000) -> dict[str, Any]:
    if not blist:
        return {
            "n_bets": 0,
            "n_push": 0,
            "push_rate": 0.0,
            "win_rate_ex_push": 0.0,
            "flat_roi_all": 0.0,
            "flat_roi_ex_push": 0.0,
            "exact_clv_coverage": 0.0,
            "mean_exact_clv": None,
            "interp_clv_coverage": 0.0,
            "mean_exact_plus_interp_clv": None,
            "unmatched_rate": 0.0,
            "ex_post_alive_rate": 0.0,
            "main_to_main_share": 0.0,
            "perm_p_vs_close": 1.0,
            "perm_p_vs_fair": 1.0,
        }

    bdf = pd.DataFrame(blist)
    n = len(bdf)
    n_push = int((bdf["status"] == "PUSH").sum())
    non_push = bdf[bdf["status"] != "PUSH"]
    win_rate_ex_push = float((non_push["status"] == "WON").mean()) if not non_push.empty else 0.0
    flat_roi_all = float(bdf["pnl_unit"].mean())
    flat_roi_ex_push = float(non_push["pnl_unit"].mean()) if not non_push.empty else 0.0

    exact_sub = bdf[bdf["clv_tier"] == "exact_close"]
    interp_sub = bdf[bdf["clv_tier"] == "interp_close"]
    matched_sub = bdf[bdf["clv_tier"].isin(["exact_close", "interp_close"])]
    unmatched_sub = bdf[bdf["clv_tier"] == "unmatched"]

    odds_arr = bdf["odds"].to_numpy(dtype=np.float64)
    status_arr = bdf["status"].to_numpy(dtype=object)
    p_fair_arr = 1.0 / odds_arr
    p_close_arr = bdf["p_close"].to_numpy(dtype=np.float64)
    p_close_for_perm = np.where(np.isfinite(p_close_arr), p_close_arr, p_fair_arr)

    return {
        "n_bets": int(n),
        "n_push": n_push,
        "push_rate": round(n_push / n, 4),
        "win_rate_ex_push": round(win_rate_ex_push, 4),
        "flat_roi_all": round(flat_roi_all, 5),
        "flat_roi_ex_push": round(flat_roi_ex_push, 5),
        "exact_clv_coverage": round(len(exact_sub) / n, 4),
        "mean_exact_clv": round(float(exact_sub["clv"].mean()), 5) if not exact_sub.empty else None,
        "interp_clv_coverage": round(len(interp_sub) / n, 4),
        "mean_exact_plus_interp_clv": round(float(matched_sub["clv"].mean()), 5) if not matched_sub.empty else None,
        "unmatched_rate": round(len(unmatched_sub) / n, 4),
        "ex_post_alive_rate": round(float(bdf["ex_post_alive"].mean()), 4),
        "main_to_main_share": round(float((bdf["match_type"] == "Main_to_Main").mean()), 4),
        "perm_p_vs_close": round(
            perm_p_conditioned_on_non_push(odds_arr, status_arr, p_close_for_perm, n_perm=n_perm), 4
        ),
        "perm_p_vs_fair": round(
            perm_p_conditioned_on_non_push(odds_arr, status_arr, p_fair_arr, n_perm=n_perm), 4
        ),
    }


def _select_best_bet(
    recs: list[dict[str, Any]],
    side_names: tuple[str, str],
    rcfg: dict[str, Any],
    prob_key_first: str,
    prob_key_second: str,
) -> tuple[dict[str, Any], str, float, float] | None:
    min_ev, max_ev, max_o, min_dev = (
        rcfg["min_ev"],
        rcfg["max_ev"],
        rcfg["max_odds"],
        rcfg["min_dev"],
    )
    dev_counts: dict[tuple[float, str], int] = {}
    for rec in recs:
        for side_idx, sname in enumerate(side_names):
            p_sh = rec[prob_key_first] if side_idx == 0 else rec[prob_key_second]
            o_ex = rec["odds_first"] if side_idx == 0 else rec["odds_second"]
            if p_sh * o_ex - 1.0 >= min_ev:
                k = (rec["line_value"], sname)
                dev_counts[k] = dev_counts.get(k, 0) + 1

    best_cand = None
    best_ev = -1e9
    for rec in recs:
        for side_idx, sname in enumerate(side_names):
            p_sh = rec[prob_key_first] if side_idx == 0 else rec[prob_key_second]
            o_ex = rec["odds_first"] if side_idx == 0 else rec["odds_second"]
            ev = p_sh * o_ex - 1.0
            dcnt = dev_counts.get((rec["line_value"], sname), 0)
            if dcnt >= min_dev and min_ev <= ev <= max_ev and o_ex <= max_o and ev > best_ev:
                best_ev = ev
                best_cand = (rec, sname, o_ex, ev)
    return best_cand


def _make_bet_record(
    mid: str,
    rec: dict[str, Any],
    sname: str,
    o_ex: float,
    ev: float,
    market_type: str,
    hs: int,
    aws: int,
    close_map: dict[float, float],
) -> dict[str, Any]:
    status = settle_outcome(market_type, sname, rec["line_value"], hs, aws)
    p_cl, clv, clv_tier = resolve_closing_clv_tiered(close_map, rec["line_value"], sname, o_ex)
    pnl_u = 0.0 if status == "PUSH" else ((o_ex - 1.0) if status == "WON" else -1.0)
    return {
        "match_id": mid,
        "bookmaker": rec["bookmaker"],
        "match_type": rec["match_type"],
        "side": sname,
        "line_value": rec["line_value"],
        "odds": o_ex,
        "ev": ev,
        "status": status,
        "pnl_unit": pnl_u,
        "p_close": p_cl if p_cl is not None else np.nan,
        "clv": clv if clv is not None else np.nan,
        "clv_tier": clv_tier,
        "ex_post_alive": rec["ex_post_alive"],
    }


def analyze_market(
    matches: pd.DataFrame,
    snaps_market: pd.DataFrame,
    market_type: str,
    *,
    n_perm: int = 10000,
    proxy_warmup_matches: int = 80,
    proxy_max_line_diff: float = 2.0,
) -> dict[str, Any]:
    grouped = {mid: grp for mid, grp in snaps_market.groupby("match_id", sort=False)}
    side_names = ("home", "away") if market_type == "spreads" else ("over", "under")

    # Sort matches strictly chronologically for zero-leakage Expanding Proxy estimation
    matches_ord = matches.sort_values(["tipoff_utc", "match_id"], kind="mergesort").reset_index(drop=True)

    per_match_bm: dict[str, dict[str, pd.DataFrame]] = {}
    pin_close_maps: dict[str, dict[float, float]] = {}

    for m in matches_ord.itertuples(index=False):
        mid = m.match_id
        grp = grouped.get(mid)
        if grp is None or grp.empty:
            continue
        tip_ts = pd.Timestamp(m.tipoff_utc)
        if tip_ts.tzinfo is None:
            tip_ts = tip_ts.tz_localize("UTC")
        bm_dict = {bm: g for bm, g in grp.groupby("bookmaker", sort=False)}
        pin_df = bm_dict.get("pinnacle")
        if pin_df is None or pin_df.empty:
            continue
        per_match_bm[mid] = bm_dict
        pin_close_maps[mid] = build_pinnacle_close_map(pin_df, tip_ts, close_window_min=15.0)

    slice_results: dict[str, Any] = {}
    ev_bucket_diag: dict[str, Any] = {}
    bookmaker_breakdown: dict[str, Any] = {}
    proxy_comparison: dict[str, Any] = {}

    for s_min in SLICES_MIN:
        s_label = f"T-{s_min // 60}h" if s_min >= 60 else f"T-{s_min}m"
        slice_results[s_label] = {}

        bets_store: dict[str, dict[str, dict[str, list[dict[str, Any]]]]] = {
            lf: {mm: {rn: [] for rn in RULES} for mm in MATCH_MODES}
            for lf in LIVE_FILTERS
        }
        ev_bucket_bets: dict[str, list[dict[str, Any]]] = {bname: [] for bname, _, _ in EV_BUCKETS}

        # Main-Line-Only Proxy collectors (only on T-30m & T-15m, Fresh_60m/30m/15m, Rule B & Rule C)
        proxy_filters = ("Fresh_60m", "Fresh_30m", "Fresh_15m")
        proxy_rules = ("Rule_B_single_2pct", "Rule_C_single_3pct")
        oracle_oos_bets: dict[str, dict[str, list[dict[str, Any]]]] = {
            lf: {rn: [] for rn in proxy_rules} for lf in proxy_filters
        }
        proxy_oos_bets: dict[str, dict[str, list[dict[str, Any]]]] = {
            lf: {rn: [] for rn in proxy_rules} for lf in proxy_filters
        }
        proxy_abs_prob_errs: list[float] = []
        hist_errors: list[float] = []
        oos_proxy_matches = 0

        for m in matches_ord.itertuples(index=False):
            mid = m.match_id
            bm_dict = per_match_bm.get(mid)
            if bm_dict is None:
                continue
            tip_ts = pd.Timestamp(m.tipoff_utc)
            if tip_ts.tzinfo is None:
                tip_ts = tip_ts.tz_localize("UTC")
            as_of = tip_ts - pd.Timedelta(minutes=s_min)

            pin_lines = get_active_lines_causal(bm_dict["pinnacle"], as_of, tolerance_min=0.0)
            pin_main = pick_main_line(pin_lines)
            if pin_main is None:
                continue
            pq_main = pin_lines[pin_main]
            hs, aws = int(m.home_score), int(m.away_score)

            # Expanding sigma_hist strictly from prior matches (tipoff < current tipoff)
            sigma_hist = float(np.std(hist_errors, ddof=1)) if len(hist_errors) >= proxy_warmup_matches else None

            soft_main_records: list[dict[str, Any]] = []
            soft_proxy_records: list[dict[str, Any]] = []

            for bm in SOFT_BOOKS:
                bm_df = bm_dict.get(bm)
                if bm_df is None:
                    continue
                s_lines = get_active_lines_causal(bm_df, as_of, tolerance_min=0.0)
                s_main = pick_main_line(s_lines)
                if s_main is None:
                    continue
                sq = s_lines[s_main]
                live_flags = {
                    lf: _passes_causal_live_filter(bm_df, sq, as_of, lf) for lf in LIVE_FILTERS
                }
                ex_post_alive = _audit_ex_post_alive(bm_df, s_main, as_of)
                mtype_tag = "Main_to_Main" if abs(pin_main - s_main) < 1e-6 else "Pin_Alt_to_Soft_Main"

                # 1. Exact Pinnacle same-line match (Oracle Alt)
                if s_main in pin_lines:
                    pq = pin_lines[s_main]
                    soft_main_records.append(
                        {
                            "bookmaker": bm,
                            "line_value": s_main,
                            "match_type": mtype_tag,
                            "odds_first": sq.odds_home,
                            "odds_second": sq.odds_away,
                            "p_sharp_first": pq.p_power,
                            "p_sharp_second": 1.0 - pq.p_power,
                            "live_flags": live_flags,
                            "ex_post_alive": ex_post_alive,
                        }
                    )

                # 2. Main-Line-Only Proxy candidate (strictly |L_soft - L_pin| <= 2.0, expanding sigma_hist)
                if (
                    sigma_hist is not None
                    and abs(s_main - pin_main) <= proxy_max_line_diff + 1e-6
                ):
                    p_prox1 = proxy_prob_from_main_line(
                        market_type, pin_main, pq_main.p_power, s_main, sigma_hist
                    )
                    if s_main in pin_lines:
                        proxy_abs_prob_errs.append(abs(p_prox1 - pin_lines[s_main].p_power))
                    soft_proxy_records.append(
                        {
                            "bookmaker": bm,
                            "line_value": s_main,
                            "match_type": mtype_tag,
                            "odds_first": sq.odds_home,
                            "odds_second": sq.odds_away,
                            "p_proxy_first": p_prox1,
                            "p_proxy_second": 1.0 - p_prox1,
                            "p_oracle_first": pin_lines[s_main].p_power if s_main in pin_lines else np.nan,
                            "p_oracle_second": (1.0 - pin_lines[s_main].p_power) if s_main in pin_lines else np.nan,
                            "has_oracle": s_main in pin_lines,
                            "live_flags": live_flags,
                            "ex_post_alive": ex_post_alive,
                        }
                    )

            close_map = pin_close_maps[mid]

            # Main grid evaluation
            if soft_main_records:
                for lf in LIVE_FILTERS:
                    lf_recs = [r for r in soft_main_records if r["live_flags"][lf]]
                    if not lf_recs:
                        continue

                    if lf == "Fresh_60m" and s_min in (30, 15):
                        best_diag = None
                        best_diag_ev = -1e9
                        for rec in lf_recs:
                            for side_idx, sname in enumerate(side_names):
                                p_sh = rec["p_sharp_first"] if side_idx == 0 else rec["p_sharp_second"]
                                o_ex = rec["odds_first"] if side_idx == 0 else rec["odds_second"]
                                ev = p_sh * o_ex - 1.0
                                if ev >= 0.01 and o_ex <= 3.00 and ev > best_diag_ev:
                                    best_diag_ev = ev
                                    best_diag = (rec, sname, o_ex, ev)
                        if best_diag is not None:
                            rec, sname, o_ex, ev = best_diag
                            brec = _make_bet_record(mid, rec, sname, o_ex, ev, market_type, hs, aws, close_map)
                            for bname, lo, hi in EV_BUCKETS:
                                if lo <= ev < hi:
                                    ev_bucket_bets[bname].append(brec)
                                    break

                    for mm in MATCH_MODES:
                        if mm == "All_SoftMain":
                            mm_recs = lf_recs
                        elif mm == "Main_to_Main_Only":
                            mm_recs = [r for r in lf_recs if r["match_type"] == "Main_to_Main"]
                        else:
                            mm_recs = [r for r in lf_recs if r["match_type"] == "Pin_Alt_to_Soft_Main"]
                        if not mm_recs:
                            continue

                        for rname, rcfg in RULES.items():
                            best_cand = _select_best_bet(
                                mm_recs, side_names, rcfg, "p_sharp_first", "p_sharp_second"
                            )
                            if best_cand is not None:
                                rec, sname, o_ex, ev = best_cand
                                bets_store[lf][mm][rname].append(
                                    _make_bet_record(mid, rec, sname, o_ex, ev, market_type, hs, aws, close_map)
                                )

            # Proxy vs Oracle OOS head-to-head comparison (same OOS matches & |L_soft - L_pin| <= 2.0)
            if sigma_hist is not None and soft_proxy_records:
                oos_proxy_matches += 1
                for lf in proxy_filters:
                    p_recs = [r for r in soft_proxy_records if r["live_flags"][lf]]
                    o_recs = [r for r in p_recs if r["has_oracle"]]
                    for rname in proxy_rules:
                        rcfg = RULES[rname]
                        if p_recs:
                            bp = _select_best_bet(p_recs, side_names, rcfg, "p_proxy_first", "p_proxy_second")
                            if bp is not None:
                                rec, sname, o_ex, ev = bp
                                proxy_oos_bets[lf][rname].append(
                                    _make_bet_record(mid, rec, sname, o_ex, ev, market_type, hs, aws, close_map)
                                )
                        if o_recs:
                            bo = _select_best_bet(o_recs, side_names, rcfg, "p_oracle_first", "p_oracle_second")
                            if bo is not None:
                                rec, sname, o_ex, ev = bo
                                oracle_oos_bets[lf][rname].append(
                                    _make_bet_record(mid, rec, sname, o_ex, ev, market_type, hs, aws, close_map)
                                )

            # Update causal expanding residual history AFTER current match is processed
            err = ((hs - aws) + pin_main) if market_type == "spreads" else ((hs + aws) - pin_main)
            hist_errors.append(float(err))

        # Summarize main grid
        for lf in LIVE_FILTERS:
            slice_results[s_label][lf] = {}
            for mm in MATCH_MODES:
                slice_results[s_label][lf][mm] = {
                    rname: _summarize_bets(bets_store[lf][mm][rname], n_perm=n_perm)
                    for rname in RULES
                }

        # Proxy vs Oracle summary across ALL 5 slices (T-6h, T-3h, T-1h, T-30m, T-15m)
        proxy_comparison[s_label] = {
            "oos_matches_evaluated": int(oos_proxy_matches),
            "final_expanding_sigma_hist": round(float(np.std(hist_errors, ddof=1)), 4) if len(hist_errors) > 1 else None,
            "mean_abs_prob_error_vs_oracle": round(float(np.mean(proxy_abs_prob_errs)), 5) if proxy_abs_prob_errs else None,
            "filters": {},
        }
        for lf in proxy_filters:
            proxy_comparison[s_label]["filters"][lf] = {}
            for rn in proxy_rules:
                ob = oracle_oos_bets[lf][rn]
                pb = proxy_oos_bets[lf][rn]
                o_keys = {(b["match_id"], b["bookmaker"], b["side"], b["line_value"]) for b in ob}
                p_keys = {(b["match_id"], b["bookmaker"], b["side"], b["line_value"]) for b in pb}
                inter = o_keys & p_keys
                union = o_keys | p_keys
                proxy_comparison[s_label]["filters"][lf][rn] = {
                    "oracle_alt": _summarize_bets(ob, n_perm=n_perm),
                    "main_line_proxy": _summarize_bets(pb, n_perm=n_perm),
                    "overlap": {
                        "overlap_n": len(inter),
                        "jaccard": round(len(inter) / max(len(union), 1), 4),
                        "recall_vs_oracle": round(len(inter) / max(len(o_keys), 1), 4),
                        "precision_vs_oracle": round(len(inter) / max(len(p_keys), 1), 4),
                    },
                }

        if s_min in (30, 15):
            ev_bucket_diag[s_label] = {
                bname: _summarize_bets(ev_bucket_bets[bname], n_perm=n_perm)
                for bname, _, _ in EV_BUCKETS
            }
            # Per-bookmaker breakdown across Fresh_60m / Fresh_30m / Fresh_15m and Rule B / Rule C
            bookmaker_breakdown[s_label] = {}
            for lf in ("Fresh_60m", "Fresh_30m", "Fresh_15m"):
                bookmaker_breakdown[s_label][lf] = {}
                for rn in ("Rule_B_single_2pct", "Rule_C_single_3pct"):
                    bl = bets_store[lf]["All_SoftMain"][rn]
                    bookmaker_breakdown[s_label][lf][rn] = {
                        bm: _summarize_bets([b for b in bl if b["bookmaker"] == bm], n_perm=n_perm)
                        for bm in SOFT_BOOKS
                    }

    return {
        "usable_matches_with_pinnacle": int(len(per_match_bm)),
        "slice_filter_mode_rule_grid": slice_results,
        "ev_bucket_diag_Fresh60m_AllSoftMain": ev_bucket_diag,
        "bookmaker_breakdown": bookmaker_breakdown,
        "main_line_proxy_comparison": proxy_comparison,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Pure Sharp Cross-Book Alpha, Freshness, Bookmaker & Main-Line Proxy Audit"
    )
    parser.add_argument("--db", default=str(DEFAULT_MULTILINE_DB), help="Isolated multi-line SQLite DB")
    parser.add_argument("--report-out", default=str(DEFAULT_REPORT_OUT), help="Output JSON report path")
    parser.add_argument("--n-perm", type=int, default=10000, help="Monte Carlo permutation draws")
    args = parser.parse_args()

    db_path = Path(args.db)
    matches, all_snaps = load_multiline_db_readonly(db_path, market_types=("spreads", "totals"))

    report: dict[str, Any] = {
        "db_path": str(db_path),
        "total_settled_matches": int(len(matches)),
        "markets": {},
    }

    for mtype in ("spreads", "totals"):
        sub = all_snaps[all_snaps["market_type"] == mtype]
        report["markets"][mtype] = analyze_market(matches, sub, mtype, n_perm=args.n_perm)

    out_path = Path(args.report_out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved report to {out_path} (matches={len(matches)})")


if __name__ == "__main__":
    main()
