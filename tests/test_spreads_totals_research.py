"""
tests/test_spreads_totals_research.py — Unit Tests for Spreads & Totals Offline Research Primitives.

Verifies:
1. Pure-causal active-line extraction & zero future leakage perturbation test.
2. Exact Push settlement for spreads & totals + Push-conditioned permutation test.
3. 3-tier CLV closing-line alignment (exact_close > interp_close > unmatched).
4. Main-Line-Only Proxy exact identity, strict monotonicity, and integer-line continuity correction.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from scripts._spreads_totals_common import (
    build_st_features_causal,
    get_active_lines_causal,
    perm_p_conditioned_on_non_push,
    pick_main_line,
    proxy_prob_from_main_line,
    resolve_closing_clv_tiered,
    settle_outcome,
)


def _sample_multiline_df() -> pd.DataFrame:
    tip = pd.Timestamp("2026-12-10T01:00:00Z")
    rows = [
        # Pinnacle -4.5 (balanced main line at T-30m)
        {
            "match_id": "m1",
            "captured_utc": tip - pd.Timedelta(minutes=90),
            "last_seen_utc": tip - pd.Timedelta(minutes=1),
            "mins_to_tipoff": 90.0,
            "bookmaker": "pinnacle",
            "book_tier": "sharp",
            "market_type": "spreads",
            "line_value": -4.5,
            "odds_home": 1.95,
            "odds_away": 1.95,
            "is_suspended": 0,
        },
        # Pinnacle -3.5 (alt line at T-30m)
        {
            "match_id": "m1",
            "captured_utc": tip - pd.Timedelta(minutes=90),
            "last_seen_utc": tip - pd.Timedelta(minutes=1),
            "mins_to_tipoff": 90.0,
            "bookmaker": "pinnacle",
            "book_tier": "sharp",
            "market_type": "spreads",
            "line_value": -3.5,
            "odds_home": 1.75,
            "odds_away": 2.18,
            "is_suspended": 0,
        },
        # Soft book bet365 main line lagging at -3.5
        {
            "match_id": "m1",
            "captured_utc": tip - pd.Timedelta(minutes=45),
            "last_seen_utc": tip - pd.Timedelta(minutes=1),
            "mins_to_tipoff": 45.0,
            "bookmaker": "bet365",
            "book_tier": "soft",
            "market_type": "spreads",
            "line_value": -3.5,
            "odds_home": 1.91,
            "odds_away": 1.91,
            "is_suspended": 0,
        },
    ]
    return pd.DataFrame(rows)


def test_multiline_causal_cutoff_zero_future_leakage() -> None:
    tip = pd.Timestamp("2026-12-10T01:00:00Z")
    as_of = tip - pd.Timedelta(minutes=30)
    df_base = _sample_multiline_df()

    feats_base, ml_base, q_base = build_st_features_causal(
        df_base, as_of, tip, market_type="spreads", tolerance_min=25.0
    )
    assert ml_base == -4.5
    assert q_base is not None

    # Inject extreme future quotes strictly AFTER as_of
    future_rows = pd.DataFrame(
        [
            {
                "match_id": "m1",
                "captured_utc": tip - pd.Timedelta(minutes=5),
                "last_seen_utc": tip - pd.Timedelta(minutes=1),
                "mins_to_tipoff": 5.0,
                "bookmaker": "pinnacle",
                "book_tier": "sharp",
                "market_type": "spreads",
                "line_value": -7.5,
                "odds_home": 1.95,
                "odds_away": 1.95,
                "is_suspended": 0,
            }
        ]
    )
    df_tampered = pd.concat([df_base, future_rows], ignore_index=True)

    feats_tamp, ml_tamp, _ = build_st_features_causal(
        df_tampered, as_of, tip, market_type="spreads", tolerance_min=25.0
    )
    assert ml_tamp == ml_base
    for k in feats_base:
        v1, v2 = feats_base[k], feats_tamp[k]
        if np.isnan(v1):
            assert np.isnan(v2), f"Future leakage detected in {k}"
        else:
            assert np.isclose(v1, v2, atol=1e-12), f"Future leakage detected in {k}"


def test_push_settlement_and_conditioned_permutation() -> None:
    # Spreads push: 110 + (-4.0) == 106
    assert settle_outcome("spreads", "home", -4.0, 110, 106) == "PUSH"
    assert settle_outcome("spreads", "away", -4.0, 110, 106) == "PUSH"
    assert settle_outcome("spreads", "home", -3.5, 110, 106) == "WON"
    assert settle_outcome("spreads", "away", -4.5, 110, 106) == "WON"

    # Totals push: 112 + 110 == 222.0
    assert settle_outcome("totals", "over", 222.0, 112, 110) == "PUSH"
    assert settle_outcome("totals", "under", 222.0, 112, 110) == "PUSH"
    assert settle_outcome("totals", "over", 221.5, 112, 110) == "WON"
    assert settle_outcome("totals", "under", 222.5, 112, 110) == "WON"

    # Conditioned-on-non-push permutation test: 100% wins on non-push should yield tiny p-value
    odds = np.full(15, 2.0)
    statuses = np.array(["WON"] * 12 + ["PUSH"] * 3, dtype=object)
    p_null = np.full(15, 0.5)
    p_val = perm_p_conditioned_on_non_push(odds, statuses, p_null, n_perm=5000, seed=42)
    assert p_val < 0.005


def test_tiered_closing_clv_alignment() -> None:
    close_map = {-5.5: 0.45, -4.5: 0.50, -3.5: 0.55}

    # Tier 1: exact same-line
    p1, clv1, t1 = resolve_closing_clv_tiered(close_map, -4.5, "home", 2.10)
    assert t1 == "exact_close"
    assert p1 == pytest.approx(0.50)
    assert clv1 == pytest.approx(0.50 * 2.10 - 1.0)

    # Tier 2: adjacent-line Logit interpolation (-4.0 halfway between -4.5 and -3.5)
    p2, clv2, t2 = resolve_closing_clv_tiered(close_map, -4.0, "home", 2.00)
    assert t2 == "interp_close"
    assert 0.50 < p2 < 0.55
    assert clv2 == pytest.approx(p2 * 2.00 - 1.0)

    # Tier 3: out of ladder -> unmatched (never extrapolated)
    p3, clv3, t3 = resolve_closing_clv_tiered(close_map, -1.5, "home", 1.80)
    assert t3 == "unmatched"
    assert p3 is None and clv3 is None


def test_main_line_only_proxy_identity_and_monotonicity() -> None:
    # Exact identity when l_soft == l_pin (both half-point and integer)
    assert proxy_prob_from_main_line("spreads", -4.5, 0.512, -4.5, 12.0) == pytest.approx(0.512, abs=1e-9)
    assert proxy_prob_from_main_line("spreads", -4.0, 0.487, -4.0, 12.0) == pytest.approx(0.487, abs=1e-9)
    assert proxy_prob_from_main_line("totals", 225.5, 0.505, 225.5, 17.5) == pytest.approx(0.505, abs=1e-9)

    # Spreads monotonicity: higher (less negative) home line -> strictly higher home cover prob
    p_m55 = proxy_prob_from_main_line("spreads", -4.5, 0.50, -5.5, 12.0)
    p_m45 = proxy_prob_from_main_line("spreads", -4.5, 0.50, -4.5, 12.0)
    p_m40 = proxy_prob_from_main_line("spreads", -4.5, 0.50, -4.0, 12.0)
    p_m35 = proxy_prob_from_main_line("spreads", -4.5, 0.50, -3.5, 12.0)
    assert p_m55 < p_m45 < p_m40 < p_m35

    # Totals monotonicity: higher total line -> strictly lower Over prob
    p_2245 = proxy_prob_from_main_line("totals", 225.5, 0.50, 224.5, 17.5)
    p_2250 = proxy_prob_from_main_line("totals", 225.5, 0.50, 225.0, 17.5)
    p_2255 = proxy_prob_from_main_line("totals", 225.5, 0.50, 225.5, 17.5)
    p_2265 = proxy_prob_from_main_line("totals", 225.5, 0.50, 226.5, 17.5)
    assert p_2245 > p_2250 > p_2255 > p_2265

    # Invertibility symmetry: integer -> half -> integer recovers original prob
    p_half = proxy_prob_from_main_line("spreads", -4.0, 0.52, -4.5, 12.0)
    p_back = proxy_prob_from_main_line("spreads", -4.5, p_half, -4.0, 12.0)
    assert p_back == pytest.approx(0.52, abs=1e-6)
