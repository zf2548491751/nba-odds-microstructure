"""
tests/test_midgame_movement.py — Unit Tests for Mid-Game Movement Prediction & Cross-DB Causal Alignment.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from scripts.research_midgame_movement import (
    _fit_fold_h2h_divergence,
    extract_midgame_features_and_targets,
    get_pinnacle_h2h_logit_causal,
)


def _make_sample_snaps() -> tuple[pd.DataFrame, pd.DataFrame, pd.Timestamp]:
    tip = pd.Timestamp("2026-12-10T02:00:00Z")
    snaps = pd.DataFrame(
        [
            # Pinnacle -4.5 at T-4h -> T-1h
            {
                "match_id": "m1",
                "captured_utc": tip - pd.Timedelta(minutes=240),
                "last_seen_utc": tip - pd.Timedelta(minutes=1),
                "mins_to_tipoff": 240.0,
                "bookmaker": "pinnacle",
                "book_tier": "sharp",
                "market_type": "spreads",
                "line_value": -4.5,
                "odds_home": 1.95,
                "odds_away": 1.95,
                "is_suspended": 0,
            },
            # Pinnacle shifts -4.5 price at T-5m (closing)
            {
                "match_id": "m1",
                "captured_utc": tip - pd.Timedelta(minutes=5),
                "last_seen_utc": tip - pd.Timedelta(seconds=1),
                "mins_to_tipoff": 5.0,
                "bookmaker": "pinnacle",
                "book_tier": "sharp",
                "market_type": "spreads",
                "line_value": -4.5,
                "odds_home": 1.80,
                "odds_away": 2.10,
                "is_suspended": 0,
            },
            # Pinnacle new main line -5.5 at T-5m (closing)
            {
                "match_id": "m1",
                "captured_utc": tip - pd.Timedelta(minutes=5),
                "last_seen_utc": tip - pd.Timedelta(seconds=1),
                "mins_to_tipoff": 5.0,
                "bookmaker": "pinnacle",
                "book_tier": "sharp",
                "market_type": "spreads",
                "line_value": -5.5,
                "odds_home": 1.95,
                "odds_away": 1.95,
                "is_suspended": 0,
            },
            # Soft book active at T-3h on -4.5
            {
                "match_id": "m1",
                "captured_utc": tip - pd.Timedelta(minutes=200),
                "last_seen_utc": tip - pd.Timedelta(seconds=1),
                "mins_to_tipoff": 200.0,
                "bookmaker": "unibet",
                "book_tier": "soft",
                "market_type": "spreads",
                "line_value": -4.5,
                "odds_home": 1.95,
                "odds_away": 1.95,
                "is_suspended": 0,
            },
        ]
    )
    h2h = pd.DataFrame(
        [
            {
                "match_id": "m1",
                "captured_utc": tip - pd.Timedelta(minutes=240),
                "last_seen_utc": tip - pd.Timedelta(minutes=10),
                "odds_home": 1.60,
                "odds_away": 2.45,
                "is_suspended": 0,
            },
            # Future H2H jump at T-5m (must NOT leak into T-3h!)
            {
                "match_id": "m1",
                "captured_utc": tip - pd.Timedelta(minutes=5),
                "last_seen_utc": tip - pd.Timedelta(seconds=1),
                "odds_home": 1.25,
                "odds_away": 4.20,
                "is_suspended": 0,
            },
        ]
    )
    return snaps, h2h, tip


def test_cross_db_h2h_causal_cutoff_zero_leakage() -> None:
    _, h2h, tip = _make_sample_snaps()
    as_of = tip - pd.Timedelta(minutes=180)
    l_base = get_pinnacle_h2h_logit_causal(h2h.iloc[:1], as_of)
    l_with_future = get_pinnacle_h2h_logit_causal(h2h, as_of)
    assert np.isclose(l_base, l_with_future, atol=1e-12)


def test_midgame_delta_p_and_delta_L_targets_and_feature_causality() -> None:
    snaps, h2h, tip = _make_sample_snaps()
    as_of = tip - pd.Timedelta(minutes=180)

    rec = extract_midgame_features_and_targets(snaps, h2h, as_of, tip, market_type="spreads")
    assert rec is not None
    # At T-3h, Pinnacle main line was -4.5 (balanced 1.95/1.95 -> p_now=0.50)
    assert rec["l_now"] == -4.5
    assert rec["l_close"] == -5.5
    assert rec["delta_L"] == pytest.approx(-1.0)
    assert rec["close_tier"] == "exact_close"
    # Closing price on -4.5 moved from 1.95/1.95 (0.50) to 1.80/2.10 (>0.50) -> positive delta_p
    assert rec["delta_p"] > 0.03

    # Perturb future snapshots strictly > as_of (keeping closing identical) -> features MUST be unchanged
    extra_future = pd.DataFrame(
        [
            {
                "match_id": "m1",
                "captured_utc": tip - pd.Timedelta(minutes=60),
                "last_seen_utc": tip - pd.Timedelta(minutes=50),
                "mins_to_tipoff": 60.0,
                "bookmaker": "pinnacle",
                "book_tier": "sharp",
                "market_type": "spreads",
                "line_value": -9.5,
                "odds_home": 1.95,
                "odds_away": 1.95,
                "is_suspended": 0,
            }
        ]
    )
    snaps_tamp = pd.concat([snaps, extra_future], ignore_index=True).sort_values("captured_utc")
    rec_tamp = extract_midgame_features_and_targets(snaps_tamp, h2h, as_of, tip, market_type="spreads")
    assert rec_tamp is not None
    for k, v1 in rec["features"].items():
        v2 = rec_tamp["features"][k]
        if np.isnan(v1):
            assert np.isnan(v2)
        else:
            assert np.isclose(v1, v2, atol=1e-12)


def test_fold_isolated_h2h_divergence_no_test_leakage() -> None:
    rng = np.random.default_rng(7)
    h2h_tr = rng.normal(0.0, 0.8, size=100)
    spread_tr = -8.0 * h2h_tr + rng.normal(0.0, 0.2, size=100)
    h2h_te = np.array([0.5, -0.5])
    spread_te = np.array([-3.0, 3.0])

    _, div_te_1 = _fit_fold_h2h_divergence(h2h_tr, spread_tr, h2h_te, spread_te)
    # Tampering test set values on other rows cannot affect fold coefficients
    _, div_te_2 = _fit_fold_h2h_divergence(
        h2h_tr, spread_tr, np.array([0.5, 99.0]), np.array([-3.0, -999.0])
    )
    assert np.isclose(div_te_1[0], div_te_2[0], atol=1e-12)
