"""
tests/test_risk_caps.py — Step 4 Mandatory Verification Suite (AI_AGENT_SPEC v2.0 Section 3.3).

Mandatory Pass Assertions:
1. booster=None gracefully falls back to Pinnacle Power+Shin P_sharp (p_final == p_sharp, residual_logit == 0.0).
2. Single-match stake NEVER exceeds 1.5% (<= 0.015).
3. Daily exposure NEVER exceeds 8.0% (daily_used + stake_pct <= 0.080; DAILY_CAP_REACHED at 8.0%).
4. EV > 15% triggers MANUAL_REVIEW_DIRTY_EV with stake_pct == 0.0.
5. rolling_dd >= 15% OR rolling_100_clv < 0 triggers HALT_CIRCUIT_BREAKER with stake_pct == 0.0.
6. high_vig_sniper retail trap shield (BLOCK_RETAIL_TRAP) & extreme lag sniper work as specified.
7. Launch safety locks in config/settings.yaml (paper_trading=True, use_residual_booster=False, low_vig_ev).
8. Atomic ledger + one_bet_per_match deduplication + CLV settlement + PSI > 0.25 drift audit.
"""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from scripts.run_live_scanner import filter_latest_poll_online_quotes
from src.input.db_manager import get_connection, init_db, insert_odds_snapshots, load_settings, upsert_match
from src.input.devig import devig_two_way
from src.output.decision_engine import decide_signal
from src.output.ledger_and_risk import (
    get_daily_exposure_pct,
    get_rolling_clv,
    get_rolling_drawdown,
    record_prediction_and_paper_bet,
    settle_finished_bets,
)
from src.output.monitoring import audit_feature_drift, compute_psi, settle_clv_for_bets
from src.output.notifier import (
    build_signal_payload,
    dispatch_mobile_push,
    format_green_card_message,
    format_risk_alert_message,
    record_sent_notification,
    send_webhook_alert,
    should_send_green_card,
)
from src.output.pricing_adapter import MicrostructurePricingAdapter

ROOT_DIR = Path(__file__).resolve().parents[1]


def _cfg() -> dict:
    return load_settings(ROOT_DIR / "config" / "settings.yaml")


# ---------------------------------------------------------------------------
# 1. Launch Safety Locks & booster=None Graceful Fallback
# ---------------------------------------------------------------------------

def test_launch_safety_locks_in_settings_yaml() -> None:
    cfg = _cfg()
    assert cfg["channel_execution"]["mode"] == "low_vig_ev"
    lv = cfg["channel_execution"]["low_vig_params"]
    assert lv["min_ev"] == pytest.approx(0.030)
    assert lv["max_ev_dirty_guard"] == pytest.approx(0.12)
    assert lv["max_odds"] == pytest.approx(3.00)
    assert lv["min_soft_deviating"] == 1

    rc = cfg["risk_controls"]
    assert rc["kelly_fraction"] == pytest.approx(0.125)
    assert rc["max_single_match_pct"] == pytest.approx(0.015)
    assert rc["max_daily_exposure_pct"] == pytest.approx(0.080)
    assert rc["one_bet_per_match"] is True
    assert rc["halt_max_drawdown"] == pytest.approx(0.150)
    assert rc["halt_rolling_100_clv"] == pytest.approx(0.000)

    safety = cfg["execution_safety"]
    assert safety["paper_trading"] is True
    assert safety["use_residual_booster"] is False


def test_pricing_adapter_booster_none_graceful_fallback() -> None:
    adapter = MicrostructurePricingAdapter(booster=None)
    as_of = pd.Timestamp("2026-12-15T00:30:00Z")
    res = adapter.predict_home_prob(
        snapshots_df=None,
        as_of_utc=as_of,
        sharp_odds_h=1.82,
        sharp_odds_a=2.12,
    )
    dv = devig_two_way(1.82, 2.12)
    assert res["p_final"] == pytest.approx(dv["p_power"], abs=1e-12)
    assert res["p_sharp"] == pytest.approx(dv["p_power"], abs=1e-12)
    assert res["residual_logit"] == 0.0
    assert res["p_shin"] == pytest.approx(dv["p_shin"], abs=1e-12)


# ---------------------------------------------------------------------------
# 2. Single-Match Cap (1.5%), Daily Cap (8.0%) & Dirty-EV Guard (> 15%)
# ---------------------------------------------------------------------------

def test_kelly_bounds_single_and_daily_caps() -> None:
    cfg = _cfg()

    # High valid EV (~11%, under 12% dirty guard) at low odds -> raw 1/8 Kelly > 1.5%, MUST cap at 1.5%
    dec_single = decide_signal(
        p_model=0.74,
        p_sharp=0.72,
        odds_target=1.50,  # EV = 0.74*1.50 - 1 = 0.11
        bankroll=10000.0,
        daily_used_pct=0.0,
        rolling_dd=0.0,
        rolling_100_clv=0.01,
        cfg=cfg,
    )
    assert dec_single["action"] == "TRIGGER_BET"
    assert dec_single["stake_pct"] <= 0.015
    assert dec_single["stake_pct"] == pytest.approx(0.015)
    assert dec_single["stake_amt"] == pytest.approx(150.0)

    # Near daily 8.0% cap (already used 7.5%) -> remaining cap is 0.5%
    dec_near_daily = decide_signal(
        p_model=0.74,
        p_sharp=0.72,
        odds_target=1.50,
        bankroll=10000.0,
        daily_used_pct=0.075,
        rolling_dd=0.0,
        rolling_100_clv=0.01,
        cfg=cfg,
    )
    assert dec_near_daily["action"] == "TRIGGER_BET"
    assert dec_near_daily["stake_pct"] == pytest.approx(0.005)
    assert 0.075 + dec_near_daily["stake_pct"] <= 0.080 + 1e-12

    # At daily 8.0% cap -> DAILY_CAP_REACHED with 0 stake
    dec_at_daily = decide_signal(
        p_model=0.60,
        p_sharp=0.58,
        odds_target=1.80,
        bankroll=10000.0,
        daily_used_pct=0.080,
        rolling_dd=0.0,
        rolling_100_clv=0.01,
        cfg=cfg,
    )
    assert dec_at_daily["action"] == "DAILY_CAP_REACHED"
    assert dec_at_daily["stake_pct"] == 0.0
    assert dec_at_daily["stake_amt"] == 0.0


def test_dirty_ev_guard_and_max_odds_and_min_soft_deviating() -> None:
    cfg = _cfg()

    # EV = 0.65 * 2.00 - 1 = 0.30 (> 15%) -> MUST trigger MANUAL_REVIEW_DIRTY_EV
    dec_dirty = decide_signal(
        p_model=0.65,
        p_sharp=0.60,
        odds_target=2.00,
        bankroll=10000.0,
        daily_used_pct=0.0,
        rolling_dd=0.0,
        rolling_100_clv=0.01,
        cfg=cfg,
    )
    assert dec_dirty["action"] == "MANUAL_REVIEW_DIRTY_EV"
    assert dec_dirty["stake_pct"] == 0.0

    # Odds > max_odds (4.50) -> NO_BET
    dec_longshot = decide_signal(
        p_model=0.22,
        p_sharp=0.20,
        odds_target=5.00,  # EV = +10%, but odds > 4.50
        bankroll=10000.0,
        daily_used_pct=0.0,
        rolling_dd=0.0,
        rolling_100_clv=0.01,
        cfg=cfg,
    )
    assert dec_longshot["action"] == "NO_BET"

    # Insufficient soft deviating count (0 < min_soft_deviating=1) -> NO_BET
    dec_soft_0 = decide_signal(
        p_model=0.55,
        p_sharp=0.53,
        odds_target=1.95,  # EV = +7.25%
        bankroll=10000.0,
        daily_used_pct=0.0,
        rolling_dd=0.0,
        rolling_100_clv=0.01,
        cfg=cfg,
        micro_diag={"soft_deviating_count": 0},
    )
    assert dec_soft_0["action"] == "NO_BET"

    # Rule C: single lagging soft book (soft_deviating_count == 1) with EV >= 3% -> TRIGGER_BET
    dec_soft_1 = decide_signal(
        p_model=0.55,
        p_sharp=0.53,
        odds_target=1.95,  # EV = +7.25%
        bankroll=10000.0,
        daily_used_pct=0.0,
        rolling_dd=0.0,
        rolling_100_clv=0.01,
        cfg=cfg,
        micro_diag={"soft_deviating_count": 1},
    )
    assert dec_soft_1["action"] == "TRIGGER_BET"


def test_live_batch_anti_dead_quote_lock() -> None:
    """
    A vanished/suspended soft book from an earlier poll batch MUST be excluded by
    filter_latest_poll_online_quotes() so stale dead quotes NEVER trigger a green card.
    """
    df_h2h = pd.DataFrame(
        [
            # Earlier poll at 20:00: bet365 had a juicy 2.30 quote, then vanished in 20:20 poll!
            {
                "match_id": "m_dead",
                "bookmaker": "bet365",
                "book_tier": "soft",
                "market_type": "h2h",
                "captured_utc": "2026-12-14T20:00:00Z",
                "last_seen_utc": "2026-12-14T20:00:00Z",
                "odds_home": 2.30,
                "odds_away": 1.70,
            },
            # Latest poll at 20:20: only pinnacle and unibet are online
            {
                "match_id": "m_dead",
                "bookmaker": "pinnacle",
                "book_tier": "sharp",
                "market_type": "h2h",
                "captured_utc": "2026-12-14T20:00:00Z",
                "last_seen_utc": "2026-12-14T20:20:00Z",
                "odds_home": 1.95,
                "odds_away": 1.95,
            },
            {
                "match_id": "m_dead",
                "bookmaker": "unibet",
                "book_tier": "soft",
                "market_type": "h2h",
                "captured_utc": "2026-12-14T20:20:00Z",
                "last_seen_utc": "2026-12-14T20:20:00Z",
                "odds_home": 1.92,
                "odds_away": 1.92,
            },
        ]
    )
    online = filter_latest_poll_online_quotes(df_h2h, tolerance_sec=120.0)
    assert set(online["bookmaker"].tolist()) == {"pinnacle", "unibet"}
    assert "bet365" not in set(online["bookmaker"].tolist())


# ---------------------------------------------------------------------------
# 3. Circuit Breaker: DD >= 15% OR CLV_100 < 0 -> HALT_CIRCUIT_BREAKER
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "rolling_dd,rolling_100_clv",
    [
        (0.15, 0.02),     # Exact 15% drawdown threshold
        (0.22, 0.05),     # Severe drawdown
        (0.03, -0.0001),  # Negative rolling 100-bet CLV
        (0.18, -0.02),    # Both tripped
    ],
)
def test_circuit_breaker_triggers_halt(rolling_dd: float, rolling_100_clv: float) -> None:
    cfg = _cfg()
    dec = decide_signal(
        p_model=0.60,
        p_sharp=0.58,
        odds_target=1.80,  # +8% EV
        bankroll=10000.0,
        daily_used_pct=0.0,
        rolling_dd=rolling_dd,
        rolling_100_clv=rolling_100_clv,
        cfg=cfg,
    )
    assert dec["action"] == "HALT_CIRCUIT_BREAKER"
    assert dec["stake_pct"] == 0.0
    assert dec["stake_amt"] == 0.0


# ---------------------------------------------------------------------------
# 4. High-Vig Sniper Mode (Retail Trap Shield & Extreme Lag Sniper)
# ---------------------------------------------------------------------------

def test_high_vig_sniper_shield_and_trigger() -> None:
    cfg = deepcopy(_cfg())
    cfg["channel_execution"]["mode"] = "high_vig_sniper"

    # Function 1: Retail trap shield
    dec_trap = decide_signal(
        p_model=0.55,
        p_sharp=0.52,
        odds_target=1.95,
        bankroll=10000.0,
        daily_used_pct=0.0,
        rolling_dd=0.0,
        rolling_100_clv=0.01,
        cfg=cfg,
        micro_diag={"sharp_target_gap_logit": -0.15},
    )
    assert dec_trap["action"] == "BLOCK_RETAIL_TRAP"
    assert dec_trap["stake_pct"] == 0.0

    # Function 2: Extreme lag sniper triggers when sharp_dp >= 0.06, stale >= 15m, EV >= 0.03
    dec_snipe = decide_signal(
        p_model=0.56,
        p_sharp=0.55,
        odds_target=1.90,  # EV = +6.4%
        bankroll=10000.0,
        daily_used_pct=0.0,
        rolling_dd=0.0,
        rolling_100_clv=0.01,
        cfg=cfg,
        micro_diag={"sharp_target_gap_logit": 0.10, "sharp_dp_30m": 0.07, "target_stale_mins": 20.0},
    )
    assert dec_snipe["action"] == "TRIGGER_BET"
    assert 0.0 < dec_snipe["stake_pct"] <= 0.015


# ---------------------------------------------------------------------------
# 5. Atomic Ledger, One-Bet-Per-Match, CLV Settlement & PSI Drift Audit
# ---------------------------------------------------------------------------

def test_atomic_ledger_clv_settlement_and_psi_drift(tmp_path: Path) -> None:
    db_file = tmp_path / "ledger_test.db"
    init_db(db_file)
    conn = get_connection(db_file)
    try:
        upsert_match(
            conn,
            {
                "match_id": "m_out_1",
                "league": "basketball_nba",
                "season": "2026-27",
                "tipoff_utc": "2026-12-15T01:00:00Z",
                "home_team": "Boston Celtics",
                "away_team": "Miami Heat",
                "home_score": 115,
                "away_score": 102,
                "home_win": 1,
            },
        )
        insert_odds_snapshots(
            conn,
            [
                {
                    "match_id": "m_out_1",
                    "captured_utc": "2026-12-15T00:58:00Z",
                    "mins_to_tipoff": 2.0,
                    "bookmaker": "pinnacle",
                    "book_tier": "sharp",
                    "market_type": "h2h",
                    "line_value": None,
                    "odds_home": 1.70,
                    "odds_away": 2.28,
                    "is_suspended": 0,
                }
            ],
        )
        conn.commit()

        pred_row = {
            "match_id": "m_out_1",
            "decision_utc": "2026-12-15T00:30:00Z",
            "mins_to_tipoff": 30.0,
            "model_version": "sharp_power_shin_fallback",
            "p_sharp_power": 0.56,
            "p_sharp_shin": 0.56,
            "shin_z": 0.015,
            "residual_logit": 0.0,
            "temp_alpha": 0.0,
            "p_final_home": 0.56,
        }
        bet_row = {
            "match_id": "m_out_1",
            "placed_utc": "2026-12-15T00:30:00Z",
            "channel_mode": "low_vig_ev",
            "target_book": "pinnacle",
            "market_type": "h2h",
            "side": "home",
            "p_model": 0.56,
            "odds_alert": 1.85,
            "odds_executed": 1.85,
            "ev_alert": 0.036,
            "stake_pct": 0.01,
            "stake_amt": 100.0,
        }

        _, bet_id_1 = record_prediction_and_paper_bet(conn, pred_row, bet_row, one_bet_per_match=True)
        _, bet_id_2 = record_prediction_and_paper_bet(conn, pred_row, bet_row, one_bet_per_match=True)
        assert bet_id_1 is not None
        assert bet_id_2 is None  # one_bet_per_match enforced!
        assert get_daily_exposure_pct(conn, "2026-12-15") == pytest.approx(0.01)

        assert settle_clv_for_bets(conn) == 1
        assert get_rolling_clv(conn, window=100, min_samples=1) > 0.0  # Pinnacle moved 1.85 -> 1.70 (positive CLV!)
        assert settle_finished_bets(conn) == 1
        assert get_rolling_drawdown(conn, 10000.0) == 0.0

        # Notifier payload local dispatch test
        payload = build_signal_payload(
            match_id="m_out_1",
            home_team="Boston Celtics",
            away_team="Miami Heat",
            side="home",
            market_type="h2h",
            target_book="pinnacle",
            p_sharp=0.56,
            p_final=0.56,
            residual_logit=0.0,
            odds_target=1.85,
            ev=0.036,
            stake_pct=0.01,
            stake_amt=100.0,
            action="TRIGGER_BET",
            paper_trading=True,
        )
        assert send_webhook_alert(payload, webhook_url=None) is True
    finally:
        conn.close()

    # PSI drift test: identical distribution ~ 0, shifted distribution > 0.25 -> retrain_required=True
    rng = np.random.default_rng(7)
    exp_df = pd.DataFrame({"f_stable": rng.normal(0, 1, 500), "f_drifted": rng.normal(0, 1, 500)})
    act_df = pd.DataFrame({"f_stable": rng.normal(0, 1, 500), "f_drifted": rng.normal(1.8, 1, 500)})
    assert compute_psi(exp_df["f_stable"], act_df["f_stable"]) < 0.25
    audit = audit_feature_drift(exp_df, act_df, ["f_stable", "f_drifted"], psi_threshold=0.25)
    assert "f_drifted" in audit["drifted_features"]
    assert "f_stable" not in audit["drifted_features"]
    assert audit["retrain_required"] is True


def test_mobile_push_template_and_antispam_dedup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Verify:
    1. Exact 4-line plain-Chinese Green Card title & body formatting.
    2. SQLite anti-spam dedup: blocks duplicate sends unless odds improved AND EV rose >= +1.5%.
    3. Mocked HTTP POST dispatch to both Bark and PushPlus, and silent no-op when unconfigured.
    """
    title, body = format_green_card_message(
        home_team="Boston Celtics",
        away_team="Los Angeles Lakers",
        side="home",
        target_book="bet365",
        mins_to_tipoff=29.6,
        alert_odds=1.92,
        p_final=0.56,
        min_ev=0.03,
        stake_amt=125.0,
        stake_pct=0.0125,
        ev=0.0752,
        paper_trading=True,
    )
    assert title == "🟢 NBA信号｜波士顿凯尔特人 胜（模拟盘）"
    lines = body.splitlines()
    assert len(lines) == 4
    assert lines[0] == "比赛：洛杉矶湖人 @ 波士顿凯尔特人（距开赛约 30 分钟）"
    assert lines[1] == "怎么买：在 BET365 买 波士顿凯尔特人 胜（全场独赢含加时）"
    assert lines[2] == "看赔率：当前 1.92（底线 1.84，低于底线放弃）"
    assert lines[3] == "买多少：建议 125 元（占本金 1.25%，优势 +7.5%）"

    r_title, _ = format_risk_alert_message("HALT_CIRCUIT_BREAKER", "回撤超标")
    assert r_title.startswith("🔴")

    # SQLite anti-spam deduplication check
    db_file = tmp_path / "notif_dedup.db"
    init_db(db_file)
    conn = get_connection(db_file)
    try:
        assert should_send_green_card(conn, "m1", "home", "bet365", 1.92, 0.050) is True
        record_sent_notification(conn, "m1", "home", "bet365", 1.92, 0.050)
        # Same odds/EV -> blocked
        assert should_send_green_card(conn, "m1", "home", "bet365", 1.92, 0.050) is False
        # Higher odds but EV only +0.8% (< 1.5%) -> still blocked
        assert should_send_green_card(conn, "m1", "home", "bet365", 1.94, 0.058) is False
        # Higher odds AND EV >= +1.5% -> allowed!
        assert should_send_green_card(conn, "m1", "home", "bet365", 1.98, 0.066) is True
    finally:
        conn.close()

    # Mocked Bark + PushPlus HTTP dispatch
    calls: list[tuple[str, dict]] = []

    class FakeResp:
        status_code = 200
        text = '{"code": 200}'
        def json(self):
            return {"code": 200}

    def fake_post(url: str, json: dict, timeout: int = 12):
        calls.append((url, json))
        return FakeResp()

    monkeypatch.setattr("src.output.notifier.requests.post", fake_post)
    res = dispatch_mobile_push(
        title,
        body,
        bark_url="https://api.day.app/test_key/",
        pushplus_token="test_pp_token",
    )
    assert res == {"bark": True, "pushplus": True}
    assert len(calls) == 2
    assert calls[0][1]["group"] == "NBA信号"
    assert calls[1][0] == "https://www.pushplus.plus/send"
    assert calls[1][1]["token"] == "test_pp_token"

    # Silent no-op when neither channel configured
    res_empty = dispatch_mobile_push(title, body, bark_url="", pushplus_token="")
    assert res_empty == {}
