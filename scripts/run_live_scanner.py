"""
scripts/run_live_scanner.py — Pre-Tipoff Inference, Paper-Ledger & Alert Scanner.

Implements AI_AGENT_SPEC v2.0 Section 3.1-3.2:
- Scans upcoming NBA matches in SQLite WAL (T-60m / T-30m / T-15m windows).
- Respects launch safety locks in config/settings.yaml:
    paper_trading: true          (never places real-money orders)
    use_residual_booster: false  (booster=None -> graceful Pinnacle Power+Shin P_sharp fallback)
- Evaluates dual-channel decision_engine.decide_signal() with full risk caps & circuit breakers.
- Atomically writes model_predictions + paper_ledger and dispatches JSON alerts.

Usage:
    python scripts/run_live_scanner.py --once
    python scripts/run_live_scanner.py
"""
from __future__ import annotations

import argparse
import logging
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.input.cleaner import sanitize_snapshots
from src.input.db_manager import (
    DEFAULT_DB_PATH,
    DEFAULT_SETTINGS_PATH,
    get_connection,
    get_upcoming_matches,
    init_db,
    load_settings,
    load_snapshots_df,
)
from src.input.devig import devig_two_way
from src.input.odds_collector import parse_utc_iso, to_utc_iso
from src.output.decision_engine import decide_signal
from src.output.daily_digest import maybe_send_daily_digest
from src.output.ledger_and_risk import (
    get_daily_exposure_pct,
    get_rolling_clv,
    get_rolling_drawdown,
    has_bet_for_match,
    record_prediction_and_paper_bet,
    settle_finished_bets,
)
from src.output.monitoring import settle_clv_for_bets
from src.output.notifier import (
    build_signal_payload,
    dispatch_mobile_push,
    format_green_card_message,
    format_risk_alert_message,
    format_st_proxy_card_message,
    record_sent_notification,
    record_sent_st_proxy_card,
    record_system_alert,
    send_webhook_alert,
    should_send_daily_system_alert,
    should_send_green_card,
    should_send_st_proxy_card,
)
from src.output.pricing_adapter import MicrostructurePricingAdapter
from src.output.shadow_ledger import (
    record_shadow_tiers_for_match,
    record_st_proxy_shadow_with_detail,
)
from src.process.microstructure import build_features

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("run_live_scanner")


def filter_latest_poll_online_quotes(
    df_h2h: pd.DataFrame,
    tolerance_sec: float = 120.0,
) -> pd.DataFrame:
    """
    Live-Batch Anti-Dead-Quote Lock:
    Returns ONLY bookmaker quotes that appeared alive in the match's MOST RECENT valid
    API polling batch (last_seen_utc >= latest_poll_ts - tolerance_sec).
    Prevents vanished/suspended soft books' stale historical quotes from triggering signals.
    """
    if df_h2h.empty:
        return df_h2h.copy()
    work = df_h2h.copy()
    if "last_seen_utc" in work.columns:
        ts_col = pd.to_datetime(work["last_seen_utc"], utc=True).fillna(
            pd.to_datetime(work["captured_utc"], utc=True)
        )
    else:
        ts_col = pd.to_datetime(work["captured_utc"], utc=True)
    work["_live_ts"] = ts_col
    latest_poll_ts = work["_live_ts"].max()
    online = work[work["_live_ts"] >= (latest_poll_ts - pd.Timedelta(seconds=tolerance_sec))].copy()
    online = online.sort_values("_live_ts").drop_duplicates(subset=["bookmaker"], keep="last")
    return online.drop(columns=["_live_ts"])


def _count_soft_deviating(
    online_h2h: pd.DataFrame,
    p_sharp_home: float,
    side: str,
    min_ev: float,
) -> int:
    """Count distinct ONLINE soft bookmakers offering EV >= min_ev on `side` vs sharp prob."""
    soft_df = online_h2h[online_h2h["book_tier"] == "soft"]
    if soft_df.empty:
        return 0
    cnt = 0
    for _, r in soft_df.iterrows():
        odds = float(r["odds_home"]) if side == "home" else float(r["odds_away"])
        p_side = p_sharp_home if side == "home" else (1.0 - p_sharp_home)
        if p_side * odds - 1.0 >= min_ev:
            cnt += 1
    return cnt


def scan_once(
    settings_path: str | Path = DEFAULT_SETTINGS_PATH,
    db_path: str | Path | None = None,
) -> dict[str, Any]:
    cfg = load_settings(settings_path)
    target_db = Path(db_path or cfg.get("database", {}).get("path", DEFAULT_DB_PATH))
    init_db(target_db)

    safety = cfg.get("execution_safety", {})
    paper_trading = bool(safety.get("paper_trading", True))
    use_booster = bool(safety.get("use_residual_booster", False))
    bankroll = float(safety.get("bankroll_usd", 10000.0))
    webhook_url = str(safety.get("notifier_webhook_url", "")).strip() or None
    rc = cfg["risk_controls"]
    mode = cfg["channel_execution"]["mode"]
    min_ev = float(cfg["channel_execution"].get(f"{mode.replace('_ev', '').replace('_sniper', '')}_params", {}).get("min_ev", 0.02))
    target_books = [b.lower() for b in cfg.get("bookmakers", {}).get("target", ["pinnacle"])]

    # Safety lock: booster=None unless explicitly enabled with a valid model path
    booster = None
    if use_booster and safety.get("booster_model_path"):
        import lightgbm as lgb

        booster = lgb.Booster(model_file=str(safety["booster_model_path"]))

    adapter = MicrostructurePricingAdapter(feature_fn=build_features, booster=booster, temp_alpha=1.0)

    now_dt = datetime.now(timezone.utc)
    now_iso = to_utc_iso(now_dt)
    now_ts = pd.Timestamp(now_dt)
    today_utc = now_iso[:10]

    conn = get_connection(target_db)
    scanned = 0
    triggered = 0
    actions_log: list[dict[str, Any]] = []
    try:
        # First settle any finished games and CLV records
        settled_bets = settle_finished_bets(conn)
        settled_clv = settle_clv_for_bets(conn)

        upcoming = get_upcoming_matches(conn, now_iso)
        daily_used = get_daily_exposure_pct(conn, today_utc)
        rolling_dd = get_rolling_drawdown(conn, bankroll)
        rolling_clv = get_rolling_clv(conn, window=100, min_samples=100)

        for m in upcoming:
            match_id = m["match_id"]
            tip_dt = parse_utc_iso(m["tipoff_utc"])
            mtt = (tip_dt - now_dt).total_seconds() / 60.0
            if mtt <= 0.0:
                continue

            if rc.get("one_bet_per_match", True) and has_bet_for_match(conn, match_id):
                continue

            snaps = load_snapshots_df(conn, match_id=match_id)
            snaps_clean = sanitize_snapshots(snaps)
            df_h2h = snaps_clean[snaps_clean["market_type"] == "h2h"]
            if df_h2h.empty:
                continue

            # Live-Batch Anti-Dead-Quote Lock: ONLY quotes present in the latest valid poll batch
            online_h2h = filter_latest_poll_online_quotes(df_h2h, tolerance_sec=120.0)
            df_sharp = online_h2h[online_h2h["book_tier"] == "sharp"]
            if df_sharp.empty:
                continue
            pin = df_sharp[df_sharp["bookmaker"] == "pinnacle"]
            sharp_row = (pin if not pin.empty else df_sharp).iloc[-1]

            pred = adapter.predict_home_prob(
                snaps_clean,
                as_of_utc=now_ts,
                sharp_odds_h=float(sharp_row["odds_home"]),
                sharp_odds_a=float(sharp_row["odds_away"]),
            )
            scanned += 1

            p_home = float(pred["p_final"])
            p_sharp_home = float(pred["p_sharp"])

            # Isolated 3-tier shadow ledger (GREEN / BLUE / PURPLE) for 5..180m window
            record_shadow_tiers_for_match(
                conn,
                match_id=match_id,
                tipoff_utc=m["tipoff_utc"],
                recorded_utc=now_iso,
                mins_to_tipoff=mtt,
                home_team=m["home_team"],
                away_team=m["away_team"],
                p_sharp_home=p_sharp_home,
                online_h2h=online_h2h,
                cfg=cfg,
            )

            # Isolated Spreads & Totals Account #2 simulation ledger (5..30m window, Rule B 2%..12%)
            if 5.0 <= mtt <= 30.0:
                st_push_enabled = bool(cfg.get("notifications", {}).get("st_proxy_realtime_push", True))
                for st_mkt in ("spreads", "totals"):
                    df_st = snaps_clean[snaps_clean["market_type"] == st_mkt]
                    if not df_st.empty:
                        online_st = filter_latest_poll_online_quotes(df_st, tolerance_sec=120.0)
                        st_rec = record_st_proxy_shadow_with_detail(
                            conn,
                            match_id=match_id,
                            tipoff_utc=m["tipoff_utc"],
                            recorded_utc=now_iso,
                            mins_to_tipoff=mtt,
                            home_team=m["home_team"],
                            away_team=m["away_team"],
                            online_market_df=online_st,
                            market_type=st_mkt,
                        )
                        if st_rec is not None and st_push_enabled and should_send_st_proxy_card(conn, match_id, st_mkt):
                            st_title, st_body = format_st_proxy_card_message(
                                market_type=st_mkt,
                                home_team=m["home_team"],
                                away_team=m["away_team"],
                                side=st_rec["side"],
                                soft_main_line=st_rec["soft_main_line"],
                                pin_main_line=st_rec["pin_main_line"],
                                target_book=st_rec["target_book"],
                                mins_to_tipoff=mtt,
                                alert_odds=st_rec["odds_recorded"],
                                ev=st_rec["ev_recorded"],
                                kelly_stake_amt=st_rec["kelly_stake_amt"],
                                kelly_stake_pct=st_rec["kelly_stake_pct"],
                            )
                            st_push = dispatch_mobile_push(st_title, st_body, group="NBA让分大小分模拟")
                            if st_push.get("sent"):
                                record_sent_st_proxy_card(
                                    conn,
                                    match_id,
                                    st_mkt,
                                    st_rec["target_book"],
                                    st_rec["odds_recorded"],
                                    st_rec["ev_recorded"],
                                )

            # Pick best available quote among ONLINE soft/target books (fallback to sharp if none online)
            online_exec = online_h2h[online_h2h["book_tier"].isin(["soft", "target"])]
            pool = online_exec if not online_exec.empty else online_h2h
            best_h_row = pool.loc[pool["odds_home"].idxmax()]
            best_a_row = pool.loc[pool["odds_away"].idxmax()]

            sides = [
                ("home", p_home, p_sharp_home, float(best_h_row["odds_home"]), str(best_h_row["bookmaker"])),
                ("away", 1.0 - p_home, 1.0 - p_sharp_home, float(best_a_row["odds_away"]), str(best_a_row["bookmaker"])),
            ]
            best_side, best_p, best_p_sharp, best_odds, tgt_book = max(
                sides, key=lambda x: x[1] * x[3] - 1.0
            )

            soft_dev = _count_soft_deviating(online_h2h, p_sharp_home, best_side, min_ev=min_ev)
            dec = decide_signal(
                p_model=best_p,
                p_sharp=best_p_sharp,
                odds_target=best_odds,
                bankroll=bankroll,
                daily_used_pct=daily_used,
                rolling_dd=rolling_dd,
                rolling_100_clv=rolling_clv,
                cfg=cfg,
                micro_diag={"soft_deviating_count": soft_dev},
            )

            pred_row = {
                "match_id": match_id,
                "decision_utc": now_iso,
                "mins_to_tipoff": mtt,
                "model_version": pred["model_version"],
                "p_sharp_power": pred["p_power"],
                "p_sharp_shin": pred["p_shin"],
                "shin_z": pred["shin_z"],
                "residual_logit": pred["residual_logit"],
                "temp_alpha": pred["temp_alpha"],
                "p_final_home": p_home,
            }

            bet_row = None
            if dec["action"] == "TRIGGER_BET":
                bet_row = {
                    "match_id": match_id,
                    "placed_utc": now_iso,
                    "channel_mode": mode,
                    "target_book": tgt_book,
                    "market_type": "h2h",
                    "side": best_side,
                    "p_model": best_p,
                    "odds_alert": best_odds,
                    "odds_executed": best_odds,
                    "ev_alert": dec["ev"],
                    "stake_pct": dec["stake_pct"],
                    "stake_amt": dec["stake_amt"],
                    "status": "OPEN",
                    "pnl_amt": None,
                }

            _, bet_id = record_prediction_and_paper_bet(
                conn,
                pred_row,
                bet_row,
                one_bet_per_match=bool(rc.get("one_bet_per_match", True)),
            )

            if bet_id is not None:
                triggered += 1
                daily_used += dec["stake_pct"]
                payload = build_signal_payload(
                    match_id=match_id,
                    home_team=m["home_team"],
                    away_team=m["away_team"],
                    side=best_side,
                    market_type="h2h",
                    target_book=tgt_book,
                    p_sharp=best_p_sharp,
                    p_final=best_p,
                    residual_logit=pred["residual_logit"],
                    odds_target=best_odds,
                    ev=dec["ev"],
                    stake_pct=dec["stake_pct"],
                    stake_amt=dec["stake_amt"],
                    action=dec["action"],
                    paper_trading=paper_trading,
                )
                send_webhook_alert(payload, webhook_url=webhook_url)
                actions_log.append(payload)

                # Mode 2 Realtime Push: ONLY 🟢 GREEN within 5..180m window + SQLite anti-spam dedup
                notif_cfg = cfg.get("notifications", {})
                rt_enabled = bool(notif_cfg.get("realtime_green_push", True))
                rt_min = float(notif_cfg.get("realtime_min_mtt", 5))
                rt_max = float(notif_cfg.get("realtime_max_mtt", 180))
                if (
                    rt_enabled
                    and rt_min <= mtt <= rt_max
                    and should_send_green_card(conn, match_id, best_side, tgt_book, best_odds, dec["ev"])
                ):
                    title, body = format_green_card_message(
                        home_team=m["home_team"],
                        away_team=m["away_team"],
                        side=best_side,
                        target_book=tgt_book,
                        mins_to_tipoff=mtt,
                        alert_odds=best_odds,
                        p_final=best_p,
                        min_ev=min_ev,
                        stake_amt=dec["stake_amt"],
                        stake_pct=dec["stake_pct"],
                        ev=dec["ev"],
                        paper_trading=paper_trading,
                    )
                    push_res = dispatch_mobile_push(title, body)
                    if any(push_res.values()):
                        record_sent_notification(conn, match_id, best_side, tgt_book, best_odds, dec["ev"])
            elif dec["action"] == "HALT_CIRCUIT_BREAKER":
                logger.warning("Circuit breaker triggered for %s: %s", match_id, dec)
                if should_send_daily_system_alert(conn, "HALT_CIRCUIT_BREAKER"):
                    title, body = format_risk_alert_message(
                        "HALT_CIRCUIT_BREAKER",
                        f"滚动回撤={rolling_dd*100:.2f}%，近100场CLV={rolling_clv*100:+.2f}%。系统已自动停机锁单，请登录看板核查。",
                    )
                    if any(dispatch_mobile_push(title, body).values()):
                        record_system_alert(conn, "HALT_CIRCUIT_BREAKER")
            elif dec["action"] == "MANUAL_REVIEW_DIRTY_EV":
                logger.warning("Dirty-EV guard triggered for %s: %s", match_id, dec)

        # Mode 2 Daily 19:00 Beijing panoramic review digest (strictly once per Beijing day; Sat appends 7d summary)
        maybe_send_daily_digest(conn, cfg, now_utc=now_dt)
    finally:
        conn.close()

    summary = {
        "scan_utc": now_iso,
        "paper_trading": paper_trading,
        "model_mode": "booster" if booster is not None else "sharp_fallback_booster_None",
        "matches_scanned": scanned,
        "bets_triggered": triggered,
        "bets_settled": settled_bets,
        "clv_settled": settled_clv,
    }
    logger.info("Live scan summary: %s", summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="NBA Microstructure Pre-Tipoff Live/Paper Scanner")
    parser.add_argument("--settings", default=str(DEFAULT_SETTINGS_PATH))
    parser.add_argument("--db", default=None)
    parser.add_argument("--once", action="store_true", help="Run a single scan pass and exit")
    parser.add_argument("--interval-min", type=int, default=5, help="Loop interval in minutes when not --once")
    args = parser.parse_args()

    if args.once:
        scan_once(settings_path=args.settings, db_path=args.db)
        return

    logger.info("Starting continuous pre-tipoff paper scanner (every %d min)...", args.interval_min)
    try:
        while True:
            scan_once(settings_path=args.settings, db_path=args.db)
            time.sleep(args.interval_min * 60)
    except KeyboardInterrupt:
        logger.info("Live scanner stopped cleanly.")


if __name__ == "__main__":
    main()
