"""
experiments/simple_ensemble_predictor/euroleague_live_runner.py

Physically Isolated EuroLeague (40-min FIBA) Multi-Model Cross-Prediction +
Daily 22:00 BJ Cutoff Freeze Lock + Next-Day Official Free API Auto Settlement.

Hard Red-Line Compliance:
- ZERO The Odds API / OddsPapi calls (100% free official EuroLeague JSON API + Sporttery de-vig).
- NEVER writes to `data/nba_odds_market.db`, `paper_ledger`, `clv_settlements`, `shadow_daily_ledger`,
  or NBA's `live_daily_predictions` / `live_daily_ledger`.
- Writes ONLY to dedicated isolated tables `euroleague_daily_predictions` and
  `euroleague_daily_ledger` inside `experiments/simple_ensemble_predictor/outputs/entertainment_sandbox.db`.
- Zero WeChat/Bark realtime push (silent dashboard viewing only).
"""
from __future__ import annotations

import json
import logging
import math
import sqlite3
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, Ridge

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from experiments.simple_ensemble_predictor.entertainment_pipeline import (
    FLAT_STAKE,
    INITIAL_BANKROLL,
    OUTPUT_DIR,
    SANDBOX_DB_PATH,
    settle_bet_status,
)
from experiments.simple_ensemble_predictor.models_abc import (
    LEAGUE_PRIORS,
    RollingFundamentalEngine,
    compute_vote_consensus,
    margin_to_win_prob,
    total_to_over_prob,
)
from src.input.devig import devig_two_way
from src.input.euroleague_client import (
    DEFAULT_CACHE_DIR,
    default_warmup_season_codes,
    infer_euroleague_season_code,
    load_euroleague_games_df,
    normalize_euroleague_team,
    to_chinese_euroleague_team_name,
)
from src.input.sporttery_client import (
    fetch_sporttery_euroleague_matches,
    parse_sporttery_payload,
)

logger = logging.getLogger("euroleague_live_runner")

BJ_TZ = timezone(timedelta(hours=8))
DEFAULT_NOMINAL_ODDS = 1.90


def _prob_to_logit(p: float) -> float:
    pc = float(np.clip(p, 1e-6, 1.0 - 1e-6))
    return float(math.log(pc / (1.0 - pc)))


def _now_bj() -> datetime:
    return datetime.now(BJ_TZ)


def _devig_sporttery_pair(o1: float | None, o2: float | None) -> float | None:
    """Compute Power de-vigged implied probability of side 1 from Sporttery two-way odds."""
    if o1 is None or o2 is None:
        return None
    try:
        f1, f2 = float(o1), float(o2)
        if f1 <= 1.0 or f2 <= 1.0:
            return None
        return float(devig_two_way(f1, f2)["p_power"])
    except Exception:
        return None


# =============================================================================
# 1. Isolated EuroLeague Sandbox Schema
# =============================================================================


def init_euroleague_live_tables(db_path: Path = SANDBOX_DB_PATH) -> sqlite3.Connection:
    """Create/open physically isolated EuroLeague tables inside `entertainment_sandbox.db`."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS euroleague_daily_predictions (
            pred_id INTEGER PRIMARY KEY AUTOINCREMENT,
            sale_date_bj TEXT NOT NULL,
            match_key TEXT NOT NULL,
            match_id TEXT,
            tipoff_utc TEXT,
            home_team TEXT NOT NULL,
            away_team TEXT NOT NULL,
            odds_source TEXT NOT NULL,
            single_allowed INTEGER NOT NULL DEFAULT 0,
            mnl_single INTEGER NOT NULL DEFAULT 0,
            hdc_single INTEGER NOT NULL DEFAULT 0,
            hilo_single INTEGER NOT NULL DEFAULT 0,
            predicted_at_bj TEXT NOT NULL,
            is_pre_2200_bj INTEGER NOT NULL DEFAULT 0,
            frozen_pre_2200 INTEGER NOT NULL DEFAULT 0,
            ml_home REAL,
            ml_away REAL,
            p_mkt_h2h REAL,
            line_spreads REAL,
            hdc_home REAL,
            hdc_away REAL,
            p_mkt_spreads REAL,
            line_totals REAL,
            hilo_over REAL,
            hilo_under REAL,
            p_mkt_totals REAL,
            p_h2h_A REAL,
            p_h2h_B REAL,
            p_h2h_C REAL,
            p_h2h_D REAL,
            consensus_h2h INTEGER NOT NULL DEFAULT 2,
            margin_A REAL,
            margin_B REAL,
            margin_C REAL,
            margin_D REAL,
            p_spreads_A REAL,
            p_spreads_B REAL,
            p_spreads_C REAL,
            p_spreads_D REAL,
            consensus_spreads INTEGER NOT NULL DEFAULT 2,
            total_A REAL,
            total_B REAL,
            total_C REAL,
            total_D REAL,
            p_totals_A REAL,
            p_totals_B REAL,
            p_totals_C REAL,
            p_totals_D REAL,
            consensus_totals INTEGER NOT NULL DEFAULT 2,
            double_week_home REAL DEFAULT 0.0,
            double_week_away REAL DEFAULT 0.0,
            road_trip_away REAL DEFAULT 0.0,
            is_neutral_venue INTEGER NOT NULL DEFAULT 0,
            summary_zh TEXT,
            status TEXT NOT NULL DEFAULT 'PENDING',
            home_score INTEGER,
            away_score INTEGER,
            settled_utc TEXT,
            UNIQUE(sale_date_bj, match_key)
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS euroleague_daily_ledger (
            bet_id INTEGER PRIMARY KEY AUTOINCREMENT,
            sale_date_bj TEXT NOT NULL,
            match_key TEXT NOT NULL,
            match_id TEXT,
            tipoff_utc TEXT,
            home_team TEXT NOT NULL,
            away_team TEXT NOT NULL,
            strategy TEXT NOT NULL,
            market_type TEXT NOT NULL,
            side TEXT NOT NULL,
            line_value REAL,
            odds REAL NOT NULL,
            odds_source TEXT,
            consensus_count INTEGER NOT NULL,
            model_d_prob REAL NOT NULL,
            model_d_expected REAL,
            stake_amt REAL NOT NULL DEFAULT 100.0,
            is_pre_2200_bj INTEGER NOT NULL DEFAULT 0,
            status TEXT NOT NULL DEFAULT 'PENDING',
            pnl_amt REAL NOT NULL DEFAULT 0.0,
            bankroll_after REAL,
            home_score INTEGER,
            away_score INTEGER,
            recorded_at_bj TEXT NOT NULL,
            UNIQUE(sale_date_bj, match_key, strategy, market_type)
        )
        """
    )
    conn.commit()
    return conn


# =============================================================================
# 2. Zero-Leakage EuroLeague Warmup (40-min Parameters + Cross-Season Rollover)
# =============================================================================


def train_euroleague_warmup_models(
    finished_df: pd.DataFrame,
) -> tuple[RollingFundamentalEngine, dict[str, Any]]:
    """
    Roll EuroLeague 40-min Models A/B/C strictly chronologically across finished games
    and fit regularized Model D (Logistic for H2H, Ridge for Spreads margin & Totals).
    """
    engine = RollingFundamentalEngine(league="EUROLEAGUE")
    hist_rows: list[dict[str, Any]] = []

    if not finished_df.empty:
        work = finished_df.sort_values(["tipoff_ts", "match_id"], kind="mergesort")
        for r in work.itertuples(index=False):
            if r.home_score is None or r.away_score is None or pd.isna(r.home_score) or pd.isna(r.away_score):
                continue
            is_neutral = bool(getattr(r, "is_neutral_venue", False))
            pred = engine.predict_pregame(
                home_team=str(r.home_team),
                away_team=str(r.away_team),
                tip_ts=r.tipoff_ts,
                season=str(r.season),
                is_neutral_venue=is_neutral,
            )
            hs, aws = int(r.home_score), int(r.away_score)
            hist_rows.append(
                {
                    **pred,
                    "home_win": 1 if hs > aws else 0,
                    "actual_margin": float(hs - aws),
                    "actual_total": float(hs + aws),
                }
            )
            engine.update_postgame(
                home_team=str(r.home_team),
                away_team=str(r.away_team),
                home_score=hs,
                away_score=aws,
                tip_ts=r.tipoff_ts,
                season=str(r.season),
            )

    models_d: dict[str, Any] = {"h2h": None, "margin": None, "total": None}
    if len(hist_rows) >= 50:
        hdf = pd.DataFrame(hist_rows[25:])
        y_h2h = hdf["home_win"].to_numpy(dtype=int)
        if len(np.unique(y_h2h)) >= 2:
            X_h2h = np.column_stack(
                [
                    [_prob_to_logit(p) for p in hdf["p_elo"]],
                    [_prob_to_logit(p) for p in hdf["p_net"]],
                    [_prob_to_logit(p) for p in hdf["p_pyth"]],
                ]
            )
            clf = LogisticRegression(C=0.2, max_iter=500)
            clf.fit(X_h2h, y_h2h)
            models_d["h2h"] = clf

        X_m = hdf[["margin_elo", "margin_net", "margin_pyth"]].to_numpy(dtype=float)
        reg_m = Ridge(alpha=50.0)
        reg_m.fit(X_m, hdf["actual_margin"].to_numpy(dtype=float))
        models_d["margin"] = reg_m

        X_t = hdf[["total_season", "total_pace", "total_last15"]].to_numpy(dtype=float)
        reg_t = Ridge(alpha=50.0)
        reg_t.fit(X_t, hdf["actual_total"].to_numpy(dtype=float))
        models_d["total"] = reg_t

    return engine, models_d


# =============================================================================
# 3. Slate Resolution (Sporttery EuroLeague -> Official Free Schedule Fallback)
# =============================================================================


def resolve_euroleague_daily_slate(
    *,
    sale_date_bj: str,
    now_utc: datetime,
    games_df: pd.DataFrame,
    sporttery_payload: dict[str, Any] | None = None,
    use_sporttery_network: bool = True,
) -> tuple[list[dict[str, Any]], str]:
    """
    Resolve EuroLeague games for `sale_date_bj`:
      1. Try Sporttery EuroLeague official odds (or provided payload / manual records).
         Align tipoff_utc / match_id / is_neutral_venue from free official EuroLeague schedule.
      2. If Sporttery returns HTTP 567 / empty, fall back gracefully to upcoming games in
         official EuroLeague schedule window [sale_date_bj 00:00 BJ, sale_date_bj+1 23:59 BJ].
    """
    day_start_bj = datetime.strptime(sale_date_bj, "%Y-%m-%d").replace(tzinfo=BJ_TZ)
    win_start_utc = pd.Timestamp(day_start_bj.astimezone(timezone.utc))
    win_end_utc = pd.Timestamp((day_start_bj + timedelta(days=2)).astimezone(timezone.utc))

    sched_window = pd.DataFrame()
    if not games_df.empty:
        sched_window = games_df[
            (games_df["tipoff_ts"] >= win_start_utc) & (games_df["tipoff_ts"] < win_end_utc)
        ].copy()

    # Build lookup by (home_team, away_team) from official schedule
    sched_lookup: dict[tuple[str, str], dict[str, Any]] = {}
    for r in sched_window.itertuples(index=False):
        sched_lookup[(str(r.home_team), str(r.away_team))] = {
            "match_id": str(r.match_id),
            "tipoff_utc": str(r.tipoff_utc),
            "is_neutral_venue": bool(getattr(r, "is_neutral_venue", False)),
            "played": bool(getattr(r, "played", False)),
        }

    sp_matches: list[dict[str, Any]] = []
    source_note = ""
    if sporttery_payload is not None:
        if isinstance(sporttery_payload, list):
            sp_matches = list(sporttery_payload)
        else:
            sp_matches = parse_sporttery_payload(sporttery_payload, league="EUROLEAGUE")
        source_note = f"sporttery_payload({len(sp_matches)}场)"
    elif use_sporttery_network:
        res = fetch_sporttery_euroleague_matches()
        if res.get("status") == "OK" and res.get("matches"):
            sp_matches = list(res["matches"])
            source_note = f"sporttery_live({len(sp_matches)}场)"
        else:
            source_note = f"sporttery_{res.get('status', 'UNAVAILABLE')}->official_schedule_fallback"
    else:
        source_note = "official_schedule_only"

    slate: list[dict[str, Any]] = []
    if sp_matches:
        for m in sp_matches:
            hc = normalize_euroleague_team(str(m.get("home_team") or m.get("home_team_zh") or ""))
            ac = normalize_euroleague_team(str(m.get("away_team") or m.get("away_team_zh") or ""))
            if not hc or not ac:
                continue
            ref = sched_lookup.get((hc, ac), {})
            tip_utc = str(ref.get("tipoff_utc") or "")
            if not tip_utc:
                tip_utc = (day_start_bj + timedelta(hours=27)).astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            slate.append(
                {
                    "match_key": f"{ac}@{hc}",
                    "match_id": ref.get("match_id") or m.get("sporttery_match_num") or None,
                    "tipoff_utc": tip_utc,
                    "home_team": hc,
                    "away_team": ac,
                    "odds_source": "sporttery",
                    "single_allowed": int(bool(m.get("single_allowed", False))),
                    "mnl_single": int(bool(m.get("mnl_single", False))),
                    "hdc_single": int(bool(m.get("hdc_single", False))),
                    "hilo_single": int(bool(m.get("hilo_single", False))),
                    "ml_home": m.get("ml_home"),
                    "ml_away": m.get("ml_away"),
                    "line_spreads": m.get("hdc_line_home"),
                    "hdc_home": m.get("hdc_home"),
                    "hdc_away": m.get("hdc_away"),
                    "line_totals": m.get("hilo_line"),
                    "hilo_over": m.get("hilo_over"),
                    "hilo_under": m.get("hilo_under"),
                    "is_neutral_venue": bool(ref.get("is_neutral_venue", False)),
                }
            )
        return slate, source_note

    # Fallback: unplayed upcoming EuroLeague official schedule games in [now_utc - 1h, win_end_utc)
    if not sched_window.empty:
        now_ts = pd.Timestamp(now_utc)
        cand = sched_window[(~sched_window["played"]) & (sched_window["tipoff_ts"] >= now_ts - pd.Timedelta(hours=1))]
        if cand.empty:
            cand = sched_window[~sched_window["played"]]
        for r in cand.itertuples(index=False):
            hc, ac = str(r.home_team), str(r.away_team)
            slate.append(
                {
                    "match_key": f"{ac}@{hc}",
                    "match_id": str(r.match_id),
                    "tipoff_utc": str(r.tipoff_utc),
                    "home_team": hc,
                    "away_team": ac,
                    "odds_source": "official_schedule_fallback",
                    "single_allowed": 0,
                    "mnl_single": 0,
                    "hdc_single": 0,
                    "hilo_single": 0,
                    "ml_home": None,
                    "ml_away": None,
                    "line_spreads": None,
                    "hdc_home": None,
                    "hdc_away": None,
                    "line_totals": None,
                    "hilo_over": None,
                    "hilo_under": None,
                    "is_neutral_venue": bool(getattr(r, "is_neutral_venue", False)),
                }
            )
    return slate, source_note


# =============================================================================
# 4. Single-Match EuroLeague Cross-Prediction & Plain-Chinese Attribution
# =============================================================================


def _build_euroleague_summary_zh(
    *,
    home_team: str,
    away_team: str,
    p_h2h_d: float,
    consensus_h2h: int,
    margin_d: float,
    total_d: float,
    dw_home: float,
    dw_away: float,
    rt_away: float,
    is_neutral: bool,
    p_mkt_h2h: float | None,
) -> str:
    h_zh = to_chinese_euroleague_team_name(home_team)
    a_zh = to_chinese_euroleague_team_name(away_team)
    winner = h_zh if p_h2h_d >= 0.5 else a_zh
    win_p = p_h2h_d if p_h2h_d >= 0.5 else (1.0 - p_h2h_d)
    cons_txt = "三模型全票一致(3/3)" if consensus_h2h == 3 else "模型存在分歧(2/1)"
    notes: list[str] = []
    if is_neutral:
        notes.append("中立场无主场加成")
    if dw_home >= 1.0:
        notes.append(f"{h_zh}处于双赛周体能承压")
    if dw_away >= 1.0:
        notes.append(f"{a_zh}处于双赛周体能承压")
    if rt_away >= 1.0:
        notes.append(f"{a_zh}连续客场奔波")
    if p_mkt_h2h is not None:
        mkt_p = p_mkt_h2h if p_h2h_d >= 0.5 else (1.0 - p_mkt_h2h)
        notes.append(f"竞彩去水基准 {mkt_p * 100:.1f}%")
    note_str = "；" + "，".join(notes) if notes else ""
    return (
        f"[欧篮联40分制] {cons_txt}看好{winner}（融合胜率 {win_p * 100:.1f}%｜"
        f"预计主队分差 {margin_d:+.1f} 分｜预计总分 {total_d:.1f} 分{note_str}）"
    )


def _predict_single_euroleague_match(
    engine: RollingFundamentalEngine,
    models_d: dict[str, Any],
    item: dict[str, Any],
    sale_date_bj: str,
) -> dict[str, Any]:
    tip_ts = pd.to_datetime(item["tipoff_utc"], utc=True)
    season = infer_euroleague_season_code(tip_ts.to_pydatetime())
    is_neutral = bool(item.get("is_neutral_venue", False))
    base = engine.predict_pregame(
        home_team=item["home_team"],
        away_team=item["away_team"],
        tip_ts=tip_ts,
        season=season,
        is_neutral_venue=is_neutral,
    )

    _, eff_spread_sig, eff_total_sig = engine._effective_league_priors()

    # Model D (stacked) or simple average fallback when warmup < 50 games
    if models_d.get("h2h") is not None:
        x_h = np.array(
            [[_prob_to_logit(base["p_elo"]), _prob_to_logit(base["p_net"]), _prob_to_logit(base["p_pyth"])]],
            dtype=float,
        )
        p_h2h_d = float(models_d["h2h"].predict_proba(x_h)[0, 1])
    else:
        p_h2h_d = float(np.mean([base["p_elo"], base["p_net"], base["p_pyth"]]))

    if models_d.get("margin") is not None:
        x_m = np.array([[base["margin_elo"], base["margin_net"], base["margin_pyth"]]], dtype=float)
        margin_d = float(models_d["margin"].predict(x_m)[0])
    else:
        margin_d = float(np.mean([base["margin_elo"], base["margin_net"], base["margin_pyth"]]))

    if models_d.get("total") is not None:
        x_t = np.array([[base["total_season"], base["total_pace"], base["total_last15"]]], dtype=float)
        total_d = float(models_d["total"].predict(x_t)[0])
    else:
        total_d = float(np.mean([base["total_season"], base["total_pace"], base["total_last15"]]))

    cons_h2h, _ = compute_vote_consensus((base["p_elo"], base["p_net"], base["p_pyth"]))

    line_sp = item.get("line_spreads")
    if line_sp is not None:
        lsp = float(line_sp)
        p_sp_a = margin_to_win_prob(base["margin_elo"], lsp, eff_spread_sig)
        p_sp_b = margin_to_win_prob(base["margin_net"], lsp, eff_spread_sig)
        p_sp_c = margin_to_win_prob(base["margin_pyth"], lsp, base["sigma_margin_c"])
        p_sp_d = margin_to_win_prob(margin_d, lsp, eff_spread_sig)
        cons_sp, _ = compute_vote_consensus((p_sp_a, p_sp_b, p_sp_c))
    else:
        p_sp_a = p_sp_b = p_sp_c = p_sp_d = None
        cons_sp = 2

    line_tot = item.get("line_totals")
    if line_tot is not None:
        ltot = float(line_tot)
        p_tot_a = total_to_over_prob(base["total_season"], ltot, eff_total_sig)
        p_tot_b = total_to_over_prob(base["total_pace"], ltot, eff_total_sig)
        p_tot_c = total_to_over_prob(base["total_last15"], ltot, base["sigma_total_c"])
        p_tot_d = total_to_over_prob(total_d, ltot, eff_total_sig)
        cons_tot, _ = compute_vote_consensus((p_tot_a, p_tot_b, p_tot_c))
    else:
        p_tot_a = p_tot_b = p_tot_c = p_tot_d = None
        cons_tot = 2

    # Market baseline probabilities strictly from Sporttery de-vig (zero external paid API)
    p_mkt_h2h = _devig_sporttery_pair(item.get("ml_home"), item.get("ml_away"))
    p_mkt_sp = _devig_sporttery_pair(item.get("hdc_home"), item.get("hdc_away"))
    p_mkt_tot = _devig_sporttery_pair(item.get("hilo_over"), item.get("hilo_under"))

    summary_zh = _build_euroleague_summary_zh(
        home_team=item["home_team"],
        away_team=item["away_team"],
        p_h2h_d=p_h2h_d,
        consensus_h2h=cons_h2h,
        margin_d=margin_d,
        total_d=total_d,
        dw_home=base["b2b_home"],
        dw_away=base["b2b_away"],
        rt_away=base["road_trip_away"],
        is_neutral=is_neutral,
        p_mkt_h2h=p_mkt_h2h,
    )

    return {
        **item,
        "sale_date_bj": sale_date_bj,
        "p_mkt_h2h": p_mkt_h2h,
        "p_mkt_spreads": p_mkt_sp,
        "p_mkt_totals": p_mkt_tot,
        "p_h2h_A": base["p_elo"],
        "p_h2h_B": base["p_net"],
        "p_h2h_C": base["p_pyth"],
        "p_h2h_D": p_h2h_d,
        "consensus_h2h": cons_h2h,
        "margin_A": base["margin_elo"],
        "margin_B": base["margin_net"],
        "margin_C": base["margin_pyth"],
        "margin_D": margin_d,
        "p_spreads_A": p_sp_a,
        "p_spreads_B": p_sp_b,
        "p_spreads_C": p_sp_c,
        "p_spreads_D": p_sp_d,
        "consensus_spreads": cons_sp,
        "total_A": base["total_season"],
        "total_B": base["total_pace"],
        "total_C": base["total_last15"],
        "total_D": total_d,
        "p_totals_A": p_tot_a,
        "p_totals_B": p_tot_b,
        "p_totals_C": p_tot_c,
        "p_totals_D": p_tot_d,
        "consensus_totals": cons_tot,
        "double_week_home": base["b2b_home"],
        "double_week_away": base["b2b_away"],
        "road_trip_away": base["road_trip_away"],
        "is_neutral_venue": int(is_neutral),
        "summary_zh": summary_zh,
    }


# =============================================================================
# 5. Upsert with 22:00 BJ Freeze Lock + Ledger Generation
# =============================================================================


def upsert_euroleague_predictions_with_2200_lock(
    conn: sqlite3.Connection,
    preds: list[dict[str, Any]],
    *,
    now_bj: datetime,
    sale_date_bj: str,
) -> dict[str, int]:
    """
    Upsert daily EuroLeague predictions & simulated ledger with strict 22:00 BJ freeze lock:
    - Before 22:00 BJ on `sale_date_bj`: marks `is_pre_2200_bj=1, frozen_pre_2200=1` and allows refresh.
    - At or after 22:00 BJ: NEVER overwrites an already-frozen (`frozen_pre_2200=1`) row.
    """
    now_bj_str = now_bj.strftime("%Y-%m-%d %H:%M:%S")
    is_pre_2200 = int(now_bj.strftime("%Y-%m-%d") == sale_date_bj and now_bj.hour < 22)
    inserted = 0
    updated = 0
    skipped_frozen = 0
    ledger_written = 0

    for p in preds:
        existing = conn.execute(
            "SELECT pred_id, frozen_pre_2200, status FROM euroleague_daily_predictions WHERE sale_date_bj=? AND match_key=?",
            (sale_date_bj, p["match_key"]),
        ).fetchone()

        if existing is not None:
            if existing[2] == "SETTLED":
                skipped_frozen += 1
                continue
            if int(existing[1]) == 1 and not is_pre_2200:
                skipped_frozen += 1
                continue
            conn.execute(
                """
                UPDATE euroleague_daily_predictions
                SET match_id=?, tipoff_utc=?, odds_source=?, single_allowed=?, mnl_single=?, hdc_single=?, hilo_single=?,
                    predicted_at_bj=?, is_pre_2200_bj=?, frozen_pre_2200=?,
                    ml_home=?, ml_away=?, p_mkt_h2h=?,
                    line_spreads=?, hdc_home=?, hdc_away=?, p_mkt_spreads=?,
                    line_totals=?, hilo_over=?, hilo_under=?, p_mkt_totals=?,
                    p_h2h_A=?, p_h2h_B=?, p_h2h_C=?, p_h2h_D=?, consensus_h2h=?,
                    margin_A=?, margin_B=?, margin_C=?, margin_D=?,
                    p_spreads_A=?, p_spreads_B=?, p_spreads_C=?, p_spreads_D=?, consensus_spreads=?,
                    total_A=?, total_B=?, total_C=?, total_D=?,
                    p_totals_A=?, p_totals_B=?, p_totals_C=?, p_totals_D=?, consensus_totals=?,
                    double_week_home=?, double_week_away=?, road_trip_away=?, is_neutral_venue=?, summary_zh=?
                WHERE pred_id=?
                """,
                (
                    p.get("match_id"), p.get("tipoff_utc"), p["odds_source"],
                    p["single_allowed"], p["mnl_single"], p["hdc_single"], p["hilo_single"],
                    now_bj_str, is_pre_2200, is_pre_2200,
                    p.get("ml_home"), p.get("ml_away"), p.get("p_mkt_h2h"),
                    p.get("line_spreads"), p.get("hdc_home"), p.get("hdc_away"), p.get("p_mkt_spreads"),
                    p.get("line_totals"), p.get("hilo_over"), p.get("hilo_under"), p.get("p_mkt_totals"),
                    p["p_h2h_A"], p["p_h2h_B"], p["p_h2h_C"], p["p_h2h_D"], p["consensus_h2h"],
                    p["margin_A"], p["margin_B"], p["margin_C"], p["margin_D"],
                    p["p_spreads_A"], p["p_spreads_B"], p["p_spreads_C"], p["p_spreads_D"], p["consensus_spreads"],
                    p["total_A"], p["total_B"], p["total_C"], p["total_D"],
                    p["p_totals_A"], p["p_totals_B"], p["p_totals_C"], p["p_totals_D"], p["consensus_totals"],
                    p["double_week_home"], p["double_week_away"], p["road_trip_away"], p["is_neutral_venue"],
                    p["summary_zh"], int(existing[0]),
                ),
            )
            updated += 1
        else:
            conn.execute(
                """
                INSERT INTO euroleague_daily_predictions (
                    sale_date_bj, match_key, match_id, tipoff_utc, home_team, away_team, odds_source,
                    single_allowed, mnl_single, hdc_single, hilo_single,
                    predicted_at_bj, is_pre_2200_bj, frozen_pre_2200,
                    ml_home, ml_away, p_mkt_h2h,
                    line_spreads, hdc_home, hdc_away, p_mkt_spreads,
                    line_totals, hilo_over, hilo_under, p_mkt_totals,
                    p_h2h_A, p_h2h_B, p_h2h_C, p_h2h_D, consensus_h2h,
                    margin_A, margin_B, margin_C, margin_D,
                    p_spreads_A, p_spreads_B, p_spreads_C, p_spreads_D, consensus_spreads,
                    total_A, total_B, total_C, total_D,
                    p_totals_A, p_totals_B, p_totals_C, p_totals_D, consensus_totals,
                    double_week_home, double_week_away, road_trip_away, is_neutral_venue, summary_zh
                ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                """,
                (
                    sale_date_bj, p["match_key"], p.get("match_id"), p.get("tipoff_utc"),
                    p["home_team"], p["away_team"], p["odds_source"],
                    p["single_allowed"], p["mnl_single"], p["hdc_single"], p["hilo_single"],
                    now_bj_str, is_pre_2200, is_pre_2200,
                    p.get("ml_home"), p.get("ml_away"), p.get("p_mkt_h2h"),
                    p.get("line_spreads"), p.get("hdc_home"), p.get("hdc_away"), p.get("p_mkt_spreads"),
                    p.get("line_totals"), p.get("hilo_over"), p.get("hilo_under"), p.get("p_mkt_totals"),
                    p["p_h2h_A"], p["p_h2h_B"], p["p_h2h_C"], p["p_h2h_D"], p["consensus_h2h"],
                    p["margin_A"], p["margin_B"], p["margin_C"], p["margin_D"],
                    p["p_spreads_A"], p["p_spreads_B"], p["p_spreads_C"], p["p_spreads_D"], p["consensus_spreads"],
                    p["total_A"], p["total_B"], p["total_C"], p["total_D"],
                    p["p_totals_A"], p["p_totals_B"], p["p_totals_C"], p["p_totals_D"], p["consensus_totals"],
                    p["double_week_home"], p["double_week_away"], p["road_trip_away"], p["is_neutral_venue"],
                    p["summary_zh"],
                ),
            )
            inserted += 1

        # Build simulated ledger rows for H2H (always) + Spreads/Totals (when lines exist)
        mkt_specs: list[tuple[str, float, int, float | None, float | None, float | None, float | None]] = [
            ("h2h", p["p_h2h_D"], p["consensus_h2h"], None, p.get("ml_home"), p.get("ml_away"), p["margin_D"]),
        ]
        if p.get("line_spreads") is not None and p["p_spreads_D"] is not None:
            mkt_specs.append(
                ("spreads", p["p_spreads_D"], p["consensus_spreads"], float(p["line_spreads"]), p.get("hdc_home"), p.get("hdc_away"), p["margin_D"])
            )
        if p.get("line_totals") is not None and p["p_totals_D"] is not None:
            mkt_specs.append(
                ("totals", p["p_totals_D"], p["consensus_totals"], float(p["line_totals"]), p.get("hilo_over"), p.get("hilo_under"), p["total_D"])
            )

        for mkt, p_d, cons, lv, o1, o2, exp_val in mkt_specs:
            if mkt in ("h2h", "spreads"):
                side = "home" if p_d >= 0.5 else "away"
                raw_o = o1 if side == "home" else o2
                side_p = p_d if side == "home" else (1.0 - p_d)
            else:
                side = "over" if p_d >= 0.5 else "under"
                raw_o = o1 if side == "over" else o2
                side_p = p_d if side == "over" else (1.0 - p_d)
            eff_odds = float(raw_o) if (raw_o is not None and float(raw_o) > 1.0) else DEFAULT_NOMINAL_ODDS

            strategies = ["MODEL_D_MAIN"]
            if int(cons) == 3:
                strategies.append("CONSENSUS_3OF3")

            for strat in strategies:
                conn.execute(
                    """
                    INSERT INTO euroleague_daily_ledger (
                        sale_date_bj, match_key, match_id, tipoff_utc, home_team, away_team,
                        strategy, market_type, side, line_value, odds, odds_source,
                        consensus_count, model_d_prob, model_d_expected, stake_amt,
                        is_pre_2200_bj, recorded_at_bj
                    ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                    ON CONFLICT(sale_date_bj, match_key, strategy, market_type) DO UPDATE SET
                        side=excluded.side, line_value=excluded.line_value, odds=excluded.odds,
                        odds_source=excluded.odds_source, consensus_count=excluded.consensus_count,
                        model_d_prob=excluded.model_d_prob, model_d_expected=excluded.model_d_expected,
                        is_pre_2200_bj=excluded.is_pre_2200_bj, recorded_at_bj=excluded.recorded_at_bj
                    WHERE euroleague_daily_ledger.status = 'PENDING'
                    """,
                    (
                        sale_date_bj, p["match_key"], p.get("match_id"), p.get("tipoff_utc"),
                        p["home_team"], p["away_team"], strat, mkt, side, lv, eff_odds, p["odds_source"],
                        int(cons), round(side_p, 5), round(float(exp_val), 2) if exp_val is not None else None,
                        float(FLAT_STAKE), is_pre_2200, now_bj_str,
                    ),
                )
                ledger_written += 1

    conn.commit()
    return {
        "inserted": inserted,
        "updated": updated,
        "skipped_frozen": skipped_frozen,
        "ledger_written": ledger_written,
    }


# =============================================================================
# 6. Auto Settlement via Free Official EuroLeague API + Cumulative Summary
# =============================================================================


def export_euroleague_daily_summary(
    conn: sqlite3.Connection,
    *,
    output_dir: Path = OUTPUT_DIR,
) -> dict[str, Any]:
    """Compute cumulative EuroLeague accuracy leaderboard (A/B/C/D) & independent 10,000 bankroll PnL."""
    output_dir.mkdir(parents=True, exist_ok=True)
    df_pred = pd.read_sql_query(
        "SELECT * FROM euroleague_daily_predictions ORDER BY sale_date_bj ASC, pred_id ASC",
        conn,
    )
    df_led = pd.read_sql_query(
        "SELECT * FROM euroleague_daily_ledger ORDER BY sale_date_bj ASC, bet_id ASC",
        conn,
    )
    settled = df_pred[df_pred["status"] == "SETTLED"].copy()
    leaderboard: dict[str, Any] = {}
    consensus_stats: dict[str, Any] = {}

    for mkt in ("h2h", "spreads", "totals"):
        mkt_board: dict[str, Any] = {}
        c3_total = 0
        c3_correct = 0
        for mkey in ("A", "B", "C", "D"):
            correct = 0
            total = 0
            push_cnt = 0
            for r in settled.itertuples(index=False):
                p_val = getattr(r, f"p_{mkt}_{mkey}")
                if p_val is None or pd.isna(p_val):
                    continue
                lv = None if mkt == "h2h" else getattr(r, f"line_{mkt}")
                if mkt != "h2h" and (lv is None or pd.isna(lv)):
                    continue
                side = (
                    ("home" if float(p_val) >= 0.5 else "away")
                    if mkt in ("h2h", "spreads")
                    else ("over" if float(p_val) >= 0.5 else "under")
                )
                st = settle_bet_status(mkt, side, None if lv is None else float(lv), int(r.home_score), int(r.away_score))
                if st == "PUSH":
                    push_cnt += 1
                    continue
                total += 1
                if st == "WON":
                    correct += 1
                if mkey == "D" and int(getattr(r, f"consensus_{mkt}")) == 3:
                    c3_total += 1
                    if st == "WON":
                        c3_correct += 1
            mkt_board[mkey] = {
                "n_non_push": total,
                "n_correct": correct,
                "n_push": push_cnt,
                "accuracy": round(correct / total, 4) if total > 0 else None,
            }
        leaderboard[mkt] = mkt_board
        consensus_stats[mkt] = {
            "n_unanimous_3of3": c3_total,
            "n_correct_3of3": c3_correct,
            "hit_rate_3of3": round(c3_correct / c3_total, 4) if c3_total > 0 else None,
        }

    led_summary: dict[str, Any] = {}
    for strat in ("CONSENSUS_3OF3", "MODEL_D_MAIN"):
        sub = df_led[(df_led["strategy"] == strat) & (df_led["status"].isin(["WON", "LOST", "PUSH"]))]
        if sub.empty:
            led_summary[strat] = {
                "n_bets": 0, "won": 0, "lost": 0, "push": 0,
                "hit_rate_ex_push": None, "total_pnl": 0.0,
                "flat_roi": 0.0, "final_bankroll": float(INITIAL_BANKROLL),
            }
            continue
        won = int((sub["status"] == "WON").sum())
        lost = int((sub["status"] == "LOST").sum())
        push = int((sub["status"] == "PUSH").sum())
        tot_pnl = float(sub["pnl_amt"].sum())
        tot_stake = float(sub["stake_amt"].sum())
        led_summary[strat] = {
            "n_bets": int(len(sub)),
            "won": won,
            "lost": lost,
            "push": push,
            "hit_rate_ex_push": round(won / max(won + lost, 1), 4),
            "total_pnl": round(tot_pnl, 2),
            "flat_roi": round(tot_pnl / max(tot_stake, 1.0), 5),
            "final_bankroll": round(float(INITIAL_BANKROLL) + tot_pnl, 2),
        }

    summary = {
        "league": "EUROLEAGUE",
        "updated_at_bj": _now_bj().strftime("%Y-%m-%d %H:%M:%S"),
        "total_live_predictions": int(len(df_pred)),
        "settled_live_predictions": int(len(settled)),
        "pending_live_predictions": int((df_pred["status"] == "PENDING").sum()),
        "leaderboard": leaderboard,
        "consensus_3of3_stats": consensus_stats,
        "live_ledger_summary": led_summary,
    }
    (output_dir / "euroleague_daily_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return summary


def settle_euroleague_daily_sandbox(
    *,
    sandbox_db_path: Path = SANDBOX_DB_PATH,
    output_dir: Path = OUTPUT_DIR,
    games_df: pd.DataFrame | None = None,
    cache_dir: Path = DEFAULT_CACHE_DIR,
    force_refresh_current: bool = True,
) -> dict[str, Any]:
    """
    Settle PENDING rows in `euroleague_daily_predictions` and `euroleague_daily_ledger`
    using free official EuroLeague final scores. Strictly isolated from NBA tables.
    """
    conn = init_euroleague_live_tables(sandbox_db_path)
    try:
        pending_preds = conn.execute(
            """
            SELECT pred_id, sale_date_bj, match_key, match_id, tipoff_utc, home_team, away_team
            FROM euroleague_daily_predictions
            WHERE status = 'PENDING'
            ORDER BY sale_date_bj ASC, pred_id ASC
            """
        ).fetchall()

        score_by_id: dict[str, tuple[int, int]] = {}
        score_by_pair_date: dict[tuple[str, str, str], tuple[int, int]] = {}

        if pending_preds:
            src_df = (
                games_df
                if games_df is not None
                else load_euroleague_games_df(
                    season_codes=[infer_euroleague_season_code()],
                    cache_dir=cache_dir,
                    force_refresh_current=force_refresh_current,
                )
            )
            if not src_df.empty:
                played_df = src_df[src_df["played"] & src_df["home_score"].notna() & src_df["away_score"].notna()]
                for r in played_df.itertuples(index=False):
                    sc = (int(r.home_score), int(r.away_score))
                    hc, ac = str(r.home_team), str(r.away_team)
                    score_by_id[str(r.match_id)] = sc
                    try:
                        bj_d = r.tipoff_ts.tz_convert(BJ_TZ).strftime("%Y-%m-%d")
                        prev_d = (r.tipoff_ts.tz_convert(BJ_TZ) - timedelta(days=1)).strftime("%Y-%m-%d")
                        score_by_pair_date[(bj_d, hc, ac)] = sc
                        score_by_pair_date[(prev_d, hc, ac)] = sc
                    except Exception:
                        pass

        settled_preds = 0
        settled_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        settled_scores_by_key: dict[tuple[str, str], tuple[int, int]] = {}

        for pred_id, sdate, mk, mid, tip, h, a in pending_preds:
            hc, ac = normalize_euroleague_team(str(h)), normalize_euroleague_team(str(a))
            sc = None
            if mid and str(mid) in score_by_id:
                sc = score_by_id[str(mid)]
            elif (sdate, hc, ac) in score_by_pair_date:
                sc = score_by_pair_date[(sdate, hc, ac)]
            if sc is None:
                continue
            conn.execute(
                """
                UPDATE euroleague_daily_predictions
                SET status = 'SETTLED', home_score = ?, away_score = ?, settled_utc = ?
                WHERE pred_id = ?
                """,
                (sc[0], sc[1], settled_utc, int(pred_id)),
            )
            settled_scores_by_key[(sdate, mk)] = sc
            settled_preds += 1

        all_led = conn.execute(
            """
            SELECT bet_id, sale_date_bj, match_key, strategy, market_type, side,
                   line_value, odds, stake_amt, status
            FROM euroleague_daily_ledger
            ORDER BY sale_date_bj ASC, bet_id ASC
            """
        ).fetchall()

        bankrolls = {"CONSENSUS_3OF3": float(INITIAL_BANKROLL), "MODEL_D_MAIN": float(INITIAL_BANKROLL)}
        settled_bets = 0
        for bet_id, sdate, mk, strat, mkt, side, lv, odds, stake, status in all_led:
            sc = settled_scores_by_key.get((sdate, mk))
            if status == "PENDING" and sc is not None:
                st = settle_bet_status(mkt, side, lv, sc[0], sc[1])
                pnl = 0.0 if st == "PUSH" else (float(stake) * (float(odds) - 1.0) if st == "WON" else -float(stake))
                bankrolls[strat] = bankrolls.get(strat, float(INITIAL_BANKROLL)) + pnl
                conn.execute(
                    """
                    UPDATE euroleague_daily_ledger
                    SET status = ?, pnl_amt = ?, bankroll_after = ?, home_score = ?, away_score = ?
                    WHERE bet_id = ?
                    """,
                    (st, round(pnl, 2), round(bankrolls[strat], 2), sc[0], sc[1], int(bet_id)),
                )
                settled_bets += 1
            elif status in ("WON", "LOST", "PUSH"):
                pnl = 0.0 if status == "PUSH" else (float(stake) * (float(odds) - 1.0) if status == "WON" else -float(stake))
                bankrolls[strat] = bankrolls.get(strat, float(INITIAL_BANKROLL)) + pnl

        conn.commit()
        summary = export_euroleague_daily_summary(conn, output_dir=output_dir)
        summary["newly_settled_predictions"] = settled_preds
        summary["newly_settled_bets"] = settled_bets
        return summary
    finally:
        conn.close()


# =============================================================================
# 7. End-to-End EuroLeague Daily Pipeline Entrypoint
# =============================================================================


def run_euroleague_daily_pipeline(
    *,
    sale_date_bj: str | None = None,
    now_bj: datetime | None = None,
    sandbox_db_path: Path = SANDBOX_DB_PATH,
    output_dir: Path = OUTPUT_DIR,
    games_df: pd.DataFrame | None = None,
    sporttery_payload: dict[str, Any] | list[dict[str, Any]] | None = None,
    use_sporttery_network: bool = True,
    cache_dir: Path = DEFAULT_CACHE_DIR,
) -> dict[str, Any]:
    """
    One-click daily EuroLeague workflow:
      1. Load free official EuroLeague games (prev 2 seasons + current season).
      2. Settle any finished previous-day EuroLeague predictions.
      3. Warm up 40-min Models A/B/C/D strictly on games finished before target day (zero leakage).
      4. Resolve today's EuroLeague slate (Sporttery -> free official schedule fallback).
      5. Predict & upsert with 22:00 BJ freeze lock into isolated EuroLeague sandbox tables.
    """
    cur_bj = now_bj if now_bj is not None else _now_bj()
    if cur_bj.tzinfo is None:
        cur_bj = cur_bj.replace(tzinfo=BJ_TZ)
    sdate = sale_date_bj or cur_bj.strftime("%Y-%m-%d")
    now_utc = cur_bj.astimezone(timezone.utc)

    all_games = (
        games_df
        if games_df is not None
        else load_euroleague_games_df(
            season_codes=default_warmup_season_codes(now_utc),
            cache_dir=cache_dir,
            force_refresh_current=True,
        )
    )

    settle_summary = settle_euroleague_daily_sandbox(
        sandbox_db_path=sandbox_db_path,
        output_dir=output_dir,
        games_df=all_games,
        cache_dir=cache_dir,
        force_refresh_current=False,
    )

    # Zero-leakage historical warmup strictly earlier than target day (game_date < target_date)
    cutoff_utc = pd.Timestamp(
        datetime.strptime(sdate, "%Y-%m-%d").replace(tzinfo=BJ_TZ).astimezone(timezone.utc)
    )
    if not all_games.empty:
        hist_df = all_games[
            all_games["played"]
            & all_games["home_score"].notna()
            & all_games["away_score"].notna()
            & (all_games["tipoff_ts"] < cutoff_utc)
        ].copy()
    else:
        hist_df = pd.DataFrame()

    engine, models_d = train_euroleague_warmup_models(hist_df)

    slate, source_note = resolve_euroleague_daily_slate(
        sale_date_bj=sdate,
        now_utc=now_utc,
        games_df=all_games,
        sporttery_payload=sporttery_payload,
        use_sporttery_network=use_sporttery_network,
    )

    preds = [_predict_single_euroleague_match(engine, models_d, item, sdate) for item in slate]
    conn = init_euroleague_live_tables(sandbox_db_path)
    try:
        upsert_stats = upsert_euroleague_predictions_with_2200_lock(
            conn, preds, now_bj=cur_bj, sale_date_bj=sdate
        )
        final_summary = export_euroleague_daily_summary(conn, output_dir=output_dir)
    finally:
        conn.close()

    return {
        "league": "EUROLEAGUE",
        "sale_date_bj": sdate,
        "run_at_bj": cur_bj.strftime("%Y-%m-%d %H:%M:%S"),
        "is_pre_2200_bj": bool(cur_bj.strftime("%Y-%m-%d") == sdate and cur_bj.hour < 22),
        "warmup_finished_games": int(len(hist_df)),
        "slate_count": len(preds),
        "slate_source": source_note,
        "upsert_stats": upsert_stats,
        "newly_settled_predictions": settle_summary.get("newly_settled_predictions", 0),
        "newly_settled_bets": settle_summary.get("newly_settled_bets", 0),
        "cumulative_summary": final_summary,
    }
