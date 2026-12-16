"""
experiments/simple_ensemble_predictor/daily_live_runner.py

Zero-extra-quota Daily Live Cross-Prediction (aligned to China 22:00 BJ cutoff)
+ Next-Day Auto Settlement & Cumulative Review for the isolated Entertainment Sandbox.

Hard Red-Line Compliance:
- NEVER writes to `data/nba_odds_market.db` or any production table (`paper_ledger`,
  `clv_settlements`, `shadow_st_proxy_ledger`, `shadow_sporttery_ledger`).
- Reads historical & production DBs strictly via SQLite `mode=ro`.
- Writes ONLY to `experiments/simple_ensemble_predictor/outputs/entertainment_sandbox.db`
  (`live_daily_predictions` & `live_daily_ledger`) and JSON/Markdown summaries in `outputs/`.
- Zero new The Odds API or OddsPapi paid calls.
"""
from __future__ import annotations

import argparse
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
import requests
from sklearn.linear_model import LogisticRegression, Ridge

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from experiments.simple_ensemble_predictor.entertainment_pipeline import (
    FLAT_STAKE,
    HIST_H2H_DB,
    INITIAL_BANKROLL,
    OUTPUT_DIR,
    PROD_DB_READONLY,
    SANDBOX_DB_PATH,
    generate_plain_zh_summary,
    settle_bet_status,
)
from experiments.simple_ensemble_predictor.models_abc import (
    SPREAD_SIGMA_DEFAULT,
    TOTAL_SIGMA_DEFAULT,
    RollingFundamentalEngine,
    compute_vote_consensus,
    margin_to_win_prob,
    total_to_over_prob,
)
from src.input.nba_schedule_sync import infer_nba_season, normalize_nba_team, to_chinese_team_name
from src.input.sporttery_client import fetch_sporttery_nba_matches

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("daily_live_runner")

BJ_TZ = timezone(timedelta(hours=8))
DEFAULT_NOMINAL_ODDS = 1.90


def _prob_to_logit(p: float) -> float:
    pc = float(np.clip(p, 1e-6, 1.0 - 1e-6))
    return float(math.log(pc / (1.0 - pc)))


def _now_bj() -> datetime:
    return datetime.now(BJ_TZ)


# =============================================================================
# 1. Isolated Live Sandbox Schema (`live_daily_predictions` & `live_daily_ledger`)
# =============================================================================


def init_live_daily_tables(db_path: Path = SANDBOX_DB_PATH) -> sqlite3.Connection:
    """Create/open sandbox-only live daily tables inside `entertainment_sandbox.db`."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS live_daily_predictions (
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
            line_spreads REAL,
            hdc_home REAL,
            hdc_away REAL,
            line_totals REAL,
            hilo_over REAL,
            hilo_under REAL,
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
            b2b_home REAL DEFAULT 0.0,
            b2b_away REAL DEFAULT 0.0,
            three_in_4_home REAL DEFAULT 0.0,
            three_in_4_away REAL DEFAULT 0.0,
            road_trip_away REAL DEFAULT 0.0,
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
        CREATE TABLE IF NOT EXISTS live_daily_ledger (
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
# 2. Zero-Leakage Historical Warmup (Merge Hist DB + Prod DB Read-Only)
# =============================================================================


def load_merged_finished_games_readonly(
    *,
    before_utc: pd.Timestamp,
    hist_db: Path = HIST_H2H_DB,
    prod_db: Path = PROD_DB_READONLY,
) -> pd.DataFrame:
    """
    Merge all finished NBA games strictly earlier than `before_utc` from read-only
    historical DB and production DB. Deduplicates by (utc_date, home_team, away_team).
    """
    frames: list[pd.DataFrame] = []
    for src_prio, db_p in ((1, hist_db), (2, prod_db)):
        if db_p is None or not db_p.exists():
            continue
        conn = sqlite3.connect(f"file:{db_p.as_posix()}?mode=ro", uri=True)
        try:
            tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
            if "matches" not in tables:
                continue
            df = pd.read_sql_query(
                """
                SELECT match_id, tipoff_utc, home_team, away_team, home_score, away_score
                FROM matches
                WHERE home_score IS NOT NULL AND away_score IS NOT NULL
                """,
                conn,
            )
            if not df.empty:
                df["src_prio"] = src_prio
                frames.append(df)
        finally:
            conn.close()

    if not frames:
        return pd.DataFrame(columns=["match_id", "tipoff_utc", "tipoff_ts", "home_team", "away_team", "home_score", "away_score", "season"])

    merged = pd.concat(frames, ignore_index=True)
    merged["home_team"] = merged["home_team"].apply(normalize_nba_team)
    merged["away_team"] = merged["away_team"].apply(normalize_nba_team)
    merged["tipoff_ts"] = pd.to_datetime(merged["tipoff_utc"], utc=True, errors="coerce")
    merged = merged[merged["tipoff_ts"].notna() & (merged["tipoff_ts"] < before_utc)].copy()
    if merged.empty:
        return merged

    merged["utc_date"] = merged["tipoff_ts"].dt.strftime("%Y-%m-%d")
    merged = merged.sort_values(["src_prio", "tipoff_ts"]).drop_duplicates(
        subset=["utc_date", "home_team", "away_team"], keep="last"
    )
    merged = merged.sort_values(["tipoff_ts", "match_id"], kind="mergesort").reset_index(drop=True)
    merged["season"] = merged["tipoff_ts"].apply(lambda t: infer_nba_season(t.to_pydatetime()))
    return merged


def train_warmup_models(
    finished_df: pd.DataFrame,
) -> tuple[RollingFundamentalEngine, dict[str, Any]]:
    """
    Roll Models A/B/C strictly chronologically across all finished games and fit
    regularized Model D (Logistic for H2H, Ridge for Spreads margin & Totals total).
    """
    engine = RollingFundamentalEngine()
    hist_rows: list[dict[str, Any]] = []

    for r in finished_df.itertuples(index=False):
        pred = engine.predict_pregame(
            home_team=str(r.home_team),
            away_team=str(r.away_team),
            tip_ts=r.tipoff_ts,
            season=str(r.season),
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
    # Skip first 30 cold-start games when fitting Model D if enough history exists
    if len(hist_rows) >= 50:
        hdf = pd.DataFrame(hist_rows[30:])
        y_h2h = hdf["home_win"].to_numpy(dtype=int)
        if len(np.unique(y_h2h)) >= 2:
            X_h2h = np.column_stack([
                [_prob_to_logit(p) for p in hdf["p_elo"]],
                [_prob_to_logit(p) for p in hdf["p_net"]],
                [_prob_to_logit(p) for p in hdf["p_pyth"]],
            ])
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
# 3. Slate & Odds Loader (Sporttery -> shadow_sporttery -> Local DB Fallback)
# =============================================================================


def _load_local_db_upcoming_slate(
    sale_date_bj: str,
    now_utc: datetime,
    prod_db: Path = PROD_DB_READONLY,
) -> list[dict[str, Any]]:
    """Fallback: read upcoming NBA matches & latest main lines strictly read-only from prod DB."""
    if prod_db is None or not prod_db.exists():
        return []
    conn = sqlite3.connect(f"file:{prod_db.as_posix()}?mode=ro", uri=True)
    try:
        tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
        if "matches" not in tables:
            return []

        # 1. Check shadow_sporttery_ledger for any manually logged Sporttery odds on sale_date_bj
        st_manual_map: dict[tuple[str, str], dict[str, Any]] = {}
        if "shadow_sporttery_ledger" in tables:
            try:
                rows_st = conn.execute(
                    """
                    SELECT legs_json, ticket_type
                    FROM shadow_sporttery_ledger
                    WHERE sale_date_bj = ? AND ticket_type != 'MIRROR_BEST_2X1'
                    """,
                    (sale_date_bj,),
                ).fetchall()
                for legs_raw, _ in rows_st:
                    try:
                        legs = json.loads(legs_raw) if legs_raw else []
                    except Exception:
                        legs = []
                    for lg in legs:
                        h = normalize_nba_team(str(lg.get("home_team", "")))
                        a = normalize_nba_team(str(lg.get("away_team", "")))
                        if not h or not a:
                            continue
                        mkt = str(lg.get("market_type", ""))
                        lv = lg.get("line_value")
                        s_all = bool(lg.get("single_allowed", False))
                        rec = st_manual_map.setdefault((h, a), {"odds_source": "shadow_sporttery", "single_allowed": False})
                        rec["single_allowed"] = bool(rec["single_allowed"] or s_all)
                        if mkt == "spreads" and lv is not None:
                            rec["line_spreads"] = float(lv)
                            rec["hdc_single"] = bool(s_all)
                        elif mkt == "totals" and lv is not None:
                            rec["line_totals"] = float(lv)
                            rec["hilo_single"] = bool(s_all)
            except sqlite3.OperationalError:
                pass

        # 2. Query upcoming unsettled matches in the next 36 hours (covers Beijing 22:00 -> next morning NBA)
        lo_iso = (now_utc - timedelta(hours=2)).strftime("%Y-%m-%dT%H:%M:%SZ")
        hi_iso = (now_utc + timedelta(hours=36)).strftime("%Y-%m-%dT%H:%M:%SZ")
        m_df = pd.read_sql_query(
            """
            SELECT match_id, tipoff_utc, home_team, away_team
            FROM matches
            WHERE home_win IS NULL AND tipoff_utc >= ? AND tipoff_utc <= ?
            ORDER BY tipoff_utc ASC
            """,
            conn,
            params=(lo_iso, hi_iso),
        )
        if m_df.empty:
            return []

        has_snaps = "odds_snapshots" in tables
        slate: list[dict[str, Any]] = []
        for r in m_df.itertuples(index=False):
            h = normalize_nba_team(str(r.home_team))
            a = normalize_nba_team(str(r.away_team))
            item: dict[str, Any] = {
                "match_id": str(r.match_id),
                "tipoff_utc": str(r.tipoff_utc),
                "home_team": h,
                "away_team": a,
                "odds_source": "model_only",
                "single_allowed": False,
                "mnl_single": False,
                "hdc_single": False,
                "hilo_single": False,
                "ml_home": None,
                "ml_away": None,
                "line_spreads": None,
                "hdc_home": None,
                "hdc_away": None,
                "line_totals": None,
                "hilo_over": None,
                "hilo_under": None,
            }

            if (h, a) in st_manual_map:
                item.update(st_manual_map[(h, a)])

            if has_snaps:
                snaps = pd.read_sql_query(
                    """
                    SELECT market_type, line_value, odds_home, odds_away, bookmaker
                    FROM odds_snapshots
                    WHERE match_id = ? AND is_suspended = 0
                    ORDER BY CASE WHEN bookmaker = 'pinnacle' THEN 0 ELSE 1 END, captured_utc DESC
                    """,
                    conn,
                    params=(str(r.match_id),),
                )
                if not snaps.empty:
                    if item["odds_source"] == "model_only":
                        item["odds_source"] = "local_db_fallback"
                    for mkt in ("h2h", "spreads", "totals"):
                        sub = snaps[snaps["market_type"] == mkt]
                        if sub.empty:
                            continue
                        top = sub.iloc[0]
                        if mkt == "h2h" and item["ml_home"] is None:
                            item["ml_home"] = float(top["odds_home"])
                            item["ml_away"] = float(top["odds_away"])
                        elif mkt == "spreads" and item["line_spreads"] is None and pd.notna(top["line_value"]):
                            item["line_spreads"] = float(top["line_value"])
                            item["hdc_home"] = float(top["odds_home"])
                            item["hdc_away"] = float(top["odds_away"])
                        elif mkt == "totals" and item["line_totals"] is None and pd.notna(top["line_value"]):
                            item["line_totals"] = float(top["line_value"])
                            item["hilo_over"] = float(top["odds_home"])
                            item["hilo_under"] = float(top["odds_away"])

            slate.append(item)
        return slate
    finally:
        conn.close()


def resolve_daily_slate(
    *,
    sale_date_bj: str,
    now_utc: datetime,
    prod_db: Path = PROD_DB_READONLY,
    sporttery_payload: dict[str, Any] | None = None,
    use_sporttery_network: bool = True,
) -> tuple[list[dict[str, Any]], str]:
    """
    Resolve today's NBA slate aligned to China 22:00 BJ cutoff:
      1. Try Sporttery live API (or injected payload).
      2. Gracefully degrade to local DB (`shadow_sporttery_ledger` / `matches` + `odds_snapshots`).
      3. Never crash on Sporttery HTTP 567 / timeout / empty slate.
    """
    local_slate = _load_local_db_upcoming_slate(sale_date_bj, now_utc, prod_db=prod_db)
    local_by_pair = {(m["home_team"], m["away_team"]): m for m in local_slate}

    sp_res = sporttery_payload
    if sp_res is None and use_sporttery_network:
        try:
            sp_res = fetch_sporttery_nba_matches(cache_ttl_seconds=300, timeout=10)
        except Exception as exc:
            logger.warning("Sporttery fetch failed gracefully: %s", exc)
            sp_res = {"status": "ERROR", "matches": []}

    if sp_res and sp_res.get("status") == "OK" and sp_res.get("matches"):
        out: list[dict[str, Any]] = []
        for sm in sp_res["matches"]:
            h = normalize_nba_team(str(sm.get("home_team", "")))
            a = normalize_nba_team(str(sm.get("away_team", "")))
            if not h or not a:
                continue
            loc = local_by_pair.get((h, a), {})
            tip_utc = loc.get("tipoff_utc") or f"{sale_date_bj}T23:59:00Z"
            out.append(
                {
                    "match_id": loc.get("match_id") or f"SP:{sale_date_bj}:{a}@{h}",
                    "tipoff_utc": tip_utc,
                    "home_team": h,
                    "away_team": a,
                    "odds_source": "sporttery_live",
                    "single_allowed": bool(sm.get("single_allowed", False)),
                    "mnl_single": bool(sm.get("mnl_single", False)),
                    "hdc_single": bool(sm.get("hdc_single", False)),
                    "hilo_single": bool(sm.get("hilo_single", False)),
                    "ml_home": sm.get("ml_home"),
                    "ml_away": sm.get("ml_away"),
                    "line_spreads": sm.get("hdc_line_home"),
                    "hdc_home": sm.get("hdc_home"),
                    "hdc_away": sm.get("hdc_away"),
                    "line_totals": sm.get("hilo_line"),
                    "hilo_over": sm.get("hilo_over"),
                    "hilo_under": sm.get("hilo_under"),
                }
            )
        if out:
            return out, "sporttery_live"

    status_note = sp_res.get("status", "SKIPPED") if sp_res else "SKIPPED"
    if local_slate:
        return local_slate, f"local_db_fallback (sporttery={status_note})"
    return [], f"empty_slate (sporttery={status_note})"


# =============================================================================
# 4. Predict & Persist Daily Slate (with 22:00 BJ Freeze Lock)
# =============================================================================


def _predict_single_match(
    engine: RollingFundamentalEngine,
    models_d: dict[str, Any],
    item: dict[str, Any],
    sale_date_bj: str,
) -> dict[str, Any]:
    tip_ts = pd.to_datetime(item["tipoff_utc"], utc=True)
    season = infer_nba_season(tip_ts.to_pydatetime())
    pred = engine.predict_pregame(
        home_team=item["home_team"],
        away_team=item["away_team"],
        tip_ts=tip_ts,
        season=season,
    )

    # Model D predictions (with graceful simple-average fallback if warmup < 50 games)
    if models_d.get("h2h") is not None:
        X_h = np.array([[_prob_to_logit(pred["p_elo"]), _prob_to_logit(pred["p_net"]), _prob_to_logit(pred["p_pyth"])]])
        p_h2h_d = float(models_d["h2h"].predict_proba(X_h)[0, 1])
    else:
        p_h2h_d = float(np.mean([pred["p_elo"], pred["p_net"], pred["p_pyth"]]))

    if models_d.get("margin") is not None:
        X_m = np.array([[pred["margin_elo"], pred["margin_net"], pred["margin_pyth"]]])
        margin_d = float(models_d["margin"].predict(X_m)[0])
    else:
        margin_d = float(np.mean([pred["margin_elo"], pred["margin_net"], pred["margin_pyth"]]))

    if models_d.get("total") is not None:
        X_t = np.array([[pred["total_season"], pred["total_pace"], pred["total_last15"]]])
        total_d = float(models_d["total"].predict(X_t)[0])
    else:
        total_d = float(np.mean([pred["total_season"], pred["total_pace"], pred["total_last15"]]))

    cons_h2h, _ = compute_vote_consensus((pred["p_elo"], pred["p_net"], pred["p_pyth"]))

    sp_line = item.get("line_spreads")
    if sp_line is not None and np.isfinite(sp_line):
        p_sp_a = margin_to_win_prob(pred["margin_elo"], sp_line, SPREAD_SIGMA_DEFAULT)
        p_sp_b = margin_to_win_prob(pred["margin_net"], sp_line, SPREAD_SIGMA_DEFAULT)
        p_sp_c = margin_to_win_prob(pred["margin_pyth"], sp_line, float(pred["sigma_margin_c"]))
        p_sp_d = margin_to_win_prob(margin_d, sp_line, SPREAD_SIGMA_DEFAULT)
        cons_sp, _ = compute_vote_consensus((p_sp_a, p_sp_b, p_sp_c))
    else:
        p_sp_a = p_sp_b = p_sp_c = p_sp_d = None
        cons_sp = 2

    tot_line = item.get("line_totals")
    if tot_line is not None and np.isfinite(tot_line):
        p_tot_a = total_to_over_prob(pred["total_season"], tot_line, TOTAL_SIGMA_DEFAULT)
        p_tot_b = total_to_over_prob(pred["total_pace"], tot_line, TOTAL_SIGMA_DEFAULT)
        p_tot_c = total_to_over_prob(pred["total_last15"], tot_line, float(pred["sigma_total_c"]))
        p_tot_d = total_to_over_prob(total_d, tot_line, TOTAL_SIGMA_DEFAULT)
        cons_tot, _ = compute_vote_consensus((p_tot_a, p_tot_b, p_tot_c))
    else:
        p_tot_a = p_tot_b = p_tot_c = p_tot_d = None
        cons_tot = 2

    rec = {
        **item,
        "sale_date_bj": sale_date_bj,
        "match_key": f"{sale_date_bj}:{item['away_team']}@{item['home_team']}",
        "p_h2h_A": round(pred["p_elo"], 5),
        "p_h2h_B": round(pred["p_net"], 5),
        "p_h2h_C": round(pred["p_pyth"], 5),
        "p_h2h_D": round(p_h2h_d, 5),
        "consensus_h2h": int(cons_h2h),
        "margin_A": round(pred["margin_elo"], 3),
        "margin_B": round(pred["margin_net"], 3),
        "margin_C": round(pred["margin_pyth"], 3),
        "margin_D": round(margin_d, 3),
        "margin_net": pred["margin_net"],
        "p_spreads_A": round(p_sp_a, 5) if p_sp_a is not None else None,
        "p_spreads_B": round(p_sp_b, 5) if p_sp_b is not None else None,
        "p_spreads_C": round(p_sp_c, 5) if p_sp_c is not None else None,
        "p_spreads_D": round(p_sp_d, 5) if p_sp_d is not None else None,
        "consensus_spreads": int(cons_sp),
        "total_A": round(pred["total_season"], 2),
        "total_B": round(pred["total_pace"], 2),
        "total_C": round(pred["total_last15"], 2),
        "total_D": round(total_d, 2),
        "p_totals_A": round(p_tot_a, 5) if p_tot_a is not None else None,
        "p_totals_B": round(p_tot_b, 5) if p_tot_b is not None else None,
        "p_totals_C": round(p_tot_c, 5) if p_tot_c is not None else None,
        "p_totals_D": round(p_tot_d, 5) if p_tot_d is not None else None,
        "consensus_totals": int(cons_tot),
        "b2b_home": float(pred["b2b_home"]),
        "b2b_away": float(pred["b2b_away"]),
        "three_in_4_home": float(pred["three_in_4_home"]),
        "three_in_4_away": float(pred["three_in_4_away"]),
        "road_trip_away": float(pred["road_trip_away"]),
    }
    rec["summary_zh"] = generate_plain_zh_summary(rec)
    return rec


def upsert_daily_predictions_with_2200_lock(
    conn: sqlite3.Connection,
    predictions: list[dict[str, Any]],
    *,
    now_bj: datetime,
    sale_date_bj: str,
) -> dict[str, int]:
    """
    Upsert daily predictions & live ledger bets with strict 22:00 BJ freeze lock:
      - Before 22:00 BJ on `sale_date_bj`: updates existing PENDING rows with latest odds/predictions.
      - At/after 22:00 BJ (or later date): FREEZES any existing `is_pre_2200_bj=1` row so it can NEVER
        be overwritten post-cutoff. New unseen matches are inserted with `is_pre_2200_bj=0`.
    """
    is_pre_2200 = 1 if (now_bj.strftime("%Y-%m-%d") == sale_date_bj and now_bj.hour < 22) else 0
    pred_at_str = now_bj.strftime("%Y-%m-%d %H:%M:%S")

    # Lock all existing pre-22:00 rows for sale_date_bj once clock passes 22:00 BJ
    if is_pre_2200 == 0:
        conn.execute(
            """
            UPDATE live_daily_predictions
            SET frozen_pre_2200 = 1
            WHERE sale_date_bj = ? AND is_pre_2200_bj = 1
            """,
            (sale_date_bj,),
        )
        conn.commit()

    inserted = 0
    updated = 0
    frozen_skipped = 0

    for p in predictions:
        mk = p["match_key"]
        existing = conn.execute(
            """
            SELECT pred_id, is_pre_2200_bj, frozen_pre_2200, status
            FROM live_daily_predictions
            WHERE sale_date_bj = ? AND match_key = ?
            """,
            (sale_date_bj, mk),
        ).fetchone()

        if existing is not None:
            ex_id, ex_pre, ex_frozen, ex_status = existing
            if ex_status != "PENDING":
                frozen_skipped += 1
                continue
            if (ex_pre == 1 or ex_frozen == 1) and is_pre_2200 == 0:
                # Strict 22:00 BJ freeze lock: NEVER overwrite pre-cutoff prediction!
                conn.execute("UPDATE live_daily_predictions SET frozen_pre_2200 = 1 WHERE pred_id = ?", (ex_id,))
                frozen_skipped += 1
                continue
            # Allowed to refresh (before 22:00 BJ, or refreshing a post-22:00 late row)
            conn.execute(
                """
                UPDATE live_daily_predictions SET
                    match_id=?, tipoff_utc=?, odds_source=?, single_allowed=?,
                    mnl_single=?, hdc_single=?, hilo_single=?,
                    predicted_at_bj=?, is_pre_2200_bj=?,
                    ml_home=?, ml_away=?, line_spreads=?, hdc_home=?, hdc_away=?,
                    line_totals=?, hilo_over=?, hilo_under=?,
                    p_h2h_A=?, p_h2h_B=?, p_h2h_C=?, p_h2h_D=?, consensus_h2h=?,
                    margin_A=?, margin_B=?, margin_C=?, margin_D=?,
                    p_spreads_A=?, p_spreads_B=?, p_spreads_C=?, p_spreads_D=?, consensus_spreads=?,
                    total_A=?, total_B=?, total_C=?, total_D=?,
                    p_totals_A=?, p_totals_B=?, p_totals_C=?, p_totals_D=?, consensus_totals=?,
                    b2b_home=?, b2b_away=?, three_in_4_home=?, three_in_4_away=?, road_trip_away=?,
                    summary_zh=?
                WHERE pred_id=?
                """,
                (
                    p["match_id"], p["tipoff_utc"], p["odds_source"], int(bool(p["single_allowed"])),
                    int(bool(p["mnl_single"])), int(bool(p["hdc_single"])), int(bool(p["hilo_single"])),
                    pred_at_str, is_pre_2200,
                    p["ml_home"], p["ml_away"], p["line_spreads"], p["hdc_home"], p["hdc_away"],
                    p["line_totals"], p["hilo_over"], p["hilo_under"],
                    p["p_h2h_A"], p["p_h2h_B"], p["p_h2h_C"], p["p_h2h_D"], p["consensus_h2h"],
                    p["margin_A"], p["margin_B"], p["margin_C"], p["margin_D"],
                    p["p_spreads_A"], p["p_spreads_B"], p["p_spreads_C"], p["p_spreads_D"], p["consensus_spreads"],
                    p["total_A"], p["total_B"], p["total_C"], p["total_D"],
                    p["p_totals_A"], p["p_totals_B"], p["p_totals_C"], p["p_totals_D"], p["consensus_totals"],
                    p["b2b_home"], p["b2b_away"], p["three_in_4_home"], p["three_in_4_away"], p["road_trip_away"],
                    p["summary_zh"], ex_id,
                ),
            )
            # Refresh PENDING ledger rows for this match
            conn.execute(
                "DELETE FROM live_daily_ledger WHERE sale_date_bj = ? AND match_key = ? AND status = 'PENDING'",
                (sale_date_bj, mk),
            )
            updated += 1
        else:
            conn.execute(
                """
                INSERT INTO live_daily_predictions (
                    sale_date_bj, match_key, match_id, tipoff_utc, home_team, away_team,
                    odds_source, single_allowed, mnl_single, hdc_single, hilo_single,
                    predicted_at_bj, is_pre_2200_bj, frozen_pre_2200,
                    ml_home, ml_away, line_spreads, hdc_home, hdc_away,
                    line_totals, hilo_over, hilo_under,
                    p_h2h_A, p_h2h_B, p_h2h_C, p_h2h_D, consensus_h2h,
                    margin_A, margin_B, margin_C, margin_D,
                    p_spreads_A, p_spreads_B, p_spreads_C, p_spreads_D, consensus_spreads,
                    total_A, total_B, total_C, total_D,
                    p_totals_A, p_totals_B, p_totals_C, p_totals_D, consensus_totals,
                    b2b_home, b2b_away, three_in_4_home, three_in_4_away, road_trip_away,
                    summary_zh
                ) VALUES (
                    ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0,
                    ?, ?, ?, ?, ?, ?, ?, ?,
                    ?, ?, ?, ?, ?,
                    ?, ?, ?, ?,
                    ?, ?, ?, ?, ?,
                    ?, ?, ?, ?,
                    ?, ?, ?, ?, ?,
                    ?, ?, ?, ?, ?, ?
                )
                """,
                (
                    sale_date_bj, mk, p["match_id"], p["tipoff_utc"], p["home_team"], p["away_team"],
                    p["odds_source"], int(bool(p["single_allowed"])),
                    int(bool(p["mnl_single"])), int(bool(p["hdc_single"])), int(bool(p["hilo_single"])),
                    pred_at_str, is_pre_2200,
                    p["ml_home"], p["ml_away"], p["line_spreads"], p["hdc_home"], p["hdc_away"],
                    p["line_totals"], p["hilo_over"], p["hilo_under"],
                    p["p_h2h_A"], p["p_h2h_B"], p["p_h2h_C"], p["p_h2h_D"], p["consensus_h2h"],
                    p["margin_A"], p["margin_B"], p["margin_C"], p["margin_D"],
                    p["p_spreads_A"], p["p_spreads_B"], p["p_spreads_C"], p["p_spreads_D"], p["consensus_spreads"],
                    p["total_A"], p["total_B"], p["total_C"], p["total_D"],
                    p["p_totals_A"], p["p_totals_B"], p["p_totals_C"], p["p_totals_D"], p["consensus_totals"],
                    p["b2b_home"], p["b2b_away"], p["three_in_4_home"], p["three_in_4_away"], p["road_trip_away"],
                    p["summary_zh"],
                ),
            )
            inserted += 1

        # Build Strategy 1 (CONSENSUS_3OF3) & Strategy 2 (MODEL_D_MAIN) live ledger rows
        for mkt in ("h2h", "spreads", "totals"):
            p1 = p.get(f"p_{mkt}_D")
            if p1 is None or not np.isfinite(p1):
                continue
            pick1 = float(p1) >= 0.5
            side = ("home" if pick1 else "away") if mkt in ("h2h", "spreads") else ("over" if pick1 else "under")
            p_side = float(p1) if pick1 else (1.0 - float(p1))
            cons_cnt = int(p.get(f"consensus_{mkt}", 2))

            if mkt == "h2h":
                lv = None
                raw_odds = p["ml_home"] if pick1 else p["ml_away"]
                exp_val = float(p["p_h2h_D"])
                dev_ok = p_side >= 0.60
            elif mkt == "spreads":
                lv = p["line_spreads"]
                if lv is None:
                    continue
                raw_odds = p["hdc_home"] if pick1 else p["hdc_away"]
                exp_val = float(p["margin_D"])
                dev_ok = abs(exp_val + float(lv)) >= 2.0
            else:
                lv = p["line_totals"]
                if lv is None:
                    continue
                raw_odds = p["hilo_over"] if pick1 else p["hilo_under"]
                exp_val = float(p["total_D"])
                dev_ok = abs(exp_val - float(lv)) >= 2.0

            odds_use = float(raw_odds) if (raw_odds is not None and float(raw_odds) > 1.01) else DEFAULT_NOMINAL_ODDS
            odds_src = p["odds_source"] if (raw_odds is not None and float(raw_odds) > 1.01) else "nominal_1.90"

            strats = ["MODEL_D_MAIN"]
            if cons_cnt == 3 and dev_ok:
                strats.append("CONSENSUS_3OF3")

            for strat in strats:
                conn.execute(
                    """
                    INSERT OR IGNORE INTO live_daily_ledger (
                        sale_date_bj, match_key, match_id, tipoff_utc, home_team, away_team,
                        strategy, market_type, side, line_value, odds, odds_source,
                        consensus_count, model_d_prob, model_d_expected, stake_amt,
                        is_pre_2200_bj, status, pnl_amt, recorded_at_bj
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'PENDING', 0.0, ?)
                    """,
                    (
                        sale_date_bj, mk, p["match_id"], p["tipoff_utc"], p["home_team"], p["away_team"],
                        strat, mkt, side, lv, round(odds_use, 4), odds_src,
                        cons_cnt, round(p_side, 5), round(exp_val, 3), FLAT_STAKE,
                        is_pre_2200, pred_at_str,
                    ),
                )

    conn.commit()
    return {"inserted": inserted, "updated": updated, "frozen_skipped": frozen_skipped}


# =============================================================================
# 5. Next-Day Auto Settlement & Cumulative Review Summary
# =============================================================================


def _fetch_free_espn_scores_for_dates(dates_yyyymmdd: set[str]) -> list[dict[str, Any]]:
    """Polite free ESPN NBA public scoreboard lookup (0 paid API credits)."""
    out: list[dict[str, Any]] = []
    sess = requests.Session()
    for d in sorted(dates_yyyymmdd):
        url = f"https://site.api.espn.com/apis/site/v2/sports/basketball/nba/scoreboard?dates={d}"
        try:
            resp = sess.get(url, timeout=10)
            if resp.status_code != 200:
                continue
            payload = resp.json()
            for ev in payload.get("events", []):
                comps = ev.get("competitions", [])
                if not comps:
                    continue
                comp = comps[0]
                if not comp.get("status", {}).get("type", {}).get("completed", False):
                    continue
                competitors = comp.get("competitors", [])
                home_c = next((c for c in competitors if c.get("homeAway") == "home"), None)
                away_c = next((c for c in competitors if c.get("homeAway") == "away"), None)
                if not home_c or not away_c:
                    continue
                out.append(
                    {
                        "date_yyyymmdd": d,
                        "home_team": normalize_nba_team(home_c["team"]["displayName"]),
                        "away_team": normalize_nba_team(away_c["team"]["displayName"]),
                        "home_score": int(home_c["score"]),
                        "away_score": int(away_c["score"]),
                    }
                )
        except Exception as exc:
            logger.warning("Free ESPN scoreboard fetch failed for %s: %s", d, exc)
    return out


def settle_live_daily_sandbox(
    *,
    sandbox_db_path: Path = SANDBOX_DB_PATH,
    prod_db: Path = PROD_DB_READONLY,
    output_dir: Path = OUTPUT_DIR,
    allow_espn_fallback: bool = True,
    injected_scores: dict[tuple[str, str], tuple[int, int]] | None = None,
) -> dict[str, Any]:
    """
    Settle all PENDING rows in `live_daily_predictions` & `live_daily_ledger`,
    then export cumulative review JSON + Markdown to `outputs/`.
    """
    conn = init_live_daily_tables(sandbox_db_path)
    try:
        pending_preds = conn.execute(
            """
            SELECT pred_id, sale_date_bj, match_key, match_id, tipoff_utc, home_team, away_team
            FROM live_daily_predictions
            WHERE status = 'PENDING'
            ORDER BY sale_date_bj ASC, pred_id ASC
            """
        ).fetchall()

        # Build score lookup from prod DB (read-only) + optional injected_scores + free ESPN fallback
        score_by_id: dict[str, tuple[int, int]] = {}
        score_by_pair_date: dict[tuple[str, str, str], tuple[int, int]] = {}
        score_by_pair: dict[tuple[str, str], tuple[int, int]] = {}

        if injected_scores:
            for (h, a), sc in injected_scores.items():
                score_by_pair[(normalize_nba_team(h), normalize_nba_team(a))] = sc

        if pending_preds and prod_db is not None and prod_db.exists():
            c_ro = sqlite3.connect(f"file:{prod_db.as_posix()}?mode=ro", uri=True)
            try:
                tables = {r[0] for r in c_ro.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
                if "matches" in tables:
                    mrows = c_ro.execute(
                        """
                        SELECT match_id, tipoff_utc, home_team, away_team, home_score, away_score
                        FROM matches
                        WHERE home_score IS NOT NULL AND away_score IS NOT NULL
                        """
                    ).fetchall()
                    for mid, tip, h, a, hs, aws in mrows:
                        hc, ac = normalize_nba_team(str(h)), normalize_nba_team(str(a))
                        sc = (int(hs), int(aws))
                        score_by_id[str(mid)] = sc
                        d_str = str(tip)[:10]
                        score_by_pair_date[(d_str, hc, ac)] = sc
                        # Also map BJ sale_date (UTC date - 1 day) since Beijing evening precedes US tipoff
                        try:
                            dt_u = datetime.fromisoformat(str(tip).replace("Z", "+00:00"))
                            prev_d = (dt_u - timedelta(days=1)).strftime("%Y-%m-%d")
                            score_by_pair_date[(prev_d, hc, ac)] = sc
                        except Exception:
                            pass
            finally:
                c_ro.close()

        # Identify still-unmatched past games for free ESPN fallback
        unmatched_dates: set[str] = set()
        now_bj_date = _now_bj().strftime("%Y-%m-%d")
        for _, sdate, _, mid, tip, h, a in pending_preds:
            hc, ac = normalize_nba_team(str(h)), normalize_nba_team(str(a))
            if (mid and str(mid) in score_by_id) or ((sdate, hc, ac) in score_by_pair_date) or ((hc, ac) in score_by_pair):
                continue
            if sdate <= now_bj_date:
                try:
                    dt_s = datetime.strptime(sdate, "%Y-%m-%d")
                    for delta in (0, 1):
                        unmatched_dates.add((dt_s + timedelta(days=delta)).strftime("%Y%m%d"))
                except Exception:
                    pass

        if unmatched_dates and allow_espn_fallback:
            for item in _fetch_free_espn_scores_for_dates(unmatched_dates):
                d_iso = f"{item['date_yyyymmdd'][:4]}-{item['date_yyyymmdd'][4:6]}-{item['date_yyyymmdd'][6:8]}"
                sc = (item["home_score"], item["away_score"])
                score_by_pair_date[(d_iso, item["home_team"], item["away_team"])] = sc
                try:
                    prev_d = (datetime.strptime(d_iso, "%Y-%m-%d") - timedelta(days=1)).strftime("%Y-%m-%d")
                    score_by_pair_date[(prev_d, item["home_team"], item["away_team"])] = sc
                except Exception:
                    pass

        settled_preds = 0
        settled_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        settled_scores_by_key: dict[tuple[str, str], tuple[int, int]] = {}

        for pred_id, sdate, mk, mid, tip, h, a in pending_preds:
            hc, ac = normalize_nba_team(str(h)), normalize_nba_team(str(a))
            sc = None
            if mid and str(mid) in score_by_id:
                sc = score_by_id[str(mid)]
            elif (sdate, hc, ac) in score_by_pair_date:
                sc = score_by_pair_date[(sdate, hc, ac)]
            elif (hc, ac) in score_by_pair:
                sc = score_by_pair[(hc, ac)]
            if sc is None:
                continue
            conn.execute(
                """
                UPDATE live_daily_predictions
                SET status = 'SETTLED', home_score = ?, away_score = ?, settled_utc = ?
                WHERE pred_id = ?
                """,
                (sc[0], sc[1], settled_utc, int(pred_id)),
            )
            settled_scores_by_key[(sdate, mk)] = sc
            settled_preds += 1

        # Settle live_daily_ledger chronologically & maintain cumulative bankroll per strategy
        all_led = conn.execute(
            """
            SELECT bet_id, sale_date_bj, match_key, strategy, market_type, side,
                   line_value, odds, stake_amt, status, home_score, away_score
            FROM live_daily_ledger
            ORDER BY sale_date_bj ASC, bet_id ASC
            """
        ).fetchall()

        bankrolls = {"CONSENSUS_3OF3": float(INITIAL_BANKROLL), "MODEL_D_MAIN": float(INITIAL_BANKROLL)}
        settled_bets = 0
        for bet_id, sdate, mk, strat, mkt, side, lv, odds, stake, status, hs_old, aws_old in all_led:
            sc = settled_scores_by_key.get((sdate, mk))
            if status == "PENDING" and sc is not None:
                st = settle_bet_status(mkt, side, lv, sc[0], sc[1])
                pnl = 0.0 if st == "PUSH" else (float(stake) * (float(odds) - 1.0) if st == "WON" else -float(stake))
                bankrolls[strat] = bankrolls.get(strat, float(INITIAL_BANKROLL)) + pnl
                conn.execute(
                    """
                    UPDATE live_daily_ledger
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
        summary = export_live_daily_summary(conn, output_dir=output_dir)
        summary["newly_settled_predictions"] = settled_preds
        summary["newly_settled_bets"] = settled_bets
        return summary
    finally:
        conn.close()


def export_live_daily_summary(
    conn: sqlite3.Connection,
    *,
    output_dir: Path = OUTPUT_DIR,
) -> dict[str, Any]:
    """Compute cumulative live accuracy leaderboard (A/B/C/D), 3/3 hit rate, and live PnL curves."""
    output_dir.mkdir(parents=True, exist_ok=True)
    df_pred = pd.read_sql_query(
        "SELECT * FROM live_daily_predictions ORDER BY sale_date_bj ASC, pred_id ASC",
        conn,
    )
    df_led = pd.read_sql_query(
        "SELECT * FROM live_daily_ledger ORDER BY sale_date_bj ASC, bet_id ASC",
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
                side = ("home" if float(p_val) >= 0.5 else "away") if mkt in ("h2h", "spreads") else ("over" if float(p_val) >= 0.5 else "under")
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

    # Live strategy cumulative PnL
    led_summary: dict[str, Any] = {}
    for strat in ("CONSENSUS_3OF3", "MODEL_D_MAIN"):
        sub = df_led[(df_led["strategy"] == strat) & (df_led["status"].isin(["WON", "LOST", "PUSH"]))]
        if sub.empty:
            led_summary[strat] = {
                "n_bets": 0,
                "won": 0,
                "lost": 0,
                "push": 0,
                "hit_rate_ex_push": None,
                "total_pnl": 0.0,
                "flat_roi": 0.0,
                "final_bankroll": float(INITIAL_BANKROLL),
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

    now_bj_str = _now_bj().strftime("%Y-%m-%d %H:%M:%S")
    summary = {
        "updated_at_bj": now_bj_str,
        "total_live_predictions": int(len(df_pred)),
        "settled_live_predictions": int(len(settled)),
        "pending_live_predictions": int((df_pred["status"] == "PENDING").sum()),
        "leaderboard": leaderboard,
        "consensus_3of3_stats": consensus_stats,
        "live_ledger_summary": led_summary,
    }
    (output_dir / "live_daily_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    md_lines = [
        "# 🏀 每日 22:00 封盘实时预测累积复盘总结",
        "",
        f"- **更新时间 (北京)**：{now_bj_str}",
        f"- **累积预测场次**：总计 {summary['total_live_predictions']} 场（已结算 {summary['settled_live_predictions']} 场 / 待开赛 {summary['pending_live_predictions']} 场）",
        "",
        "## 1. 实时累积猜对率龙虎榜（模型 A vs B vs C vs D）",
        "",
        "| 赛道 | 模型 A (进阶Elo+体能) | 模型 B (主客拆分+节奏) | 模型 C (SOS毕达+波动率) | 模型 D (融合模型) | 3/3 全票一致命中率 |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    mkt_zh = {"h2h": "独赢 (H2H)", "spreads": "让分 (Spreads)", "totals": "大小分 (Totals)"}
    for mkt in ("h2h", "spreads", "totals"):
        lb = leaderboard[mkt]
        cs = consensus_stats[mkt]
        def _fmt(d: dict[str, Any]) -> str:
            return f"{d['accuracy']*100:.1f}% ({d['n_correct']}/{d['n_non_push']})" if d["accuracy"] is not None else "待完赛"
        c3_str = f"{cs['hit_rate_3of3']*100:.1f}% ({cs['n_correct_3of3']}/{cs['n_unanimous_3of3']})" if cs["hit_rate_3of3"] is not None else "待完赛"
        md_lines.append(
            f"| {mkt_zh[mkt]} | {_fmt(lb['A'])} | {_fmt(lb['B'])} | {_fmt(lb['C'])} | **{_fmt(lb['D'])}** | {c3_str} |"
        )

    md_lines += [
        "",
        "## 2. 实时娱乐模拟账本盈亏汇总（独立 ¥10,000 本金，平推 ¥100/单）",
        "",
        "| 策略 | 已结算单数 | 胜/负/走 | 胜率(去走盘) | 累计盈亏 | 平推 ROI | 当前净值 |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for strat, label in (("CONSENSUS_3OF3", "策略1：3/3全票共识精选"), ("MODEL_D_MAIN", "策略2：模型D全赛程主推")):
        s = led_summary[strat]
        wr = f"{s['hit_rate_ex_push']*100:.1f}%" if s["hit_rate_ex_push"] is not None else "—"
        md_lines.append(
            f"| {label} | {s['n_bets']} | {s['won']}/{s['lost']}/{s['push']} | {wr} | "
            f"{s['total_pnl']:+,.2f} | {s['flat_roi']*100:+.2f}% | ¥{s['final_bankroll']:,.2f} |"
        )
    (output_dir / "live_daily_summary.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    return summary


# =============================================================================
# 6. End-to-End Daily Runner Entrypoint
# =============================================================================


def run_daily_live_pipeline(
    *,
    sale_date_bj: str | None = None,
    now_bj: datetime | None = None,
    sandbox_db_path: Path = SANDBOX_DB_PATH,
    hist_db: Path = HIST_H2H_DB,
    prod_db: Path = PROD_DB_READONLY,
    output_dir: Path = OUTPUT_DIR,
    sporttery_payload: dict[str, Any] | None = None,
    use_sporttery_network: bool = True,
    allow_espn_fallback: bool = True,
) -> dict[str, Any]:
    """
    One-click daily live workflow:
      1. Settle any finished previous-day predictions & rebuild cumulative summary.
      2. Warm up Models A/B/C/D strictly on historical games finished before target day.
      3. Resolve today's 22:00 BJ cutoff slate (Sporttery -> local DB fallback).
      4. Predict & upsert with 22:00 BJ freeze lock.
    """
    cur_bj = now_bj if now_bj is not None else _now_bj()
    if cur_bj.tzinfo is None:
        cur_bj = cur_bj.replace(tzinfo=BJ_TZ)
    sdate = sale_date_bj or cur_bj.strftime("%Y-%m-%d")
    now_utc = cur_bj.astimezone(timezone.utc)

    # Step 1: Settle previous-day pending predictions first
    settle_summary = settle_live_daily_sandbox(
        sandbox_db_path=sandbox_db_path,
        prod_db=prod_db,
        output_dir=output_dir,
        allow_espn_fallback=allow_espn_fallback,
    )

    # Step 2: Zero-leakage historical warmup strictly earlier than target day's games
    cutoff_utc = pd.Timestamp(datetime.strptime(sdate, "%Y-%m-%d").replace(tzinfo=BJ_TZ).astimezone(timezone.utc))
    hist_df = load_merged_finished_games_readonly(
        before_utc=cutoff_utc,
        hist_db=hist_db,
        prod_db=prod_db,
    )
    engine, models_d = train_warmup_models(hist_df)

    # Step 3: Resolve daily slate
    slate, source_note = resolve_daily_slate(
        sale_date_bj=sdate,
        now_utc=now_utc,
        prod_db=prod_db,
        sporttery_payload=sporttery_payload,
        use_sporttery_network=use_sporttery_network,
    )

    # Step 4: Predict & upsert with 22:00 BJ freeze lock
    preds = [_predict_single_match(engine, models_d, item, sdate) for item in slate]
    conn = init_live_daily_tables(sandbox_db_path)
    try:
        upsert_stats = upsert_daily_predictions_with_2200_lock(
            conn, preds, now_bj=cur_bj, sale_date_bj=sdate
        )
        final_summary = export_live_daily_summary(conn, output_dir=output_dir)
    finally:
        conn.close()

    return {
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


def main() -> None:
    parser = argparse.ArgumentParser(description="NBA & EuroLeague Daily 22:00 BJ Live Cross-Predictor & Settlement")
    parser.add_argument(
        "--league",
        choices=["nba", "euroleague", "all"],
        default="nba",
        help="Target league: nba (default), euroleague, or all",
    )
    parser.add_argument("--date", default=None, help="Target Beijing sale date YYYY-MM-DD (default: today BJ)")
    parser.add_argument("--settle-only", action="store_true", help="Only settle pending live predictions")
    parser.add_argument("--no-sporttery", action="store_true", help="Skip live Sporttery network fetch")
    args = parser.parse_args()

    from experiments.simple_ensemble_predictor.euroleague_live_runner import (
        run_euroleague_daily_pipeline,
        settle_euroleague_daily_sandbox,
    )

    if args.league == "nba":
        if args.settle_only:
            res = settle_live_daily_sandbox()
        else:
            res = run_daily_live_pipeline(
                sale_date_bj=args.date,
                use_sporttery_network=not args.no_sporttery,
            )
    elif args.league == "euroleague":
        if args.settle_only:
            res = settle_euroleague_daily_sandbox()
        else:
            res = run_euroleague_daily_pipeline(
                sale_date_bj=args.date,
                use_sporttery_network=not args.no_sporttery,
            )
    else:
        if args.settle_only:
            res = {
                "nba": settle_live_daily_sandbox(),
                "euroleague": settle_euroleague_daily_sandbox(),
            }
        else:
            res = {
                "nba": run_daily_live_pipeline(
                    sale_date_bj=args.date,
                    use_sporttery_network=not args.no_sporttery,
                ),
                "euroleague": run_euroleague_daily_pipeline(
                    sale_date_bj=args.date,
                    use_sporttery_network=not args.no_sporttery,
                ),
            }
    print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
