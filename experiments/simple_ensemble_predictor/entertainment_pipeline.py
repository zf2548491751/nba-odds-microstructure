"""
experiments/simple_ensemble_predictor/entertainment_pipeline.py

Physically isolated NBA Simple Multi-Model Cross-Prediction + Entertainment
Paper-Betting + Post-Game Review System (0 extra API calls, 0 writes to prod DB).

Features:
1. Upgraded zero-leakage Models A (Elo+B2B+3in4+RoadTrip), B (Home/Away Split Net+EWM Pace),
   C (SOS Pythagorean+Volatility), and Expanding Walk-Forward Model D (H2H/Spreads/Totals).
2. Cross-comparison engine with 3/3 vs 2/1 consensus vote and auto plain-Chinese attribution.
3. Physically isolated SQLite table `shadow_entertainment_ensemble_ledger` stored in
   `experiments/simple_ensemble_predictor/outputs/entertainment_sandbox.db`
   (10,000 RMB entertainment bankroll, Push=0.0 refund, Strategy 1 CONSENSUS_3OF3 &
   Strategy 2 MODEL_D_MAIN).
4. Supports full 957-game historical backtest, read-only upcoming schedule prediction
   from `data/nba_odds_market.db`, and free ESPN post-game settlement.
5. Exports structured Markdown, JSON, and CSV reports to
   `experiments/simple_ensemble_predictor/outputs/`.
"""
from __future__ import annotations

import argparse
import json
import logging
import math
import sqlite3
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, Ridge

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from experiments.simple_ensemble_predictor.models_abc import (
    SPREAD_SIGMA_DEFAULT,
    TOTAL_SIGMA_DEFAULT,
    RollingFundamentalEngine,
    compute_vote_consensus,
    margin_to_win_prob,
    total_to_over_prob,
)
from src.input.devig import devig_two_way
from src.input.nba_schedule_sync import to_chinese_team_name

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("entertainment_ensemble")

OUTPUT_DIR = ROOT_DIR / "experiments" / "simple_ensemble_predictor" / "outputs"
SANDBOX_DB_PATH = OUTPUT_DIR / "entertainment_sandbox.db"
HIST_H2H_DB = ROOT_DIR / "data" / "oddspapi_nba_history.db"
HIST_MULTI_DB = ROOT_DIR / "data" / "oddspapi_nba_multiline_history.db"
PROD_DB_READONLY = ROOT_DIR / "data" / "nba_odds_market.db"

WARMUP_GAMES = 150
REFIT_STEP = 100
SLICE_MIN = 30
FRESH_MIN = 30.0
INITIAL_BANKROLL = 10000.0
FLAT_STAKE = 100.0
SOFT_BOOKS = ("bet365", "unibet", "betmgm", "draftkings", "fanduel")


def _prob_to_logit(p: float) -> float:
    pc = float(np.clip(p, 1e-6, 1.0 - 1e-6))
    return float(math.log(pc / (1.0 - pc)))


def _devig_power_prob(o1: float, o2: float) -> float:
    if o1 <= 1.0 or o2 <= 1.0:
        return 0.5
    return float(devig_two_way(o1, o2)["p_power"])


def _logloss(y: np.ndarray, p: np.ndarray) -> float:
    if len(y) == 0:
        return float("nan")
    pc = np.clip(np.asarray(p, dtype=np.float64), 1e-12, 1.0 - 1e-12)
    return float(-np.mean(y * np.log(pc) + (1.0 - y) * np.log(1.0 - pc)))


def settle_bet_status(
    market_type: str,
    side: str,
    line_value: float | None,
    home_score: int,
    away_score: int,
) -> str:
    """Strictly settle H2H / Spreads / Totals with integer-line PUSH support."""
    hs, aws = int(home_score), int(away_score)
    if market_type == "h2h":
        if hs == aws:
            return "PUSH"
        home_won = hs > aws
        if side == "home":
            return "WON" if home_won else "LOST"
        return "WON" if (not home_won) else "LOST"
    if market_type == "spreads":
        if line_value is None:
            return "PUSH"
        diff = (hs - aws) + float(line_value)
        if abs(diff) < 1e-9:
            return "PUSH"
        home_covered = diff > 0.0
        if side == "home":
            return "WON" if home_covered else "LOST"
        return "WON" if (not home_covered) else "LOST"
    if market_type == "totals":
        if line_value is None:
            return "PUSH"
        diff = (hs + aws) - float(line_value)
        if abs(diff) < 1e-9:
            return "PUSH"
        went_over = diff > 0.0
        if side == "over":
            return "WON" if went_over else "LOST"
        return "WON" if (not went_over) else "LOST"
    raise ValueError(f"Unsupported market_type: {market_type}")


# =============================================================================
# 1. Read-Only Historical Data Loader (100% self-contained)
# =============================================================================


def load_readonly_historical_dbs(
    h2h_db: Path = HIST_H2H_DB,
    multi_db: Path = HIST_MULTI_DB,
) -> tuple[pd.DataFrame, dict[str, pd.DataFrame], dict[str, pd.DataFrame], dict[str, pd.DataFrame]]:
    """Open local historical DBs strictly read-only (`mode=ro`)."""
    conn_h = sqlite3.connect(f"file:{h2h_db.as_posix()}?mode=ro", uri=True)
    try:
        matches = pd.read_sql_query(
            """
            SELECT match_id, home_team, away_team, tipoff_utc,
                   home_score, away_score, home_win
            FROM matches
            WHERE home_score IS NOT NULL AND away_score IS NOT NULL
            ORDER BY tipoff_utc ASC, match_id ASC
            """,
            conn_h,
        )
        h2h_snaps = pd.read_sql_query(
            """
            SELECT match_id, bookmaker, captured_utc, odds_home, odds_away, is_suspended
            FROM odds_snapshots
            WHERE market_type = 'h2h'
            ORDER BY match_id ASC, captured_utc ASC
            """,
            conn_h,
        )
    finally:
        conn_h.close()

    conn_m = sqlite3.connect(f"file:{multi_db.as_posix()}?mode=ro", uri=True)
    try:
        st_snaps = pd.read_sql_query(
            """
            SELECT match_id, bookmaker, market_type, line_value,
                   captured_utc, last_seen_utc,
                   odds_home AS odds_first, odds_away AS odds_second,
                   is_suspended
            FROM odds_snapshots
            WHERE market_type IN ('spreads', 'totals')
              AND mins_to_tipoff > 0
            ORDER BY match_id ASC, captured_utc ASC
            """,
            conn_m,
        )
    finally:
        conn_m.close()

    matches["tipoff_ts"] = pd.to_datetime(matches["tipoff_utc"], utc=True)
    matches["season"] = matches["tipoff_ts"].apply(
        lambda t: f"{t.year}-{str(t.year + 1)[-2:]}" if t.month >= 9 else f"{t.year - 1}-{str(t.year)[-2:]}"
    )
    h2h_snaps["captured_utc"] = pd.to_datetime(h2h_snaps["captured_utc"], utc=True)
    st_snaps["captured_utc"] = pd.to_datetime(st_snaps["captured_utc"], utc=True)
    st_snaps["last_seen_utc"] = pd.to_datetime(st_snaps["last_seen_utc"], utc=True)
    st_snaps["line_value"] = st_snaps["line_value"].astype(float)

    h2h_map = {mid: g for mid, g in h2h_snaps.groupby("match_id", sort=False)}
    sp_df = st_snaps[st_snaps["market_type"] == "spreads"]
    tot_df = st_snaps[st_snaps["market_type"] == "totals"]
    sp_map = {mid: g for mid, g in sp_df.groupby("match_id", sort=False)}
    tot_map = {mid: g for mid, g in tot_df.groupby("match_id", sort=False)}
    return matches, h2h_map, sp_map, tot_map


def _active_quote_h2h(bm_df: pd.DataFrame, as_of: pd.Timestamp) -> tuple[float, float, pd.Timestamp] | None:
    sub = bm_df[bm_df["captured_utc"] <= as_of]
    if sub.empty:
        return None
    row = sub.iloc[-1]
    if int(row["is_suspended"]) != 0:
        return None
    o1, o2 = float(row["odds_home"]), float(row["odds_away"])
    if o1 <= 1.01 or o2 <= 1.01:
        return None
    return o1, o2, row["captured_utc"]


def _active_lines_st(bm_df: pd.DataFrame, as_of: pd.Timestamp) -> dict[float, tuple[float, float, pd.Timestamp]]:
    sub = bm_df[bm_df["captured_utc"] <= as_of]
    if sub.empty:
        return {}
    latest = sub.groupby("line_value", sort=False).tail(1)
    out: dict[float, tuple[float, float, pd.Timestamp]] = {}
    for r in latest.itertuples(index=False):
        if int(r.is_suspended) != 0:
            continue
        o1, o2 = float(r.odds_first), float(r.odds_second)
        if o1 <= 1.01 or o2 <= 1.01:
            continue
        out[float(r.line_value)] = (o1, o2, r.captured_utc)
    return out


def _pick_main_line(lines: dict[float, tuple[float, float, pd.Timestamp]]) -> float | None:
    if not lines:
        return None
    return min(lines.keys(), key=lambda lv: abs(lines[lv][0] - lines[lv][1]))


def _extract_market_snapshot_t30(
    df_mkt: pd.DataFrame | None,
    market_type: str,
    as_of: pd.Timestamp,
) -> dict[str, Any] | None:
    if df_mkt is None or df_mkt.empty:
        return None
    df_c = df_mkt[df_mkt["captured_utc"] <= as_of]
    if df_c.empty:
        return None
    bm_map = {bm: g for bm, g in df_c.groupby("bookmaker", sort=False)}
    pin_df = bm_map.get("pinnacle")
    if pin_df is None or pin_df.empty:
        return None

    if market_type == "h2h":
        q = _active_quote_h2h(pin_df, as_of)
        if q is None:
            return None
        line_val = None
        p_pin = _devig_power_prob(q[0], q[1])
        fresh_soft = []
        for bm in SOFT_BOOKS:
            bdf = bm_map.get(bm)
            if bdf is None or bdf.empty:
                continue
            sq = _active_quote_h2h(bdf, as_of)
            if sq is None:
                continue
            age_m = float((as_of - sq[2]).total_seconds() / 60.0)
            if age_m <= FRESH_MIN:
                fresh_soft.append({"bookmaker": bm, "odds_first": sq[0], "odds_second": sq[1], "age_min": age_m})
    else:
        lines = _active_lines_st(pin_df, as_of)
        line_val = _pick_main_line(lines)
        if line_val is None:
            return None
        q = lines[line_val]
        p_pin = _devig_power_prob(q[0], q[1])
        fresh_soft = []
        for bm in SOFT_BOOKS:
            bdf = bm_map.get(bm)
            if bdf is None or bdf.empty:
                continue
            slines = _active_lines_st(bdf, as_of)
            if line_val not in slines:
                continue
            sq = slines[line_val]
            age_m = float((as_of - sq[2]).total_seconds() / 60.0)
            if age_m <= FRESH_MIN:
                fresh_soft.append({"bookmaker": bm, "odds_first": sq[0], "odds_second": sq[1], "age_min": age_m})

    return {"line": line_val, "p_sharp": p_pin, "fresh_soft": fresh_soft}


# =============================================================================
# 2. Plain-Chinese Attribution & Cross-Comparison Summary Engine
# =============================================================================


def generate_plain_zh_summary(row: dict[str, Any]) -> str:
    """
    Generate a readable plain-Chinese attribution summary comparing Models A, B, C, D
    against market lines, fatigue flags, and 3/3 vs 2/1 consensus.
    """
    h_zh = to_chinese_team_name(str(row["home_team"]))
    a_zh = to_chinese_team_name(str(row["away_team"]))

    parts: list[str] = []

    # 1. H2H consensus & strength attribution
    cons_h2h = int(row.get("consensus_h2h", 2))
    p_d_h2h = float(row.get("p_h2h_D", 0.5))
    fav_team = h_zh if p_d_h2h >= 0.5 else a_zh
    fav_prob = max(p_d_h2h, 1.0 - p_d_h2h) * 100.0
    if cons_h2h == 3:
        parts.append(f"【胜负】三模型全票一致看好{fav_team}（融合胜率 {fav_prob:.1f}%）")
    else:
        parts.append(f"【胜负】三模型存在分歧(2/1)，模型D略倾向{fav_team}（{fav_prob:.1f}%）")

    # Fatigue flags
    fatigues: list[str] = []
    if float(row.get("b2b_away", 0.0)) >= 0.5:
        fatigues.append(f"{a_zh}背靠背")
    if float(row.get("three_in_4_away", 0.0)) >= 0.5:
        fatigues.append(f"{a_zh}4天3战")
    if float(row.get("road_trip_away", 0.0)) >= 0.5:
        fatigues.append(f"{a_zh}≥3连客疲惫")
    if float(row.get("b2b_home", 0.0)) >= 0.5:
        fatigues.append(f"{h_zh}背靠背")
    if float(row.get("three_in_4_home", 0.0)) >= 0.5:
        fatigues.append(f"{h_zh}4天3战")
    if fatigues:
        parts.append(f"赛程体能提示：{'、'.join(fatigues)}")

    # 2. Spreads comparison vs line
    sp_line = row.get("line_spreads")
    m_d = float(row.get("margin_D", 0.0))
    m_b = float(row.get("margin_net", 0.0))
    cons_sp = int(row.get("consensus_spreads", 2))
    if sp_line is not None and np.isfinite(sp_line):
        dev_sp = m_d + float(sp_line)  # >0 favors home cover
        sp_pick = f"{h_zh}({sp_line:+.1f})" if dev_sp >= 0 else f"{a_zh}({-sp_line:+.1f})"
        tag_sp = "全票一致" if cons_sp == 3 else "2/1分歧"
        parts.append(
            f"【让分】{tag_sp}偏向{sp_pick}（模型D预期主队净胜 {m_d:+.1f} 分，模型B主客拆分 {m_b:+.1f} 分，偏离盘口 {abs(dev_sp):.1f} 分）"
        )
    else:
        parts.append(f"【让分】模型D预期主队净胜 {m_d:+.1f} 分（暂无市场让分线）")

    # 3. Totals comparison vs line
    tot_line = row.get("line_totals")
    t_d = float(row.get("total_D", 225.0))
    cons_tot = int(row.get("consensus_totals", 2))
    if tot_line is not None and np.isfinite(tot_line):
        dev_tot = t_d - float(tot_line)
        tot_pick = f"大分({tot_line:.1f})" if dev_tot >= 0 else f"小分({tot_line:.1f})"
        tag_tot = "全票一致" if cons_tot == 3 else "2/1分歧"
        parts.append(
            f"【大小分】{tag_tot}偏向{tot_pick}（模型D预期总分 {t_d:.1f}，偏离盘口 {dev_tot:+.1f} 分）"
        )
    else:
        parts.append(f"【大小分】模型D预期全场总分 {t_d:.1f} 分")

    return "；".join(parts) + "。"


# =============================================================================
# 3. Physically Isolated Entertainment Ledger (`shadow_entertainment_ensemble_ledger`)
# =============================================================================


def init_entertainment_sandbox_db(db_path: Path = SANDBOX_DB_PATH) -> sqlite3.Connection:
    """Create/open the sandbox-only SQLite DB (100% isolated from production DB)."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS shadow_entertainment_ensemble_ledger (
            bet_id INTEGER PRIMARY KEY AUTOINCREMENT,
            match_id TEXT NOT NULL,
            tipoff_utc TEXT NOT NULL,
            home_team TEXT NOT NULL,
            away_team TEXT NOT NULL,
            strategy TEXT NOT NULL,
            market_type TEXT NOT NULL,
            side TEXT NOT NULL,
            line_value REAL,
            odds REAL NOT NULL,
            bookmaker TEXT,
            consensus_count INTEGER NOT NULL,
            model_d_prob REAL NOT NULL,
            model_d_expected REAL,
            stake_amt REAL NOT NULL DEFAULT 100.0,
            status TEXT NOT NULL DEFAULT 'PENDING',
            pnl_amt REAL NOT NULL DEFAULT 0.0,
            bankroll_after REAL,
            home_score INTEGER,
            away_score INTEGER,
            summary_zh TEXT,
            recorded_utc TEXT NOT NULL,
            UNIQUE(match_id, strategy, market_type)
        )
        """
    )
    conn.commit()
    return conn


def build_entertainment_bets_for_row(
    row: dict[str, Any],
    recorded_utc: str,
) -> list[dict[str, Any]]:
    """
    Generate Strategy 1 (`CONSENSUS_3OF3`) and Strategy 2 (`MODEL_D_MAIN`) picks
    for one match across H2H / Spreads / Totals using Fresh_30m best soft odds.
    """
    out: list[dict[str, Any]] = []
    for mkt in ("h2h", "spreads", "totals"):
        fresh = row.get(f"fresh_soft_{mkt}") or []
        p1 = float(row.get(f"p_{mkt}_D", float("nan")))
        if not np.isfinite(p1):
            continue
        lv = row.get(f"line_{mkt}")
        lv_f = None if (lv is None or (isinstance(lv, float) and not np.isfinite(lv))) else float(lv)
        cons_cnt = int(row.get(f"consensus_{mkt}", 2))
        side_names = ("home", "away") if mkt in ("h2h", "spreads") else ("over", "under")

        pick1 = p1 >= 0.5
        side = side_names[0] if pick1 else side_names[1]
        p_side = p1 if pick1 else (1.0 - p1)

        if fresh:
            bq = max(fresh, key=lambda q: q["odds_first"] if pick1 else q["odds_second"])
            odds = float(bq["odds_first"] if pick1 else bq["odds_second"])
            bm = str(bq["bookmaker"])
        else:
            # Fallback nominal odds when no fresh soft quote exists (upcoming schedule mode)
            if row.get("home_score") is not None:
                continue
            odds = 1.90
            bm = "reference"

        if mkt == "h2h":
            exp_val = float(row.get("p_h2h_D", 0.5))
            dev_ok = p_side >= 0.60
        elif mkt == "spreads":
            exp_val = float(row.get("margin_D", 0.0))
            dev_ok = lv_f is not None and abs(exp_val + lv_f) >= 2.0
        else:
            exp_val = float(row.get("total_D", 225.0))
            dev_ok = lv_f is not None and abs(exp_val - lv_f) >= 2.0

        base_rec = {
            "match_id": str(row["match_id"]),
            "tipoff_utc": str(row["tipoff_utc"]),
            "home_team": str(row["home_team"]),
            "away_team": str(row["away_team"]),
            "market_type": mkt,
            "side": side,
            "line_value": lv_f,
            "odds": round(odds, 4),
            "bookmaker": bm,
            "consensus_count": cons_cnt,
            "model_d_prob": round(p_side, 5),
            "model_d_expected": round(exp_val, 3),
            "stake_amt": FLAT_STAKE,
            "summary_zh": str(row.get("summary_zh", "")),
            "recorded_utc": recorded_utc,
        }

        # Strategy 2: MODEL_D_MAIN (every game)
        rec_main = dict(base_rec, strategy="MODEL_D_MAIN")
        out.append(rec_main)

        # Strategy 1: CONSENSUS_3OF3 (unanimous 3/3 + confidence threshold)
        if cons_cnt == 3 and dev_ok:
            rec_cons = dict(base_rec, strategy="CONSENSUS_3OF3")
            out.append(rec_cons)

    return out


def write_and_settle_entertainment_ledger(
    conn: sqlite3.Connection,
    bets: list[dict[str, Any]],
    scores_by_match: dict[str, tuple[int, int]],
    *,
    reset_table: bool = False,
    initial_bankroll: float = INITIAL_BANKROLL,
) -> dict[str, Any]:
    """
    Insert bets into `shadow_entertainment_ensemble_ledger`, settle using final scores
    (Push = 0.0 refund), and compute independent bankroll curves per strategy.
    """
    if reset_table:
        conn.execute("DELETE FROM shadow_entertainment_ensemble_ledger")
        conn.commit()

    for b in bets:
        conn.execute(
            """
            INSERT OR IGNORE INTO shadow_entertainment_ensemble_ledger (
                match_id, tipoff_utc, home_team, away_team, strategy, market_type,
                side, line_value, odds, bookmaker, consensus_count, model_d_prob,
                model_d_expected, stake_amt, status, pnl_amt, summary_zh, recorded_utc
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'PENDING', 0.0, ?, ?)
            """,
            (
                b["match_id"],
                b["tipoff_utc"],
                b["home_team"],
                b["away_team"],
                b["strategy"],
                b["market_type"],
                b["side"],
                b["line_value"],
                b["odds"],
                b["bookmaker"],
                b["consensus_count"],
                b["model_d_prob"],
                b["model_d_expected"],
                b["stake_amt"],
                b["summary_zh"],
                b["recorded_utc"],
            ),
        )
    conn.commit()

    # Settle PENDING bets chronologically per strategy
    rows = conn.execute(
        """
        SELECT bet_id, match_id, strategy, market_type, side, line_value, odds, stake_amt, status
        FROM shadow_entertainment_ensemble_ledger
        ORDER BY tipoff_utc ASC, bet_id ASC
        """
    ).fetchall()

    bankrolls: dict[str, float] = {
        "CONSENSUS_3OF3": float(initial_bankroll),
        "MODEL_D_MAIN": float(initial_bankroll),
    }

    for bet_id, mid, strat, mkt, side, lv, odds, stake, status in rows:
        if mid in scores_by_match:
            hs, aws = scores_by_match[mid]
            st = settle_bet_status(mkt, side, lv, hs, aws)
            pnl = 0.0 if st == "PUSH" else (float(stake) * (float(odds) - 1.0) if st == "WON" else -float(stake))
            bankrolls[strat] = bankrolls.get(strat, float(initial_bankroll)) + pnl
            conn.execute(
                """
                UPDATE shadow_entertainment_ensemble_ledger
                SET status = ?, pnl_amt = ?, bankroll_after = ?, home_score = ?, away_score = ?
                WHERE bet_id = ?
                """,
                (st, round(pnl, 2), round(bankrolls[strat], 2), int(hs), int(aws), int(bet_id)),
            )
    conn.commit()

    df_led = pd.read_sql_query(
        "SELECT * FROM shadow_entertainment_ensemble_ledger ORDER BY tipoff_utc ASC, bet_id ASC",
        conn,
    )
    summary: dict[str, Any] = {}
    for strat in ("CONSENSUS_3OF3", "MODEL_D_MAIN"):
        sub = df_led[(df_led["strategy"] == strat) & (df_led["status"].isin(["WON", "LOST", "PUSH"]))]
        if sub.empty:
            summary[strat] = {
                "n_bets": 0,
                "won": 0,
                "lost": 0,
                "push": 0,
                "hit_rate_ex_push": 0.0,
                "total_pnl": 0.0,
                "flat_roi": 0.0,
                "final_bankroll": float(initial_bankroll),
                "by_market": {},
            }
            continue
        won = int((sub["status"] == "WON").sum())
        lost = int((sub["status"] == "LOST").sum())
        push = int((sub["status"] == "PUSH").sum())
        denom = max(won + lost, 1)
        tot_stake = float(sub["stake_amt"].sum())
        tot_pnl = float(sub["pnl_amt"].sum())
        by_mkt = {}
        for mkt in ("h2h", "spreads", "totals"):
            ms = sub[sub["market_type"] == mkt]
            if ms.empty:
                continue
            mw = int((ms["status"] == "WON").sum())
            ml = int((ms["status"] == "LOST").sum())
            mp = int((ms["status"] == "PUSH").sum())
            by_mkt[mkt] = {
                "n_bets": int(len(ms)),
                "won": mw,
                "lost": ml,
                "push": mp,
                "hit_rate_ex_push": round(mw / max(mw + ml, 1), 4),
                "total_pnl": round(float(ms["pnl_amt"].sum()), 2),
                "flat_roi": round(float(ms["pnl_amt"].sum()) / max(float(ms["stake_amt"].sum()), 1.0), 5),
            }
        summary[strat] = {
            "n_bets": int(len(sub)),
            "won": won,
            "lost": lost,
            "push": push,
            "hit_rate_ex_push": round(won / denom, 4),
            "total_pnl": round(tot_pnl, 2),
            "flat_roi": round(tot_pnl / max(tot_stake, 1.0), 5),
            "final_bankroll": round(float(initial_bankroll) + tot_pnl, 2),
            "by_market": by_mkt,
        }
    return summary


def settle_pending_with_espn_scores(
    conn: sqlite3.Connection,
    espn_results: list[dict[str, Any]],
    *,
    initial_bankroll: float = INITIAL_BANKROLL,
) -> int:
    """
    Settle any PENDING bets in `shadow_entertainment_ensemble_ledger` using free ESPN
    final score records (`{"home_team", "away_team", "home_score", "away_score"}`).
    Returns the number of newly settled rows.
    """
    from src.input.nba_schedule_sync import normalize_nba_team

    score_lookup: dict[tuple[str, str], tuple[int, int]] = {}
    for item in espn_results:
        h = normalize_nba_team(str(item.get("home_team", "")))
        a = normalize_nba_team(str(item.get("away_team", "")))
        if item.get("home_score") is not None and item.get("away_score") is not None:
            score_lookup[(h, a)] = (int(item["home_score"]), int(item["away_score"]))

    if not score_lookup:
        return 0

    pending = conn.execute(
        """
        SELECT bet_id, home_team, away_team, strategy, market_type, side, line_value, odds, stake_amt
        FROM shadow_entertainment_ensemble_ledger
        WHERE status = 'PENDING'
        ORDER BY tipoff_utc ASC, bet_id ASC
        """
    ).fetchall()

    settled_cnt = 0
    for bet_id, h_raw, a_raw, strat, mkt, side, lv, odds, stake in pending:
        key = (normalize_nba_team(str(h_raw)), normalize_nba_team(str(a_raw)))
        if key not in score_lookup:
            continue
        hs, aws = score_lookup[key]
        st = settle_bet_status(mkt, side, lv, hs, aws)
        pnl = 0.0 if st == "PUSH" else (float(stake) * (float(odds) - 1.0) if st == "WON" else -float(stake))
        prev_row = conn.execute(
            """
            SELECT bankroll_after FROM shadow_entertainment_ensemble_ledger
            WHERE strategy = ? AND bankroll_after IS NOT NULL
            ORDER BY bet_id DESC LIMIT 1
            """,
            (strat,),
        ).fetchone()
        prev_br = float(prev_row[0]) if prev_row is not None else float(initial_bankroll)
        conn.execute(
            """
            UPDATE shadow_entertainment_ensemble_ledger
            SET status = ?, pnl_amt = ?, bankroll_after = ?, home_score = ?, away_score = ?
            WHERE bet_id = ?
            """,
            (st, round(pnl, 2), round(prev_br + pnl, 2), hs, aws, int(bet_id)),
        )
        settled_cnt += 1
    conn.commit()
    return settled_cnt


# =============================================================================
# 4. Full 957-Game Historical Backtest & Review Pipeline
# =============================================================================


def run_entertainment_pipeline(
    *,
    output_dir: Path = OUTPUT_DIR,
    sandbox_db_path: Path = SANDBOX_DB_PATH,
    h2h_db: Path = HIST_H2H_DB,
    multi_db: Path = HIST_MULTI_DB,
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    matches, h2h_map, sp_map, tot_map = load_readonly_historical_dbs(h2h_db=h2h_db, multi_db=multi_db)
    logger.info("Loaded %d settled matches read-only.", len(matches))

    engine = RollingFundamentalEngine()
    records: list[dict[str, Any]] = []

    for r in matches.itertuples(index=False):
        mid = str(r.match_id)
        tip = r.tipoff_ts
        as_of = tip - pd.Timedelta(minutes=SLICE_MIN)
        season = str(r.season)

        # Strict causal: predict BEFORE updating with post-game score
        pred = engine.predict_pregame(
            home_team=str(r.home_team),
            away_team=str(r.away_team),
            tip_ts=tip,
            season=season,
        )

        h2h_snap = _extract_market_snapshot_t30(h2h_map.get(mid), "h2h", as_of)
        sp_snap = _extract_market_snapshot_t30(sp_map.get(mid), "spreads", as_of)
        tot_snap = _extract_market_snapshot_t30(tot_map.get(mid), "totals", as_of)

        sp_line = sp_snap["line"] if sp_snap else None
        tot_line = tot_snap["line"] if tot_snap else None
        sig_m_c = float(pred["sigma_margin_c"])
        sig_t_c = float(pred["sigma_total_c"])

        # Spreads probabilities (A / B / C with team volatility for C)
        if sp_line is not None:
            p_sp_a = margin_to_win_prob(pred["margin_elo"], sp_line, SPREAD_SIGMA_DEFAULT)
            p_sp_b = margin_to_win_prob(pred["margin_net"], sp_line, SPREAD_SIGMA_DEFAULT)
            p_sp_c = margin_to_win_prob(pred["margin_pyth"], sp_line, sig_m_c)
            cons_sp, _ = compute_vote_consensus((p_sp_a, p_sp_b, p_sp_c))
        else:
            p_sp_a = p_sp_b = p_sp_c = float("nan")
            cons_sp = 2

        # Totals probabilities (A=season avg, B=Home/Away EWM pace, C=last-15 EWM + team volatility)
        if tot_line is not None:
            p_tot_a = total_to_over_prob(pred["total_season"], tot_line, TOTAL_SIGMA_DEFAULT)
            p_tot_b = total_to_over_prob(pred["total_pace"], tot_line, TOTAL_SIGMA_DEFAULT)
            p_tot_c = total_to_over_prob(pred["total_last15"], tot_line, sig_t_c)
            cons_tot, _ = compute_vote_consensus((p_tot_a, p_tot_b, p_tot_c))
        else:
            p_tot_a = p_tot_b = p_tot_c = float("nan")
            cons_tot = 2

        cons_h2h, _ = compute_vote_consensus((pred["p_elo"], pred["p_net"], pred["p_pyth"]))

        hs, aws = int(r.home_score), int(r.away_score)
        records.append(
            {
                "match_id": mid,
                "season": season,
                "tipoff_utc": str(r.tipoff_utc),
                "home_team": str(r.home_team),
                "away_team": str(r.away_team),
                "home_score": hs,
                "away_score": aws,
                "actual_margin": hs - aws,
                "actual_total": hs + aws,
                "home_win": int(r.home_win),
                **pred,
                # H2H
                "p_h2h_A": pred["p_elo"],
                "p_h2h_B": pred["p_net"],
                "p_h2h_C": pred["p_pyth"],
                "p_h2h_sharp": h2h_snap["p_sharp"] if h2h_snap else float("nan"),
                "line_h2h": None,
                "fresh_soft_h2h": h2h_snap["fresh_soft"] if h2h_snap else [],
                "consensus_h2h": cons_h2h,
                # Spreads
                "p_spreads_A": p_sp_a,
                "p_spreads_B": p_sp_b,
                "p_spreads_C": p_sp_c,
                "p_spreads_sharp": sp_snap["p_sharp"] if sp_snap else float("nan"),
                "line_spreads": sp_line,
                "fresh_soft_spreads": sp_snap["fresh_soft"] if sp_snap else [],
                "consensus_spreads": cons_sp,
                # Totals
                "p_totals_A": p_tot_a,
                "p_totals_B": p_tot_b,
                "p_totals_C": p_tot_c,
                "p_totals_sharp": tot_snap["p_sharp"] if tot_snap else float("nan"),
                "line_totals": tot_line,
                "fresh_soft_totals": tot_snap["fresh_soft"] if tot_snap else [],
                "consensus_totals": cons_tot,
            }
        )

        # Post-game update strictly AFTER prediction
        engine.update_postgame(
            home_team=str(r.home_team),
            away_team=str(r.away_team),
            home_score=hs,
            away_score=aws,
            tip_ts=tip,
            season=season,
        )

    df = pd.DataFrame(records)
    n_total = len(df)
    p_h2h_d = np.full(n_total, np.nan)
    margin_d_arr = np.full(n_total, np.nan)
    total_d_arr = np.full(n_total, np.nan)

    # Expanding Walk-Forward Model D (fit ONLY on past indices < start)
    for start in range(WARMUP_GAMES, n_total, REFIT_STEP):
        end = min(start + REFIT_STEP, n_total)
        tr = df.iloc[:start]
        te = df.iloc[start:end]

        X_tr_h2h = np.column_stack([
            [_prob_to_logit(p) for p in tr["p_h2h_A"]],
            [_prob_to_logit(p) for p in tr["p_h2h_B"]],
            [_prob_to_logit(p) for p in tr["p_h2h_C"]],
        ])
        X_te_h2h = np.column_stack([
            [_prob_to_logit(p) for p in te["p_h2h_A"]],
            [_prob_to_logit(p) for p in te["p_h2h_B"]],
            [_prob_to_logit(p) for p in te["p_h2h_C"]],
        ])
        clf = LogisticRegression(C=0.2, max_iter=500)
        clf.fit(X_tr_h2h, tr["home_win"].to_numpy(dtype=int))
        p_h2h_d[start:end] = clf.predict_proba(X_te_h2h)[:, 1]

        X_tr_m = tr[["margin_elo", "margin_net", "margin_pyth"]].to_numpy(dtype=float)
        X_te_m = te[["margin_elo", "margin_net", "margin_pyth"]].to_numpy(dtype=float)
        reg_m = Ridge(alpha=50.0)
        reg_m.fit(X_tr_m, tr["actual_margin"].to_numpy(dtype=float))
        margin_d_arr[start:end] = reg_m.predict(X_te_m)

        X_tr_t = tr[["total_season", "total_pace", "total_last15"]].to_numpy(dtype=float)
        X_te_t = te[["total_season", "total_pace", "total_last15"]].to_numpy(dtype=float)
        reg_t = Ridge(alpha=50.0)
        reg_t.fit(X_tr_t, tr["actual_total"].to_numpy(dtype=float))
        total_d_arr[start:end] = reg_t.predict(X_te_t)

    df["p_h2h_D"] = p_h2h_d
    df["margin_D"] = margin_d_arr
    df["total_D"] = total_d_arr
    df["p_spreads_D"] = [
        margin_to_win_prob(m, lv, SPREAD_SIGMA_DEFAULT) if (np.isfinite(m) and lv is not None and np.isfinite(lv)) else float("nan")
        for m, lv in zip(df["margin_D"], df["line_spreads"])
    ]
    df["p_totals_D"] = [
        total_to_over_prob(t, lv, TOTAL_SIGMA_DEFAULT) if (np.isfinite(t) and lv is not None and np.isfinite(lv)) else float("nan")
        for t, lv in zip(df["total_D"], df["line_totals"])
    ]

    df_oos = df.iloc[WARMUP_GAMES:].copy().reset_index(drop=True)
    df_oos["summary_zh"] = [generate_plain_zh_summary(rec) for rec in df_oos.to_dict(orient="records")]

    # ---- Accuracy Leaderboard (A vs B vs C vs D + Sharp benchmark) & 3/3 Hit Rate ----
    leaderboard: dict[str, Any] = {}
    consensus_stats: dict[str, Any] = {}

    for mkt in ("h2h", "spreads", "totals"):
        if mkt == "h2h":
            valid = df_oos[df_oos["p_h2h_sharp"].notna()].copy()
            y_arr = valid["home_win"].to_numpy(dtype=float)
        elif mkt == "spreads":
            sub = df_oos[df_oos["line_spreads"].notna() & df_oos["p_spreads_sharp"].notna()].copy()
            diff = sub["actual_margin"].to_numpy(dtype=float) + sub["line_spreads"].to_numpy(dtype=float)
            valid = sub[np.abs(diff) > 1e-9].copy()
            y_arr = ((valid["actual_margin"].to_numpy(dtype=float) + valid["line_spreads"].to_numpy(dtype=float)) > 0).astype(float)
        else:
            sub = df_oos[df_oos["line_totals"].notna() & df_oos["p_totals_sharp"].notna()].copy()
            diff = sub["actual_total"].to_numpy(dtype=float) - sub["line_totals"].to_numpy(dtype=float)
            valid = sub[np.abs(diff) > 1e-9].copy()
            y_arr = ((valid["actual_total"].to_numpy(dtype=float) - valid["line_totals"].to_numpy(dtype=float)) > 0).astype(float)

        mkt_board: dict[str, Any] = {}
        for mkey, label in (
            ("A", "模型A (进阶Elo+体能)"),
            ("B", "模型B (主客拆分+节奏)"),
            ("C", "模型C (SOS毕达+波动率)"),
            ("D", "模型D (融合模型)"),
            ("sharp", "Pinnacle 市场基准"),
        ):
            p_arr = valid[f"p_{mkt}_{mkey}"].to_numpy(dtype=float)
            acc = float(np.mean((p_arr >= 0.5) == (y_arr >= 0.5)))
            ll = _logloss(y_arr, p_arr)
            mkt_board[mkey] = {
                "label": label,
                "n_non_push": int(len(valid)),
                "accuracy": round(acc, 4),
                "logloss": round(ll, 5),
            }
        leaderboard[mkt] = mkt_board

        # 3/3 Unanimous Consensus Hit Rate
        c3_mask = (valid[f"consensus_{mkt}"].to_numpy(dtype=int) == 3)
        c3_n = int(c3_mask.sum())
        c3_acc = float(np.mean((valid.loc[c3_mask, f"p_{mkt}_D"].to_numpy(dtype=float) >= 0.5) == (y_arr[c3_mask] >= 0.5))) if c3_n > 0 else 0.0
        consensus_stats[mkt] = {
            "n_unanimous_3of3": c3_n,
            "share_of_games": round(c3_n / max(len(valid), 1), 4),
            "hit_rate_3of3": round(c3_acc, 4),
        }

    # ---- Isolated Entertainment Ledger Settlement ----
    now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    all_bets: list[dict[str, Any]] = []
    scores_map: dict[str, tuple[int, int]] = {}
    for rec in df_oos.to_dict(orient="records"):
        scores_map[str(rec["match_id"])] = (int(rec["home_score"]), int(rec["away_score"]))
        all_bets.extend(build_entertainment_bets_for_row(rec, now_utc))

    conn_sb = init_entertainment_sandbox_db(sandbox_db_path)
    try:
        ledger_summary = write_and_settle_entertainment_ledger(
            conn_sb,
            all_bets,
            scores_map,
            reset_table=True,
            initial_bankroll=INITIAL_BANKROLL,
        )
        df_led_export = pd.read_sql_query(
            "SELECT * FROM shadow_entertainment_ensemble_ledger ORDER BY tipoff_utc ASC, bet_id ASC",
            conn_sb,
        )
    finally:
        conn_sb.close()

    # Export CSVs
    df_led_export.to_csv(output_dir / "entertainment_ledger.csv", index=False, encoding="utf-8-sig")

    latest_cols = [
        "match_id", "tipoff_utc", "away_team", "home_team", "away_score", "home_score",
        "b2b_away", "three_in_4_away", "road_trip_away", "b2b_home", "three_in_4_home",
        "p_h2h_A", "p_h2h_B", "p_h2h_C", "p_h2h_D", "p_h2h_sharp", "consensus_h2h",
        "line_spreads", "margin_elo", "margin_net", "margin_pyth", "margin_D", "consensus_spreads",
        "line_totals", "total_season", "total_pace", "total_last15", "total_D", "consensus_totals",
        "summary_zh",
    ]
    latest_df = df_oos[latest_cols].tail(50).copy()
    latest_df.to_csv(output_dir / "match_predictions_latest.csv", index=False, encoding="utf-8-sig")

    # Build JSON report
    report = {
        "generated_utc": now_utc,
        "total_matches": int(n_total),
        "warmup_games": WARMUP_GAMES,
        "oos_games": int(len(df_oos)),
        "initial_bankroll": INITIAL_BANKROLL,
        "flat_stake": FLAT_STAKE,
        "leaderboard": leaderboard,
        "consensus_3of3_stats": consensus_stats,
        "entertainment_ledger_summary": ledger_summary,
        "latest_matches_preview": latest_df.tail(15).to_dict(orient="records"),
    }
    (output_dir / "entertainment_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    # Build Markdown review report
    md_lines = [
        "# 🏀 NBA 简易多模型交叉预测与娱乐复盘报告",
        "",
        f"- **生成时间 (UTC)**：{now_utc}",
        f"- **样本范围**：全量 {n_total} 场（前 {WARMUP_GAMES} 场冷启动预热 + 后 {len(df_oos)} 场严格样本外 OOS）",
        f"- **独立娱乐本金**：{INITIAL_BANKROLL:,.0f} 元（平推 {FLAT_STAKE:.0f} 元/单，整数盘 Push 退本计 0，物理隔离库）",
        "",
        "## 1. 猜对率排行榜（模型 A vs B vs C vs D vs Pinnacle 基准）",
        "",
        "| 赛道 | 模型 A (进阶Elo+体能) | 模型 B (主客拆分+节奏) | 模型 C (SOS毕达+波动率) | 模型 D (融合模型) | Pinnacle 基准 | 3/3 全票一致命中率 |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    mkt_zh = {"h2h": "独赢 (H2H)", "spreads": "让分 (Spreads)", "totals": "大小分 (Totals)"}
    for mkt in ("h2h", "spreads", "totals"):
        lb = leaderboard[mkt]
        cs = consensus_stats[mkt]
        md_lines.append(
            f"| {mkt_zh[mkt]} | {lb['A']['accuracy']*100:.1f}% | {lb['B']['accuracy']*100:.1f}% | "
            f"{lb['C']['accuracy']*100:.1f}% | **{lb['D']['accuracy']*100:.1f}%** | "
            f"{lb['sharp']['accuracy']*100:.1f}% | {cs['hit_rate_3of3']*100:.1f}% ({cs['n_unanimous_3of3']}场) |"
        )

    md_lines += [
        "",
        "## 2. 娱乐模拟账户盈亏汇总（独立 10,000 元本金）",
        "",
        "| 娱乐策略 | 总单数 | 胜/负/走 | 胜率(去走盘) | 累计盈亏 (元) | 平推 ROI | 期末净值 (元) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    strat_zh = {
        "CONSENSUS_3OF3": "策略1：3/3 全票共识精选（H2H≥60% / S&T≥2.0分）",
        "MODEL_D_MAIN": "策略2：模型 D 全赛程综合主推",
    }
    for strat in ("CONSENSUS_3OF3", "MODEL_D_MAIN"):
        s = ledger_summary[strat]
        md_lines.append(
            f"| {strat_zh[strat]} | {s['n_bets']} | {s['won']}/{s['lost']}/{s['push']} | "
            f"{s['hit_rate_ex_push']*100:.1f}% | {s['total_pnl']:+,.2f} | "
            f"{s['flat_roi']*100:+.2f}% | {s['final_bankroll']:,.2f} |"
        )

    md_lines += ["", "## 3. 最近 10 场交叉对比与大白话归因样例", ""]
    for rec in latest_df.tail(10).to_dict(orient="records"):
        h_zh = to_chinese_team_name(str(rec["home_team"]))
        a_zh = to_chinese_team_name(str(rec["away_team"]))
        md_lines.append(
            f"- **{str(rec['tipoff_utc'])[:10]} {a_zh} @ {h_zh}**（终场 {int(rec['away_score'])}-{int(rec['home_score'])}）：{rec['summary_zh']}"
        )

    (output_dir / "entertainment_report.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    logger.info("Entertainment pipeline complete. Reports written to %s", output_dir)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="NBA Simple Multi-Model Entertainment Pipeline")
    parser.parse_args()
    rep = run_entertainment_pipeline()
    print(json.dumps({
        "oos_games": rep["oos_games"],
        "leaderboard": rep["leaderboard"],
        "consensus_3of3_stats": rep["consensus_3of3_stats"],
        "entertainment_ledger_summary": rep["entertainment_ledger_summary"],
    }, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
