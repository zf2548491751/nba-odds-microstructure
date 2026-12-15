"""
src/output/dashboard_app.py — NBA 纯赔率微结构量化监控看板（清新浅色 · 零心算极简投注版）

4 个固定监控页签（严格遵守 AI_AGENT_SPEC v2.0 Section 3.2）：
  1. ⚡ 极简投注面板（总状态红绿灯 + TRIGGER_BET 极简绿卡 + 实时底线赔率与一键记账）
  2. 💰 纸面资金曲线与 CLV（虚拟净值 + 50/100 场滑动 CLV + 强队/冷门分组对比）
  3. 🛡️ 风控铁锁与渠道状态（安全锁卡片 + EV/CLV 散点）
  4. 🧪 模型体检与回测报告（4 项准入门禁成绩单 + 特征 PSI）

启动方式：直接运行 main.py 或双击 打开实时网页看板.bat
"""
from __future__ import annotations

import json
import math
import sqlite3
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from scripts.run_live_scanner import filter_latest_poll_online_quotes
from src.input.cleaner import sanitize_snapshots
from src.input.db_manager import (
    DEFAULT_DB_PATH,
    DEFAULT_SETTINGS_PATH,
    get_connection,
    init_db,
    load_settings,
)
from src.input.devig import devig_two_way
from src.input.nba_schedule_sync import to_chinese_team_name
from src.input.odds_collector import parse_utc_iso, to_utc_iso
from src.input.sporttery_client import (
    build_manual_sporttery_match,
    evaluate_sporttery_signal,
    fetch_sporttery_nba_matches,
)
from src.output.decision_engine import decide_signal
from src.output.ledger_and_risk import (
    get_daily_exposure_pct,
    get_rolling_clv,
    get_rolling_drawdown,
    has_bet_for_match,
    record_prediction_and_paper_bet,
)
from src.output.pricing_adapter import MicrostructurePricingAdapter
from src.output.shadow_ledger import (
    SPORTTERY_INITIAL_BANKROLL,
    ST_PROXY_INITIAL_BANKROLL,
    ensure_shadow_tables,
    evaluate_sporttery_legs,
    log_st_proxy_slippage,
    record_sporttery_tickets,
)
from src.process.microstructure import build_features

BJ_TZ = timezone(timedelta(hours=8))

st.set_page_config(
    page_title="NBA 极简量化投注台",
    page_icon="🏀",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# 清新浅色极简交易台样式
# ---------------------------------------------------------------------------
st.markdown(
    """
    <style>
    .stApp {
        background-color: #f5f7fb;
        color: #1e293b;
        font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "Microsoft YaHei", sans-serif;
    }
    section[data-testid="stSidebar"] {
        background-color: #ffffff;
        border-right: 1px solid #e2e8f0;
    }
    /* 总状态红绿灯横幅 */
    .status-normal {
        background: linear-gradient(135deg, #ecfdf5 0%, #f0fdf4 100%);
        border: 2px solid #10b981;
        border-radius: 14px;
        padding: 16px 22px;
        margin-bottom: 16px;
        display: flex;
        justify-content: space-between;
        align-items: center;
        flex-wrap: wrap;
        gap: 12px;
        box-shadow: 0 4px 14px rgba(16, 185, 129, 0.10);
    }
    .status-halt {
        background: linear-gradient(135deg, #fef2f2 0%, #fff1f2 100%);
        border: 2px solid #ef4444;
        border-radius: 14px;
        padding: 16px 22px;
        margin-bottom: 16px;
        box-shadow: 0 4px 14px rgba(239, 68, 68, 0.12);
    }
    .status-title-green { font-size: 1.25rem; font-weight: 800; color: #065f46; }
    .status-title-red   { font-size: 1.25rem; font-weight: 800; color: #991b1b; }
    .status-sub         { font-size: 0.88rem; color: #475569; margin-top: 3px; }
    .status-badge-cap {
        background: #ffffff;
        border: 1px solid #a7f3d0;
        border-radius: 10px;
        padding: 8px 16px;
        font-weight: 700;
        color: #047857;
        font-size: 1.0rem;
    }

    /* 极简绿卡 */
    .green-card-header {
        background: linear-gradient(135deg, #f0fdf4 0%, #ffffff 100%);
        border-left: 5px solid #10b981;
        border-radius: 10px;
        padding: 12px 16px;
        margin-bottom: 10px;
    }
    .gc-match { font-size: 1.15rem; font-weight: 800; color: #0f172a; }
    .gc-meta  { font-size: 0.84rem; color: #64748b; margin-top: 2px; }
    .floor-box {
        background: #fffbeb;
        border: 1px solid #f59e0b;
        border-radius: 8px;
        padding: 8px 12px;
        font-size: 0.92rem;
        color: #92400e;
        font-weight: 700;
        margin-bottom: 8px;
    }
    .warn-below-floor {
        background: #fef2f2;
        border: 1px solid #ef4444;
        border-radius: 8px;
        padding: 8px 12px;
        font-size: 0.88rem;
        color: #b91c1c;
        font-weight: 700;
        margin: 6px 0;
    }
    .ok-live-calc {
        background: #ecfdf5;
        border: 1px solid #10b981;
        border-radius: 8px;
        padding: 8px 12px;
        font-size: 0.90rem;
        color: #065f46;
        font-weight: 700;
        margin: 6px 0;
    }

    /* KPI 与规则卡片 */
    .kpi-card {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 12px;
        padding: 14px 16px;
        height: 100%;
        box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
    }
    .kpi-label { font-size: 0.82rem; color: #64748b; margin-bottom: 6px; font-weight: 600; }
    .kpi-value { font-size: 1.45rem; font-weight: 800; color: #0f172a; line-height: 1.2; }
    .kpi-hint  { font-size: 0.76rem; color: #64748b; margin-top: 5px; }
    .explain-box {
        background: #f0f9ff;
        border-left: 4px solid #2563eb;
        border-radius: 0 10px 10px 0;
        padding: 11px 15px;
        margin-bottom: 14px;
        font-size: 0.88rem;
        color: #1e293b;
        line-height: 1.55;
    }
    .tip-strip {
        background: #fffbeb;
        border: 1px solid #fde68a;
        border-radius: 10px;
        padding: 10px 14px;
        margin-top: 8px;
        font-size: 0.84rem;
        color: #92400e;
    }
    .rule-card {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 12px;
        padding: 16px 18px;
        margin-bottom: 12px;
    }
    .rule-title { font-size: 1.0rem; font-weight: 700; color: #0f172a; margin-bottom: 10px; }
    .rule-item {
        font-size: 0.88rem; color: #334155; padding: 7px 0;
        border-bottom: 1px dashed #e2e8f0; display: flex; justify-content: space-between;
    }
    .rule-item:last-child { border-bottom: none; }
    .rule-val { font-weight: 700; color: #2563eb; }
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px; background: #ffffff; padding: 6px; border-radius: 12px; border: 1px solid #e2e8f0;
    }
    .stTabs [data-baseweb="tab"] { border-radius: 8px; padding: 8px 16px; color: #64748b; font-weight: 600; }
    .stTabs [aria-selected="true"] { background: #eff6ff !important; color: #1d4ed8 !important; }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# 常量与工具函数
# ---------------------------------------------------------------------------
TIER_LABELS = {
    "sharp": "🏦 基准盘 (Sharp)",
    "soft": "🛒 娱乐盘 (Soft)",
    "target": "🎯 执行盘 (Target)",
}
MARKET_LABELS = {"h2h": "胜负盘", "spreads": "让分盘", "totals": "大小分"}
STATUS_LABELS = {"OPEN": "⏳ 待开奖", "WON": "✅ 赢盘", "LOST": "❌ 输盘", "PUSH": "➖ 走水", "VOID": "🚫 作废"}


def _ensure_skipped_table(conn: sqlite3.Connection) -> None:
    """Create dedicated skipped_signals table for slippage-loss tracking (keeps paper_ledger DDL pure)."""
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS skipped_signals (
            skip_id      INTEGER PRIMARY KEY AUTOINCREMENT,
            match_id     TEXT NOT NULL,
            skipped_utc  TEXT NOT NULL,
            side         TEXT NOT NULL,
            target_book  TEXT NOT NULL,
            p_model      REAL NOT NULL,
            odds_alert   REAL NOT NULL,
            odds_actual  REAL,
            ev_alert     REAL NOT NULL,
            ev_actual    REAL,
            status       TEXT NOT NULL DEFAULT 'SKIPPED',
            reason       TEXT
        );
        """
    )
    conn.commit()


def _record_skipped_signal(
    conn: sqlite3.Connection,
    *,
    match_id: str,
    side: str,
    target_book: str,
    p_model: float,
    odds_alert: float,
    odds_actual: float,
    ev_alert: float,
    ev_actual: float,
    reason: str = "manual_skip",
) -> None:
    _ensure_skipped_table(conn)
    with conn:
        conn.execute(
            """
            INSERT INTO skipped_signals (
                match_id, skipped_utc, side, target_book, p_model,
                odds_alert, odds_actual, ev_alert, ev_actual, status, reason
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'SKIPPED', ?)
            """,
            (
                match_id,
                to_utc_iso(datetime.now(timezone.utc)),
                side,
                target_book,
                float(p_model),
                float(odds_alert),
                float(odds_actual),
                float(ev_alert),
                float(ev_actual),
                reason,
            ),
        )


def _get_skipped_match_ids(conn: sqlite3.Connection) -> set[str]:
    _ensure_skipped_table(conn)
    rows = conn.execute("SELECT DISTINCT match_id FROM skipped_signals").fetchall()
    return {str(r[0]) for r in rows}


def _utc_to_bj_str(ts_val: Any) -> str:
    if pd.isna(ts_val) or not ts_val:
        return "—"
    try:
        dt = pd.Timestamp(ts_val)
        if dt.tzinfo is None:
            dt = dt.tz_localize("UTC")
        return dt.tz_convert(BJ_TZ).strftime("%m-%d %H:%M")
    except Exception:
        return str(ts_val)


def _format_countdown(mins: float) -> str:
    if pd.isna(mins):
        return "—"
    m = int(round(float(mins)))
    if m <= 0:
        return "已开赛"
    if m >= 1440:
        return f"还有 {m // 1440} 天 {(m % 1440) // 60} 小时"
    if m >= 60:
        return f"还有 {m // 60} 小时 {m % 60} 分"
    return f"还有 {m} 分钟"


def _safe_devig(oh: float, oa: float) -> tuple[float, float]:
    try:
        dv = devig_two_way(float(oh), float(oa))
        return dv["p_power"], dv["vig"]
    except Exception:
        return np.nan, np.nan


def _kpi_card(col, label: str, value: str, hint: str) -> None:
    col.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
            <div class="kpi-hint">{hint}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _load_dashboard_data(
    db_path: Path,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    init_db(db_path)
    conn = get_connection(db_path)
    try:
        _ensure_skipped_table(conn)
        ensure_shadow_tables(conn)
        matches = pd.read_sql_query("SELECT * FROM matches ORDER BY tipoff_utc ASC", conn)
        snaps = pd.read_sql_query(
            "SELECT * FROM odds_snapshots ORDER BY captured_utc ASC LIMIT 10000", conn
        )
        ledger = pd.read_sql_query("SELECT * FROM paper_ledger ORDER BY bet_id ASC", conn)
        clv = pd.read_sql_query("SELECT * FROM clv_settlements ORDER BY bet_id ASC", conn)
        skipped = pd.read_sql_query("SELECT * FROM skipped_signals ORDER BY skip_id DESC LIMIT 200", conn)
        shadow = pd.read_sql_query("SELECT * FROM shadow_daily_ledger ORDER BY tipoff_utc DESC, tier ASC", conn)
    finally:
        conn.close()
    return matches, snaps, ledger, clv, skipped, shadow


def _evaluate_upcoming_candidates(
    matches_df: pd.DataFrame,
    snaps_df: pd.DataFrame,
    cfg: dict[str, Any],
    *,
    bankroll: float,
    daily_used: float,
    rolling_dd: float,
    rolling_clv_strict: float,
    already_bet_ids: set[str],
    skipped_ids: set[str],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """
    Evaluate all upcoming pre-game NBA matches using the exact same pricing_adapter + decision_engine.
    Splits results into:
      - trigger_cards: action == "TRIGGER_BET" and not yet bet/skipped
      - watch_rows:    all other upcoming games (NO_BET / already bet / skipped / dirty EV)
    """
    trigger_cards: list[dict[str, Any]] = []
    watch_rows: list[dict[str, Any]] = []

    if matches_df.empty or snaps_df.empty:
        return trigger_cards, watch_rows

    now_dt = datetime.now(timezone.utc)
    now_ts = pd.Timestamp(now_dt)
    adapter = MicrostructurePricingAdapter(feature_fn=build_features, booster=None, temp_alpha=1.0)
    lv = cfg["channel_execution"]["low_vig_params"]
    min_ev = float(lv["min_ev"])

    snaps_clean = sanitize_snapshots(snaps_df)
    h2h_all = snaps_clean[snaps_clean["market_type"] == "h2h"]
    if h2h_all.empty:
        return trigger_cards, watch_rows

    grouped = {mid: grp for mid, grp in h2h_all.groupby("match_id", sort=False)}

    for m in matches_df.itertuples(index=False):
        try:
            tip_dt = parse_utc_iso(str(m.tipoff_utc))
        except Exception:
            continue
        mtt = (tip_dt - now_dt).total_seconds() / 60.0
        if mtt <= 0.0:
            continue

        g = grouped.get(m.match_id)
        if g is None or g.empty:
            continue

        # Live-Batch Anti-Dead-Quote Lock: ONLY quotes present in the latest valid poll batch
        latest_books = filter_latest_poll_online_quotes(g, tolerance_sec=120.0)
        df_sharp = latest_books[latest_books["book_tier"] == "sharp"]
        if df_sharp.empty:
            continue
        pin = df_sharp[df_sharp["bookmaker"] == "pinnacle"]
        sharp_row = (pin if not pin.empty else df_sharp).iloc[-1]

        pred = adapter.predict_home_prob(
            g,
            as_of_utc=now_ts,
            sharp_odds_h=float(sharp_row["odds_home"]),
            sharp_odds_a=float(sharp_row["odds_away"]),
        )
        p_home = float(pred["p_final"])
        p_away = 1.0 - p_home

        # Find best available quote across ONLINE soft/target books (fallback to sharp if none online)
        soft_books = latest_books[latest_books["book_tier"].isin(["soft", "target"])]
        pool = soft_books if not soft_books.empty else latest_books

        best_h_row = pool.loc[pool["odds_home"].idxmax()]
        best_a_row = pool.loc[pool["odds_away"].idxmax()]

        dev_h = int(((p_home * soft_books["odds_home"] - 1.0) >= min_ev).sum()) if not soft_books.empty else 0
        dev_a = int(((p_away * soft_books["odds_away"] - 1.0) >= min_ev).sum()) if not soft_books.empty else 0

        cand_h = ("home", p_home, float(pred["p_sharp"]), float(best_h_row["odds_home"]), str(best_h_row["bookmaker"]), dev_h)
        cand_a = ("away", p_away, 1.0 - float(pred["p_sharp"]), float(best_a_row["odds_away"]), str(best_a_row["bookmaker"]), dev_a)
        side, p_side, p_sharp_side, odds_alert, tgt_book, soft_dev = max(
            [cand_h, cand_a], key=lambda x: x[1] * x[3] - 1.0
        )

        dec = decide_signal(
            p_model=p_side,
            p_sharp=p_sharp_side,
            odds_target=odds_alert,
            bankroll=bankroll,
            daily_used_pct=daily_used,
            rolling_dd=rolling_dd,
            rolling_100_clv=rolling_clv_strict,
            cfg=cfg,
            micro_diag={"soft_deviating_count": soft_dev},
        )

        floor_odds = math.ceil(((1.0 + min_ev) / max(p_side, 1e-6)) * 100.0) / 100.0

        item = {
            "match_id": str(m.match_id),
            "tipoff_utc": str(m.tipoff_utc),
            "mins_to_tipoff": mtt,
            "matchup_zh": str(m.matchup_zh),
            "side": side,
            "side_zh": "主胜" if side == "home" else "客胜",
            "target_book": tgt_book,
            "p_final": p_side,
            "p_sharp": p_sharp_side,
            "p_final_home": p_home,
            "p_power": float(pred["p_power"]),
            "p_shin": float(pred["p_shin"]),
            "shin_z": float(pred["shin_z"]),
            "residual_logit": float(pred["residual_logit"]),
            "temp_alpha": float(pred["temp_alpha"]),
            "model_version": str(pred["model_version"]),
            "odds_alert": odds_alert,
            "floor_odds": floor_odds,
            "soft_dev": soft_dev,
            "decision": dec,
        }

        if m.match_id in already_bet_ids:
            item["note"] = "✅ 已记账（防重复）"
            watch_rows.append(item)
        elif m.match_id in skipped_ids:
            item["note"] = "⏭️ 已手动放弃"
            watch_rows.append(item)
        elif dec["action"] == "TRIGGER_BET":
            trigger_cards.append(item)
        else:
            item["note"] = dec["action"]
            watch_rows.append(item)

    return trigger_cards, watch_rows


# ---------------------------------------------------------------------------
# 主界面
# ---------------------------------------------------------------------------
def main() -> None:
    cfg = load_settings(DEFAULT_SETTINGS_PATH)
    db_path = Path(cfg.get("database", {}).get("path", DEFAULT_DB_PATH))
    safety = cfg.get("execution_safety", {})
    rc = cfg.get("risk_controls", {})
    ch = cfg.get("channel_execution", {})
    lv = ch.get("low_vig_params", {})

    paper_flag = bool(safety.get("paper_trading", True))
    booster_flag = bool(safety.get("use_residual_booster", False))
    bankroll = float(safety.get("bankroll_usd", 10000.0))
    now_bj = datetime.now(BJ_TZ).strftime("%Y-%m-%d %H:%M:%S")

    matches_df, snaps_df, ledger_df, clv_df, skipped_df, shadow_df = _load_dashboard_data(db_path)

    if not matches_df.empty:
        matches_df["home_zh"] = matches_df["home_team"].apply(to_chinese_team_name)
        matches_df["away_zh"] = matches_df["away_team"].apply(to_chinese_team_name)
        matches_df["matchup_zh"] = matches_df["away_zh"] + "（客） @ " + matches_df["home_zh"] + "（主）"

    conn = get_connection(db_path)
    try:
        today_utc = pd.Timestamp.utcnow().strftime("%Y-%m-%d")
        daily_used = get_daily_exposure_pct(conn, today_utc)
        rolling_dd = get_rolling_drawdown(conn, bankroll)
        rolling_clv_strict = get_rolling_clv(conn, window=100, min_samples=100)
        rolling_clv_disp = get_rolling_clv(conn, window=100, min_samples=1)
        skipped_ids = _get_skipped_match_ids(conn)
    finally:
        conn.close()

    already_bet_ids = (
        set(ledger_df.loc[ledger_df["status"] != "VOID", "match_id"].astype(str).tolist())
        if not ledger_df.empty
        else set()
    )

    max_daily = float(rc.get("max_daily_exposure_pct", 0.08))
    rem_daily = max(0.0, max_daily - daily_used)
    is_halted = (rolling_dd >= float(rc.get("halt_max_drawdown", 0.15))) or (
        rolling_clv_strict < float(rc.get("halt_rolling_100_clv", 0.0))
    )

    # ---- 侧边栏：一键刷新 + 简洁小贴士 ----
    with st.sidebar:
        st.markdown("### 🎛️ 快捷操作")
        if st.button("🔄 立即刷新最新盘口", width="stretch", type="primary"):
            st.rerun()
        st.caption(f"北京时间：{now_bj}")
        st.caption(f"模式：{'🧪 纯纸面模拟盘' if paper_flag else '⚠️ 实盘'} ｜ {'🛡️ 基准去水回退' if not booster_flag else '🚀 LightGBM'}")
        st.divider()

        st.markdown("### 💡 极简 3 步操作")
        st.info(
            "1. 看顶部状态栏：**绿灯 NORMAL** 才能出手，**红灯熔断**自动锁死。\n\n"
            "2. 只盯首页置顶的 **极简绿卡**：核对**最低底线赔率**，把实际看到的赔率填进输入框。\n\n"
            "3. 依然绿色就点 **[已下单，一键记账]**；变红低于底线就点 **[放弃记录]**。"
        )
        with st.expander("📖 名词速查（EV / CLV / 1/8 凯利）"):
            st.markdown(
                "- **最低底线赔率**：`ceil((1 + min_ev) / 胜率)`，低于这个赔率长期必亏，直接放弃。\n"
                "- **EV**：预期正收益；**CLV**：下单价 vs 收盘价优势。\n"
                "- **1/8 凯利**：防爆仓微仓位，单场上限 1.5%、单日上限 8.0%。"
            )

    # ---- 顶部总状态栏（绿灯 NORMAL vs 红灯 HALT_CIRCUIT_BREAKER） ----
    if is_halted:
        st.markdown(
            f"""
            <div class="status-halt">
                <div class="status-title-red">🔴 HALT_CIRCUIT_BREAKER — 系统已触发硬熔断停机</div>
                <div class="status-sub">
                    当前滚动回撤 <b>{rolling_dd*100:.2f}%</b>（熔断线 {rc.get('halt_max_drawdown', 0.15)*100:.0f}%）｜
                    近 100 场 CLV <b>{rolling_clv_strict*100:+.2f}%</b>（熔断线 &lt; 0%）。
                    所有下单与一键记账按钮已自动隐藏锁定！
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            f"""
            <div class="status-normal">
                <div>
                    <div class="status-title-green">🟢 NORMAL — 系统风控正常（{'纯纸面模拟盘' if paper_flag else '实盘'}）</div>
                    <div class="status-sub">
                        虚拟本金 ${bankroll:,.0f} ｜ 今日已用敞口 {daily_used*100:.2f}% / {max_daily*100:.1f}% ｜
                        当前回撤 {rolling_dd*100:.2f}% ｜ 最高赔率锁 ≤ {lv.get('max_odds', 3.0):.2f}
                    </div>
                </div>
                <div class="status-badge-cap">
                    今日剩余可用仓位：{rem_daily*100:.2f}%（约 ${rem_daily*bankroll:,.0f}）
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # ---- 8 个核心监控页签 ----
    tab1, tab2, tab3, tab4, tab5, tab6, tab7, tab8 = st.tabs(
        [
            "⚡ 极简投注面板",
            "💰 纸面账本与 CLV",
            "🎨 分层复盘（🟢绿 / 🔵蓝 / 🟣紫）",
            "🛡️ 风控铁锁与散点",
            "🧪 模型体检与回测",
            "📐 让分/大小分模拟",
            "🎟️ 竞彩22点模拟",
            "🏀 趣味交叉预测",
        ]
    )

    # =========================================================================
    # TAB 1: 零心算、一键记账极简投注面板
    # =========================================================================
    with tab1:
        trigger_cards, watch_rows = _evaluate_upcoming_candidates(
            matches_df,
            snaps_df,
            cfg,
            bankroll=bankroll,
            daily_used=daily_used,
            rolling_dd=rolling_dd,
            rolling_clv_strict=rolling_clv_strict,
            already_bet_ids=already_bet_ids,
            skipped_ids=skipped_ids,
        )

        st.markdown(f"### 🎯 当前可出手绿卡（共 {len(trigger_cards)} 场）")

        if is_halted:
            st.error("🔴 系统处于 HALT_CIRCUIT_BREAKER 熔断状态，全部下单卡片已锁定隐藏。")
        elif not trigger_cards:
            st.success(
                "✅ 当前没有达到出手门槛的绿卡机会（系统已自动过滤全部低 EV / 高赔率 / 单机构假信号）。无需操作，安心等待即可。"
            )
        else:
            min_ev = float(lv.get("min_ev", 0.02))
            max_odds = float(lv.get("max_odds", 3.00))
            dirty_ev = float(lv.get("max_ev_dirty_guard", 0.15))

            for card in trigger_cards:
                mid = card["match_id"]
                with st.container(border=True):
                    st.markdown(
                        f"""
                        <div class="green-card-header">
                            <div class="gc-match">🏀 {card['matchup_zh']} &nbsp;｜&nbsp; 推荐方向：【{card['side_zh']}】</div>
                            <div class="gc-meta">
                                开赛（北京）：{_utc_to_bj_str(card['tipoff_utc'])}（{_format_countdown(card['mins_to_tipoff'])}）
                                ｜ 参考机构：{card['target_book'].upper()} ｜ 模型胜率：{card['p_final']*100:.1f}%
                                ｜ 报警赔率：{card['odds_alert']:.2f} ｜ 软盘共振：{card['soft_dev']} 家
                            </div>
                        </div>
                        <div class="floor-box">
                            🚨 最低底线赔率：{card['floor_odds']:.2f}（低于 {card['floor_odds']:.2f} 直接放弃，绝不追低！）
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

                    c_in, c_res = st.columns([1.0, 1.8])
                    actual_odds = c_in.number_input(
                        "实际成交赔率（可直接改）",
                        min_value=1.01,
                        max_value=20.00,
                        value=round(float(card["odds_alert"]), 2),
                        step=0.01,
                        key=f"actual_odds_{mid}",
                    )

                    live_ev = card["p_final"] * actual_odds - 1.0
                    live_dec = decide_signal(
                        p_model=card["p_final"],
                        p_sharp=card["p_sharp"],
                        odds_target=actual_odds,
                        bankroll=bankroll,
                        daily_used_pct=daily_used,
                        rolling_dd=rolling_dd,
                        rolling_100_clv=rolling_clv_strict,
                        cfg=cfg,
                        micro_diag={"soft_deviating_count": card["soft_dev"]},
                    )

                    invalid_now = (
                        (live_ev < min_ev)
                        or (actual_odds > max_odds)
                        or (live_ev > dirty_ev)
                        or (live_dec["action"] != "TRIGGER_BET")
                    )

                    with c_res:
                        if invalid_now:
                            reason_txt = (
                                f"超过最高赔率 {max_odds:.2f}"
                                if actual_odds > max_odds
                                else (
                                    f"EV={live_ev*100:+.2f}% > 15% 疑似脏数据"
                                    if live_ev > dirty_ev
                                    else f"当前 EV={live_ev*100:+.2f}% < 最低门槛 {min_ev*100:.1f}%"
                                )
                            )
                            st.markdown(
                                f'<div class="warn-below-floor">🔴 低于底线，建议放弃（{reason_txt}）</div>',
                                unsafe_allow_html=True,
                            )
                        else:
                            st.markdown(
                                f'<div class="ok-live-calc">'
                                f'✅ 实时 EV：{live_ev*100:+.2f}% &nbsp;｜&nbsp; '
                                f'1/8 凯利建议仓位：{live_dec["stake_pct"]*100:.2f}% &nbsp;｜&nbsp; '
                                f'建议金额：${live_dec["stake_amt"]:,.2f}'
                                f"</div>",
                                unsafe_allow_html=True,
                            )

                    b1, b2, _ = st.columns([1.2, 1.0, 2.0])
                    if b1.button(
                        "✅ 已下单，一键记账",
                        key=f"btn_bet_{mid}",
                        type="primary",
                        disabled=invalid_now,
                        width="stretch",
                    ):
                        now_iso = to_utc_iso(datetime.now(timezone.utc))
                        pred_row = {
                            "match_id": mid,
                            "decision_utc": now_iso,
                            "mins_to_tipoff": card["mins_to_tipoff"],
                            "model_version": card["model_version"],
                            "p_sharp_power": card["p_power"],
                            "p_sharp_shin": card["p_shin"],
                            "shin_z": card["shin_z"],
                            "residual_logit": card["residual_logit"],
                            "temp_alpha": card["temp_alpha"],
                            "p_final_home": card["p_final_home"],
                        }
                        bet_row = {
                            "match_id": mid,
                            "placed_utc": now_iso,
                            "channel_mode": ch.get("mode", "low_vig_ev"),
                            "target_book": card["target_book"],
                            "market_type": "h2h",
                            "side": card["side"],
                            "p_model": card["p_final"],
                            "odds_alert": card["odds_alert"],
                            "odds_executed": actual_odds,
                            "ev_alert": live_ev,
                            "stake_pct": live_dec["stake_pct"],
                            "stake_amt": live_dec["stake_amt"],
                            "status": "OPEN",
                            "pnl_amt": None,
                        }
                        wconn = get_connection(db_path)
                        try:
                            record_prediction_and_paper_bet(
                                wconn,
                                pred_row,
                                bet_row,
                                one_bet_per_match=bool(rc.get("one_bet_per_match", True)),
                            )
                        finally:
                            wconn.close()
                        st.toast(f"✅ 已记账：{card['matchup_zh']} {card['side_zh']} @ {actual_odds:.2f}")
                        st.rerun()

                    if b2.button(
                        "⏭️ 放弃记录",
                        key=f"btn_skip_{mid}",
                        width="stretch",
                    ):
                        wconn = get_connection(db_path)
                        try:
                            _record_skipped_signal(
                                wconn,
                                match_id=mid,
                                side=card["side"],
                                target_book=card["target_book"],
                                p_model=card["p_final"],
                                odds_alert=card["odds_alert"],
                                odds_actual=actual_odds,
                                ev_alert=float(card["decision"]["ev"]),
                                ev_actual=live_ev,
                                reason="below_floor_slippage" if invalid_now else "manual_skip",
                            )
                        finally:
                            wconn.close()
                        st.toast(f"⏭️ 已记录为 SKIPPED：{card['matchup_zh']}")
                        st.rerun()

        st.markdown("<div style='height:10px'></div>", unsafe_allow_html=True)

        # ---- 折叠区 1：全部观望 / 未达标场次 ----
        with st.expander(f"👀 查看全部观望场次（共 {len(watch_rows)} 场，默认折叠防干扰）", expanded=False):
            if not watch_rows:
                st.caption("当前暂无其他即将开赛的 NBA 观望场次。")
            else:
                w_tbl = pd.DataFrame(
                    [
                        {
                            "开赛(北京)": _utc_to_bj_str(w["tipoff_utc"]),
                            "距开赛": _format_countdown(w["mins_to_tipoff"]),
                            "对阵": w["matchup_zh"],
                            "最优方向": w["side_zh"],
                            "机构": w["target_book"].upper(),
                            "模型胜率": f"{w['p_final']*100:.1f}%",
                            "当前赔率": f"{w['odds_alert']:.2f}",
                            "底线赔率": f"{w['floor_odds']:.2f}",
                            "当前 EV": f"{w['decision']['ev']*100:+.2f}%",
                            "状态": w["note"],
                        }
                        for w in watch_rows
                    ]
                )
                st.dataframe(w_tbl, width="stretch", hide_index=True)

        # ---- 折叠区 2：竞彩官方实时比价（避坑 / 狙击面板） ----
        with st.expander("🇨🇳 竞彩官方实时比价（避坑 / 狙击面板，仅对照展示）", expanded=False):
            sharp_ref_map: dict[tuple[str, str], dict[str, Any]] = {}
            if not snaps_df.empty and not matches_df.empty:
                s_h2h = snaps_df[(snaps_df["book_tier"] == "sharp") & (snaps_df["market_type"] == "h2h")].merge(
                    matches_df[["match_id", "home_team", "away_team", "matchup_zh"]],
                    on="match_id",
                    how="left",
                )
                for mid, grp in s_h2h.groupby("match_id", sort=False):
                    pin = grp[grp["bookmaker"] == "pinnacle"]
                    ref_grp = (pin if not pin.empty else grp).sort_values("captured_utc")
                    p_now, _ = _safe_devig(ref_grp.iloc[-1]["odds_home"], ref_grp.iloc[-1]["odds_away"])
                    p_open, _ = _safe_devig(ref_grp.iloc[0]["odds_home"], ref_grp.iloc[0]["odds_away"])
                    if np.isfinite(p_now):
                        dp = float(p_now - p_open) if np.isfinite(p_open) else 0.0
                        key = (str(ref_grp.iloc[-1]["home_team"]), str(ref_grp.iloc[-1]["away_team"]))
                        sharp_ref_map[key] = {
                            "matchup_zh": str(ref_grp.iloc[-1]["matchup_zh"]),
                            "p_sharp_home": float(p_now),
                            "p_sharp_away": float(1.0 - p_now),
                            "sharp_dp": dp,
                        }

            sp_res = fetch_sporttery_nba_matches(cache_ttl_seconds=600)
            if sp_res["status"] == "OK" and sp_res["matches"]:
                st.success(f"✅ {sp_res['message']}")
            else:
                st.warning(f"⚠️ {sp_res['message']}")

            if sharp_ref_map:
                match_options = {v["matchup_zh"]: v for v in sharp_ref_map.values()}
                qc1, qc2, qc3 = st.columns([2, 1, 1])
                sel_m = qc1.selectbox("选择本地已有 Pinnacle 基准盘的比赛", list(match_options.keys()), key="sp_calc_match")
                sp_h_in = qc2.number_input("竞彩「主胜」奖金", min_value=1.01, max_value=30.0, value=1.75, step=0.01, key="sp_h_in")
                sp_a_in = qc3.number_input("竞彩「客胜」奖金", min_value=1.01, max_value=30.0, value=1.75, step=0.01, key="sp_a_in")
                ref_sel = match_options[sel_m]
                sig_h = evaluate_sporttery_signal(ref_sel["p_sharp_home"], sp_h_in, ref_sel["sharp_dp"])
                sig_a = evaluate_sporttery_signal(ref_sel["p_sharp_away"], sp_a_in, -ref_sel["sharp_dp"])
                st.dataframe(
                    pd.DataFrame(
                        [
                            {"方向": "主胜", "Pinnacle 胜率": f"{ref_sel['p_sharp_home']*100:.1f}%", "近期异动": f"{ref_sel['sharp_dp']*100:+.1f}%", "竞彩奖金": f"{sp_h_in:.2f}", "真实 EV": sig_h["ev_pct_str"], "判定": sig_h["badge"]},
                            {"方向": "客胜", "Pinnacle 胜率": f"{ref_sel['p_sharp_away']*100:.1f}%", "近期异动": f"{-ref_sel['sharp_dp']*100:+.1f}%", "竞彩奖金": f"{sp_a_in:.2f}", "真实 EV": sig_a["ev_pct_str"], "判定": sig_a["badge"]},
                        ]
                    ),
                    width="stretch",
                    hide_index=True,
                )

        # ---- 折叠区 3：全部机构盘口明细与概率走势图（专业诊断按需展开） ----
        with st.expander("📊 查看全部机构盘口明细与赔率走势图（按需展开）", expanded=False):
            if snaps_df.empty:
                st.info("数据库里还没有赔率快照。")
            else:
                merged = snaps_df.merge(
                    matches_df[["match_id", "tipoff_utc", "matchup_zh"]],
                    on="match_id",
                    how="left",
                )
                merged["matchup_zh"] = merged["matchup_zh"].fillna("未知对阵")
                latest = (
                    merged.sort_values("last_seen_utc", ascending=False)
                    .drop_duplicates(subset=["match_id", "bookmaker", "market_type"])
                    .copy()
                )
                probs = [
                    round(_safe_devig(r.odds_home, r.odds_away)[0] * 100, 1)
                    for r in latest.itertuples(index=False)
                ]
                vigs = [
                    round(_safe_devig(r.odds_home, r.odds_away)[1] * 100, 2)
                    for r in latest.itertuples(index=False)
                ]
                st.dataframe(
                    pd.DataFrame(
                        {
                            "开赛(北京)": latest["tipoff_utc"].apply(_utc_to_bj_str),
                            "对阵": latest["matchup_zh"],
                            "机构": latest["bookmaker"].str.upper(),
                            "级别": latest["book_tier"].map(TIER_LABELS),
                            "玩法": latest["market_type"].map(MARKET_LABELS),
                            "主胜": latest["odds_home"].round(2),
                            "客胜": latest["odds_away"].round(2),
                            "去水主胜率(%)": probs,
                            "水钱(%)": vigs,
                            "最近活跃(北京)": latest["last_seen_utc"].apply(_utc_to_bj_str),
                        }
                    ),
                    width="stretch",
                    hide_index=True,
                )

    # =========================================================================
    # TAB 2: 纸面资金曲线、CLV、强队/冷门分组对比 & 滑点流失记录
    # =========================================================================
    with tab2:
        st.markdown(
            '<div class="explain-box">'
            "<b>怎么看这页？</b> 上方看虚拟账户净值与 <b>50/100 场平均 CLV</b>（稳在 0% 以上说明长期买在涨价前）；"
            "下方可对照「强队 vs 冷门」以及你手动点过的「放弃记录（SKIPPED）」滑点流失统计。"
            "</div>",
            unsafe_allow_html=True,
        )

        if ledger_df.empty:
            st.info("目前还没有纸面模拟注单。首页出现绿卡并点击「✅ 已下单，一键记账」后会立刻记录到这里。")
        else:
            settled = ledger_df[ledger_df["status"].isin(["WON", "LOST", "PUSH"])].copy()
            total_pnl = float(settled["pnl_amt"].fillna(0.0).sum()) if not settled.empty else 0.0
            win_rate = float((settled["status"] == "WON").mean() * 100.0) if not settled.empty else 0.0

            m1, m2, m3, m4 = st.columns(4)
            _kpi_card(m1, "初始虚拟本金", f"${bankroll:,.0f}", "纯纸面模拟资金")
            _kpi_card(m2, "当前虚拟净值", f"${bankroll + total_pnl:,.2f}", f"累计盈亏 {total_pnl:+,.2f}")
            _kpi_card(m3, "已结算胜率", f"{win_rate:.1f}%", f"已结算 {len(settled)} / 总计 {len(ledger_df)} 单")
            _kpi_card(m4, "平均收盘价值 (CLV)", f"{rolling_clv_disp * 100:+.2f}%", f"已放弃滑点记录：{len(skipped_df)} 笔")

            st.markdown("<div style='height:12px'></div>", unsafe_allow_html=True)

            if not settled.empty:
                settled["累计净值"] = bankroll + settled["pnl_amt"].fillna(0.0).cumsum()
                eq_chart = (
                    alt.Chart(settled)
                    .mark_area(
                        line={"color": "#10b981", "strokeWidth": 2.5},
                        color=alt.Gradient(
                            gradient="linear",
                            stops=[
                                alt.GradientStop(color="rgba(16,185,129,0.28)", offset=0),
                                alt.GradientStop(color="rgba(16,185,129,0.02)", offset=1),
                            ],
                            x1=1, x2=1, y1=1, y2=0,
                        ),
                    )
                    .encode(
                        x=alt.X("bet_id:Q", title="模拟注单序号"),
                        y=alt.Y("累计净值:Q", title="虚拟账户净值 ($)", scale=alt.Scale(zero=False)),
                        tooltip=["bet_id", "side", "odds_alert", "odds_executed", "pnl_amt", "累计净值"],
                    )
                    .properties(height=270)
                )
                st.altair_chart(eq_chart, width="stretch")

            if not clv_df.empty:
                clv_plot = clv_df.copy()
                clv_plot["50场滑动CLV(%)"] = clv_plot["clv_pct"].rolling(50, min_periods=1).mean() * 100
                clv_plot["100场滑动CLV(%)"] = clv_plot["clv_pct"].rolling(100, min_periods=1).mean() * 100
                melted = clv_plot.melt(
                    id_vars=["bet_id"],
                    value_vars=["50场滑动CLV(%)", "100场滑动CLV(%)"],
                    var_name="指标",
                    value_name="CLV(%)",
                )
                clv_line = (
                    alt.Chart(melted)
                    .mark_line(strokeWidth=2.5)
                    .encode(x=alt.X("bet_id:Q", title="注单序号"), y=alt.Y("CLV(%):Q", title="滑动平均 CLV (%)"), color=alt.Color("指标:N"))
                )
                zero_rule = alt.Chart(pd.DataFrame({"y": [0]})).mark_rule(strokeDash=[5, 5], color="#ef4444").encode(y="y:Q")
                st.altair_chart((clv_line + zero_rule).properties(height=250), width="stretch")

            # 强队 (赔率 <= 2.0) vs 冷门 (赔率 > 2.0) 分组对比
            st.markdown("#### ⚖️ 强队（赔率 ≤ 2.0）vs 冷门（赔率 > 2.0）分组对比")
            grp_df = ledger_df.copy()
            if not clv_df.empty:
                grp_df = grp_df.merge(clv_df[["bet_id", "clv_pct"]], on="bet_id", how="left")
            else:
                grp_df["clv_pct"] = np.nan
            grp_df["分组"] = np.where(
                grp_df["odds_alert"] <= 2.0,
                "🔵 强队 / 热门（赔率 ≤ 2.0）",
                "🟠 冷门 / 受让（赔率 > 2.0）",
            )
            bucket_rows = []
            for label in ("🔵 强队 / 热门（赔率 ≤ 2.0）", "🟠 冷门 / 受让（赔率 > 2.0）"):
                sub = grp_df[grp_df["分组"] == label]
                sub_set = sub[sub["status"].isin(["WON", "LOST", "PUSH"])]
                wr = float((sub_set["status"] == "WON").mean() * 100.0) if not sub_set.empty else np.nan
                avg_clv = float(sub["clv_pct"].mean() * 100.0) if sub["clv_pct"].notna().any() else np.nan
                avg_ev = float(sub["ev_alert"].mean() * 100.0) if not sub.empty else np.nan
                avg_odds = float(sub["odds_alert"].mean()) if not sub.empty else np.nan
                pnl_sum = float(sub_set["pnl_amt"].fillna(0.0).sum()) if not sub_set.empty else 0.0
                bucket_rows.append(
                    {
                        "赔率分组": label,
                        "总注单数": int(len(sub)),
                        "已结算单数": int(len(sub_set)),
                        "胜率 (%)": f"{wr:.1f}%" if np.isfinite(wr) else "—",
                        "平均赔率": f"{avg_odds:.2f}" if np.isfinite(avg_odds) else "—",
                        "平均 EV (%)": f"{avg_ev:+.2f}%" if np.isfinite(avg_ev) else "—",
                        "平均 CLV (%)": f"{avg_clv:+.2f}%" if np.isfinite(avg_clv) else "—",
                        "累计盈亏 ($)": round(pnl_sum, 2),
                    }
                )
            st.dataframe(pd.DataFrame(bucket_rows), width="stretch", hide_index=True)

            st.markdown("#### 📋 最近纸面模拟注单明细")
            led_show = ledger_df.merge(matches_df[["match_id", "matchup_zh"]], on="match_id", how="left")
            st.dataframe(
                pd.DataFrame(
                    {
                        "单号": led_show["bet_id"],
                        "下单时间(北京)": led_show["placed_utc"].apply(_utc_to_bj_str),
                        "对阵": led_show["matchup_zh"].fillna("未知对阵"),
                        "方向": led_show["side"].map({"home": "主胜", "away": "客胜"}),
                        "机构": led_show["target_book"].str.upper(),
                        "报警赔率": led_show["odds_alert"].round(2),
                        "实成交赔率": led_show["odds_executed"].fillna(led_show["odds_alert"]).round(2),
                        "EV(%)": (led_show["ev_alert"] * 100).round(2),
                        "仓位(%)": (led_show["stake_pct"] * 100).round(2),
                        "金额($)": led_show["stake_amt"].round(2),
                        "状态": led_show["status"].map(STATUS_LABELS),
                        "盈亏($)": led_show["pnl_amt"],
                    }
                ).tail(50),
                width="stretch",
                hide_index=True,
            )

        if not skipped_df.empty:
            with st.expander(f"⏭️ 已放弃记录 / 滑点流失审计（共 {len(skipped_df)} 笔 SKIPPED）", expanded=False):
                st.dataframe(skipped_df, width="stretch", hide_index=True)

    # =========================================================================
    # TAB 3: 分层复盘（🟢绿 / 🔵蓝 / 🟣紫）—— 独立影子表，绝不污染主账本与熔断
    # =========================================================================
    with tab3:
        st.markdown(
            '<div class="explain-box">'
            "<b>三层影子复盘说明（与主账本和风控熔断 100% 物理隔离）：</b><br/>"
            "🟢 <b>绿灯</b>（镜像规则 C：EV 3%~12%，赔率≤3.0，1/8凯利）｜"
            "🔵 <b>蓝灯</b>（观察盘：EV 0.5%~3.0%，虚拟平推 100 元）｜"
            "🟣 <b>紫灯</b>（全量预测盘：每场进入临场窗的 NBA 均记 1 单，虚拟平推 100 元）。"
            "</div>",
            unsafe_allow_html=True,
        )

        if shadow_df.empty:
            st.info("暂无三色影子复盘记录。云端每 20 分钟轮询进入赛前 5~180 分钟窗口后会自动写入。")
        else:
            tier_cn = {"GREEN": "🟢 绿灯 (规则C)", "BLUE": "🔵 蓝灯 (观察盘)", "PURPLE": "🟣 紫灯 (全量预测)"}
            sum_rows = []
            for tkey in ("GREEN", "BLUE", "PURPLE"):
                sub = shadow_df[shadow_df["tier"] == tkey]
                sub_s = sub[sub["status"].isin(["WON", "LOST", "PUSH"])]
                wr = float((sub_s["status"] == "WON").mean() * 100.0) if not sub_s.empty else np.nan
                pnl_sum = float(sub_s["pnl_amt"].fillna(0.0).sum()) if not sub_s.empty else 0.0
                stk_sum = float(sub_s["stake_amt"].fillna(0.0).sum()) if not sub_s.empty else 0.0
                roi_pct = (pnl_sum / stk_sum * 100.0) if stk_sum > 0 else np.nan
                clv_avg = float(sub["clv_pct"].mean() * 100.0) if sub["clv_pct"].notna().any() else np.nan
                sum_rows.append(
                    {
                        "分层": tier_cn[tkey],
                        "总场数": int(len(sub)),
                        "已结算": int(len(sub_s)),
                        "胜率 (%)": f"{wr:.1f}%" if np.isfinite(wr) else "—",
                        "累计虚拟盈亏 (元)": round(pnl_sum, 1),
                        "虚拟 ROI (%)": f"{roi_pct:+.2f}%" if np.isfinite(roi_pct) else "—",
                        "平均 CLV (%)": f"{clv_avg:+.2f}%" if np.isfinite(clv_avg) else "—",
                    }
                )
            st.dataframe(pd.DataFrame(sum_rows), width="stretch", hide_index=True)

            # 累计虚拟收益对比曲线
            settled_sh = shadow_df[shadow_df["status"].isin(["WON", "LOST", "PUSH"])].sort_values("tipoff_utc", ascending=True).copy()
            if not settled_sh.empty:
                settled_sh["累计虚拟盈亏"] = settled_sh.groupby("tier")["pnl_amt"].cumsum()
                settled_sh["时间"] = pd.to_datetime(settled_sh["tipoff_utc"], utc=True).dt.tz_convert(BJ_TZ)
                settled_sh["分层"] = settled_sh["tier"].map(tier_cn)
                line_sh = (
                    alt.Chart(settled_sh)
                    .mark_line(point=True, strokeWidth=2.5)
                    .encode(
                        x=alt.X("时间:T", title="比赛时间（北京）"),
                        y=alt.Y("累计虚拟盈亏:Q", title="累计虚拟盈亏（元）"),
                        color=alt.Color(
                            "分层:N",
                            scale=alt.Scale(
                                domain=["🟢 绿灯 (规则C)", "🔵 蓝灯 (观察盘)", "🟣 紫灯 (全量预测)"],
                                range=["#10b981", "#2563eb", "#9333ea"],
                            ),
                        ),
                        tooltip=["分层", "status", "odds_recorded", "pnl_amt", "累计虚拟盈亏"],
                    )
                    .properties(height=280)
                    .interactive()
                )
                zero_sh = alt.Chart(pd.DataFrame({"y": [0]})).mark_rule(strokeDash=[5, 5], color="#94a3b8").encode(y="y:Q")
                st.altair_chart(line_sh + zero_sh, width="stretch")

            st.markdown("#### 📋 每日每场三色预测与赛果明细（按开赛时间倒序）")
            sh_disp = pd.DataFrame(
                {
                    "开赛(北京)": shadow_df["tipoff_utc"].apply(_utc_to_bj_str),
                    "分层": shadow_df["tier"].map(tier_cn),
                    "对阵": shadow_df["away_team"].apply(to_chinese_team_name) + " @ " + shadow_df["home_team"].apply(to_chinese_team_name),
                    "方向": shadow_df["side"].map({"home": "主胜", "away": "客胜"}),
                    "机构": shadow_df["target_book"].str.upper(),
                    "基准胜率(%)": (shadow_df["p_sharp"] * 100).round(1),
                    "记录赔率": shadow_df["odds_recorded"].round(2),
                    "记录EV(%)": (shadow_df["ev_recorded"] * 100).round(2),
                    "虚拟注码": shadow_df["stake_amt"].round(0),
                    "赛果": shadow_df["status"].map(STATUS_LABELS),
                    "虚拟盈亏": shadow_df["pnl_amt"].apply(lambda x: f"{x:+.1f}" if pd.notna(x) else "—"),
                    "CLV(%)": shadow_df["clv_pct"].apply(lambda x: f"{x*100:+.2f}%" if pd.notna(x) else "—"),
                }
            )
            st.dataframe(sh_disp.head(100), width="stretch", hide_index=True)

    # =========================================================================
    # TAB 4: 风控铁锁与散点
    # =========================================================================
    with tab4:
        col_l, col_r = st.columns([1.15, 1.35])
        with col_l:
            st.markdown(
                f"""
                <div class="rule-card">
                    <div class="rule-title">🔒 上线安全锁（全部开启）</div>
                    <div class="rule-item"><span>运行模式</span><span class="rule-val">{'✅ 纯纸面模拟盘' if paper_flag else '⚠️ 实盘'}</span></div>
                    <div class="rule-item"><span>AI 残差模型开关</span><span class="rule-val">{'🛡️ 关闭（Pinnacle 基准回退）' if not booster_flag else '🚀 已开启 LightGBM'}</span></div>
                    <div class="rule-item"><span>免费 API 额度熔断</span><span class="rule-val">余额 ≤ {cfg.get('api', {}).get('min_remaining_credits', 20)} 自动休眠</span></div>
                    <div class="rule-item"><span>单场防重复下注</span><span class="rule-val">{'✅ 开启（每场最多 1 单）' if rc.get('one_bet_per_match', True) else '关闭'}</span></div>
                </div>
                <div class="rule-card">
                    <div class="rule-title">⚖️ 选单门槛与防爆仓红线</div>
                    <div class="rule-item"><span>最低预期优势 (min_ev)</span><span class="rule-val">≥ {lv.get('min_ev', 0.02)*100:.1f}%</span></div>
                    <div class="rule-item"><span>脏数据强制拦截</span><span class="rule-val">EV &gt; {lv.get('max_ev_dirty_guard', 0.15)*100:.0f}% 人工复核</span></div>
                    <div class="rule-item"><span>最高允许赔率</span><span class="rule-val">≤ {lv.get('max_odds', 3.00):.2f}</span></div>
                    <div class="rule-item"><span>娱乐盘共振要求</span><span class="rule-val">至少 {lv.get('min_soft_deviating', 2)} 家同步偏离</span></div>
                    <div class="rule-item"><span>凯利仓位与上限</span><span class="rule-val">1/8 凯利 · 单场≤{rc.get('max_single_match_pct', 0.015)*100:.1f}% · 单日≤{rc.get('max_daily_exposure_pct', 0.08)*100:.1f}%</span></div>
                    <div class="rule-item"><span>自动熔断停机线</span><span class="rule-val">回撤 ≥ {rc.get('halt_max_drawdown', 0.15)*100:.0f}% 或 100场 CLV &lt; 0</span></div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        with col_r:
            st.markdown("#### 🎯 下单预期优势 (EV) vs 最终收盘价值 (CLV)")
            if not ledger_df.empty and not clv_df.empty:
                sc_df = ledger_df.merge(clv_df, on="bet_id", how="inner")
                sc_df["EV(%)"] = sc_df["ev_alert"] * 100
                sc_df["CLV(%)"] = sc_df["clv_pct"] * 100
                scatter = (
                    alt.Chart(sc_df)
                    .mark_circle(size=95, opacity=0.85)
                    .encode(
                        x=alt.X("EV(%):Q", title="下单时预期优势 EV (%)"),
                        y=alt.Y("CLV(%):Q", title="最终收盘线价值 CLV (%)"),
                        color=alt.Color("status:N", title="结算状态"),
                        tooltip=["bet_id", "target_book", "EV(%)", "CLV(%)", "status"],
                    )
                    .properties(height=360)
                    .interactive()
                )
                st.altair_chart(scatter, width="stretch")
            else:
                st.info("当模拟盘产生已收盘结算的注单后，这里会画出每笔单子的 EV 与 CLV 散点图。")

    # =========================================================================
    # TAB 5: 模型体检报告（回测准入门禁 & 特征漂移 PSI）
    # =========================================================================
    with tab5:
        report_path = ROOT_DIR / "data" / "backtest_report.json"
        if report_path.exists():
            with report_path.open("r", encoding="utf-8") as f:
                report = json.load(f)

            gate_ok = bool(report.get("GATE_PASS", False))
            src_label = (
                "合成测试数据（联调阶段）"
                if "synthetic" in str(report.get("data_source", ""))
                else "真实 SQLite 历史完赛数据"
            )
            t2 = report.get("models", {}).get("tier2_lgbm", {})
            c_delta = float(t2.get("delta_logloss", 0.0)) > 0.0
            c_wilc = float(t2.get("wilcoxon_p_holm", 1.0)) < 0.05
            c_clv = float(report.get("mean_clv", 0.0)) > 0.0
            c_perm = float(report.get("perm_p", 1.0)) < 0.05

            if gate_ok:
                st.success(f"🟢 准入门禁已通过（GATE_PASS = True）｜ 数据来源：{src_label}")
            else:
                st.warning(f"🟡 准入门禁暂未放行（GATE_PASS = False，已锁死 Pinnacle 基准回退）｜ 数据来源：{src_label}")

            g1, g2, g3, g4 = st.columns(4)
            _kpi_card(g1, "体检 1：预测准度提升", f"{'✅' if c_delta else '❌'} {t2.get('delta_logloss', 0.0):+.4f}", "ΔLog-Loss > 0")
            _kpi_card(g2, "体检 2：统计显著性", f"{'✅' if c_wilc else '❌'} p={t2.get('wilcoxon_p_holm', 1.0):.3f}", "Wilcoxon 校正 p < 0.05")
            _kpi_card(g3, "体检 3：平均收盘价值", f"{'✅' if c_clv else '❌'} {report.get('mean_clv', 0.0)*100:+.2f}%", "平均 CLV > 0%")
            _kpi_card(g4, "体检 4：万次随机检验", f"{'✅' if c_perm else '❌'} p={report.get('perm_p', 1.0):.3f}", "10,000 次置换 p < 0.05")

            st.markdown(f"#### 🏆 三方滚动回测成绩单（样本外共 {report.get('n_oos_matches', 0)} 场）")
            name_map = {
                "pure_sharp": "🏦 纯 Pinnacle 基准盘",
                "tier1_logit": "📐 Tier 1：偏移逻辑回归",
                "tier2_lgbm": "🚀 Tier 2：LightGBM 残差模型",
            }
            rows = []
            for k, v in report.get("models", {}).items():
                rows.append(
                    {
                        "模型": name_map.get(k, k),
                        "Log-Loss (越低越好)": round(v.get("logloss", 0.0), 4),
                        "ΔLog-Loss (正数=跑赢)": round(v.get("delta_logloss", 0.0), 4),
                        "Brier (越低越好)": round(v.get("brier", 0.0), 4),
                        "ECE (越低越好)": round(v.get("ece", 0.0), 4),
                        "Wilcoxon 校正 p 值": f"{v['wilcoxon_p_holm']:.4f}" if "wilcoxon_p_holm" in v else "—",
                        "DM 检验 p 值": f"{v['dm_p']:.4f}" if "dm_p" in v else "—",
                    }
                )
            st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
        else:
            st.info("暂无回测成绩单。")

        st.markdown("#### 🧭 月度特征漂移监控 (PSI)")
        st.markdown(
            '<div class="tip-strip">💡 PSI &lt; 0.10 稳定；0.10~0.25 轻度变化；&gt; 0.25 自动触发重训告警。</div>',
            unsafe_allow_html=True,
        )

    # =========================================================================
    # TAB 6: 独立二号模拟盘（📐 让分 / 大小分纯主盘代理 + 一键记录实盘滑点）
    # =========================================================================
    with tab6:
        st.markdown(
            '<div class="tip-strip">📐 <b>独立二号模拟盘（物理隔离）</b>：初始虚拟本金 10,000 元，1/8 凯利（单场 ≤1.5% / 单日 ≤8.0%）+ 平推 100 元对照；100% 与 H2H 主账本和熔断器隔离。</div>',
            unsafe_allow_html=True,
        )
        conn_st = get_connection(db_path)
        try:
            ensure_shadow_tables(conn_st)
            st_df = pd.read_sql_query(
                """
                SELECT s.*, m.home_score, m.away_score
                  FROM shadow_st_proxy_ledger s
                  LEFT JOIN matches m ON s.match_id = m.match_id
                 ORDER BY s.tipoff_utc DESC, s.market_type ASC
                """,
                conn_st,
            )
        finally:
            conn_st.close()

        if st_df.empty:
            st.info("暂无让分/大小分二号模拟盘记录。系统在开赛前 5~30 分钟自动扫描并记录符合 Rule B（代理 EV 2%~12%）的在线软盘机会。")
        else:
            settled_st = st_df[st_df["status"].isin(["WON", "LOST", "PUSH"])].copy()
            wins_st = int((settled_st["status"] == "WON").sum())
            losses_st = int((settled_st["status"] == "LOST").sum())
            pushes_st = int((settled_st["status"] == "PUSH").sum())
            non_push_st = wins_st + losses_st
            hit_rate_st = (wins_st / non_push_st * 100.0) if non_push_st > 0 else 0.0

            flat_stake_tot = float(settled_st["stake_amt"].fillna(0.0).sum()) if not settled_st.empty else 0.0
            flat_pnl_tot = float(settled_st["pnl_amt"].fillna(0.0).sum()) if not settled_st.empty else 0.0
            flat_roi_st = (flat_pnl_tot / flat_stake_tot * 100.0) if flat_stake_tot > 0 else 0.0

            kelly_pnl_tot = (
                float(settled_st["kelly_pnl_amt"].fillna(0.0).sum())
                if (not settled_st.empty and "kelly_pnl_amt" in settled_st.columns)
                else 0.0
            )
            kelly_equity = ST_PROXY_INITIAL_BANKROLL + kelly_pnl_tot
            kelly_ret_pct = (kelly_pnl_tot / ST_PROXY_INITIAL_BANKROLL) * 100.0

            valid_clv_st = st_df["clv_pct"].dropna()
            clv_label = (
                f"{valid_clv_st.mean()*100:+.2f}%"
                if not valid_clv_st.empty
                else "无独立收盘"
            )
            clv_sub = f"有效样本 {len(valid_clv_st)}/{len(st_df)}（防单快照假CLV）"

            k1, k2, k3, k4, k5 = st.columns(5)
            _kpi_card(k1, "总模拟单数", f"{len(st_df)} 单", f"{wins_st}胜 {losses_st}负 {pushes_st}走")
            _kpi_card(k2, "非走盘胜率", f"{hit_rate_st:.1f}%", f"已决胜负 {non_push_st} 场")
            _kpi_card(k3, "平推 ROI (100元/单)", f"{flat_roi_st:+.2f}%", f"平推盈亏 {flat_pnl_tot:+.0f} 元")
            _kpi_card(k4, "1/8 凯利净值", f"{kelly_equity:,.1f} 元", f"累计收益 {kelly_ret_pct:+.2f}%")
            _kpi_card(k5, "有效收盘 CLV", clv_label, clv_sub)

            # 1/8 凯利资金净值曲线
            st.markdown("#### 📈 二号账户 1/8 凯利资金净值曲线")
            curve_src = settled_st.sort_values(["tipoff_utc", "recorded_utc"]).copy()
            if not curve_src.empty:
                curve_pts = [{"序号": 0, "净值(元)": ST_PROXY_INITIAL_BANKROLL, "状态": "初始"}]
                eq_run = ST_PROXY_INITIAL_BANKROLL
                for idx_c, row_c in enumerate(curve_src.itertuples(index=False), 1):
                    kp = float(getattr(row_c, "kelly_pnl_amt", 0.0) or 0.0)
                    eq_run = round(eq_run + kp, 2)
                    curve_pts.append({"序号": idx_c, "净值(元)": eq_run, "状态": str(row_c.status)})
                cdf = pd.DataFrame(curve_pts)
                chart = (
                    alt.Chart(cdf)
                    .mark_line(point=True, color="#2563eb", strokeWidth=2.5)
                    .encode(
                        x=alt.X("序号:Q", title="已结算单序号"),
                        y=alt.Y("净值(元):Q", title="二号账户净值 (元)", scale=alt.Scale(zero=False)),
                        tooltip=["序号", "净值(元)", "状态"],
                    )
                    .properties(height=280)
                )
                st.altair_chart(chart, width="stretch")
            else:
                st.info("暂无已结算注单，赛后回补完成将自动绘制二号账户资金曲线。")

            # 逐笔模拟单明细表
            st.markdown("#### 📋 逐笔模拟单明细（含平推 / 凯利 / CLV / 实盘滑点）")
            disp_rows = []
            for r in st_df.itertuples(index=False):
                h_zh = to_chinese_team_name(str(r.home_team))
                a_zh = to_chinese_team_name(str(r.away_team))
                mtype = str(r.market_type)
                side = str(r.side)
                line = float(r.soft_main_line)
                if mtype == "spreads":
                    mkt_zh = "让分"
                    dir_zh = f"主 {line:+g}" if side == "home" else f"客 {-line:+g}"
                else:
                    mkt_zh = "大小分"
                    dir_zh = f"大分 {line:g}" if side == "over" else f"小分 {line:g}"
                disp_rows.append(
                    {
                        "开赛(UTC)": str(r.tipoff_utc)[:16].replace("T", " "),
                        "对阵": f"{a_zh} @ {h_zh}",
                        "玩法": mkt_zh,
                        "方向与盘口": dir_zh,
                        "目标软盘": str(r.target_book).upper(),
                        "报警赔率": round(float(r.odds_recorded), 3),
                        "代理EV(%)": round(float(r.ev_recorded) * 100.0, 2),
                        "凯利注码(元)": round(float(getattr(r, "kelly_stake_amt", 0.0) or 0.0), 1),
                        "状态": str(r.status),
                        "平推盈亏": None if pd.isna(r.pnl_amt) else round(float(r.pnl_amt), 1),
                        "凯利盈亏": None if pd.isna(getattr(r, "kelly_pnl_amt", np.nan)) else round(float(r.kelly_pnl_amt), 1),
                        "有效CLV(%)": None if pd.isna(r.clv_pct) else round(float(r.clv_pct) * 100.0, 2),
                        "收盘层级": str(r.close_tier or "待结算"),
                        "实盘赔率": None if pd.isna(getattr(r, "actual_odds", np.nan)) else round(float(r.actual_odds), 3),
                        "滑点(bps)": None if pd.isna(getattr(r, "slippage_bps", np.nan)) else round(float(r.slippage_bps), 1),
                    }
                )
            st.dataframe(pd.DataFrame(disp_rows), width="stretch", hide_index=True)

            # 一键记录实盘滑点
            st.markdown("#### ✍️ 一键记录实盘滑点（核对软盘 App 真实成交价）")
            options = [
                (
                    f"{str(r.tipoff_utc)[:10]} | {to_chinese_team_name(str(r.away_team))}@{to_chinese_team_name(str(r.home_team))} | "
                    f"{'让分' if r.market_type == 'spreads' else '大小分'} ({r.side} {float(r.soft_main_line):+g}) | "
                    f"{str(r.target_book).upper()} @{float(r.odds_recorded):.2f}",
                    str(r.match_id),
                    str(r.market_type),
                    float(r.odds_recorded),
                )
                for r in st_df.head(30).itertuples(index=False)
            ]
            with st.form("st_proxy_slippage_form"):
                sel_idx = st.selectbox(
                    "选择要回填实盘成交价的模拟单",
                    options=list(range(len(options))),
                    format_func=lambda idx: options[idx][0],
                )
                default_odds = options[sel_idx][3]
                act_odds_in = st.number_input(
                    "软盘 App 实际可成交赔率（欧赔）",
                    min_value=1.01,
                    max_value=20.00,
                    value=float(default_odds),
                    step=0.01,
                    format="%.3f",
                )
                submitted_slip = st.form_submit_button("💾 一键回写实盘滑点")
                if submitted_slip:
                    _, mid_sel, mtype_sel, _ = options[sel_idx]
                    c_wr = get_connection(db_path)
                    try:
                        res_slip = log_st_proxy_slippage(c_wr, mid_sel, mtype_sel, float(act_odds_in))
                    finally:
                        c_wr.close()
                    st.success(
                        f"✅ 已记录实盘成交价 {res_slip['actual_odds']:.3f}（报警 {res_slip['odds_recorded']:.3f}｜滑点 {res_slip['slippage_bps']:+.1f} bps）"
                    )
                    st.rerun()

    # =========================================================================
    # TAB 7: 独立竞彩篮球 22:00 模拟盘与照妖镜对照（物理隔离 + 手动录入兜底）
    # =========================================================================
    with tab7:
        st.markdown(
            '<div class="tip-strip">🎟️ <b>竞彩篮球 22:00 物理隔离模拟盘</b>：独立本金 10,000 元，1/8 凯利（单票 ≤1.5% / 2元整数倍向下取整）；单固 EV≥2%、2串1 双腿≥0%且组合≥3%；每日自动记录最优 2串1 照妖镜对照（固定 100 元）。</div>',
            unsafe_allow_html=True,
        )
        conn_sp = get_connection(db_path)
        try:
            ensure_shadow_tables(conn_sp)
            sp_df = pd.read_sql_query(
                "SELECT * FROM shadow_sporttery_ledger ORDER BY sale_date_bj DESC, ticket_type ASC",
                conn_sp,
            )
        finally:
            conn_sp.close()

        # 指标对比卡片：真单固/2串1 vs 照妖镜对照组
        real_df = sp_df[sp_df["ticket_type"].isin(["SINGLE", "PARLAY_2X1"])] if not sp_df.empty else pd.DataFrame()
        mirror_df = sp_df[sp_df["ticket_type"] == "MIRROR_BEST_2X1"] if not sp_df.empty else pd.DataFrame()

        r_set = real_df[real_df["status"].isin(["WON", "LOST", "PUSH"])] if not real_df.empty else pd.DataFrame()
        r_pnl = float(r_set["pnl_amt"].fillna(0.0).sum()) if not r_set.empty else 0.0
        r_w = int((r_set["status"] == "WON").sum()) if not r_set.empty else 0
        r_l = int((r_set["status"] == "LOST").sum()) if not r_set.empty else 0
        r_clv = real_df["clv_pct"].dropna() if not real_df.empty else pd.Series(dtype=float)

        m_set = mirror_df[mirror_df["status"].isin(["WON", "LOST", "PUSH"])] if not mirror_df.empty else pd.DataFrame()
        m_pnl = float(m_set["pnl_amt"].fillna(0.0).sum()) if not m_set.empty else 0.0
        m_w = int((m_set["status"] == "WON").sum()) if not m_set.empty else 0
        m_l = int((m_set["status"] == "LOST").sum()) if not m_set.empty else 0
        m_clv = mirror_df["clv_pct"].dropna() if not mirror_df.empty else pd.Series(dtype=float)

        c1, c2, c3, c4 = st.columns(4)
        _kpi_card(c1, "竞彩账户净值 (单固+2串1)", f"{SPORTTERY_INITIAL_BANKROLL + r_pnl:,.0f} 元", f"{len(real_df)} 票（{r_w}胜{r_l}负｜盈亏 {r_pnl:+.0f}元）")
        _kpi_card(c2, "竞彩有效收盘 CLV", f"{r_clv.mean()*100:+.2f}%" if not r_clv.empty else "待收盘", f"有效样本 {len(r_clv)}/{len(real_df)}")
        _kpi_card(c3, "照妖镜 2串1 对照盈亏", f"{m_pnl:+.0f} 元", f"{len(mirror_df)} 票（{m_w}胜{m_l}负｜固定100元）")
        _kpi_card(c4, "照妖镜有效收盘 CLV", f"{m_clv.mean()*100:+.2f}%" if not m_clv.empty else "待收盘", f"有效样本 {len(m_clv)}/{len(mirror_df)}")

        if not sp_df.empty:
            st.markdown("#### 📋 竞彩模拟票明细（含伤停复核提醒与照妖镜）")
            t_rows = []
            for r in sp_df.itertuples(index=False):
                t_rows.append(
                    {
                        "开售日": str(r.sale_date_bj),
                        "票型": str(r.ticket_type),
                        "综合赔率": round(float(r.combined_odds), 3),
                        "代理胜率(%)": round(float(r.combined_prob) * 100.0, 2),
                        "估算EV(%)": round(float(r.ticket_ev) * 100.0, 2),
                        "注码(元)": int(round(float(r.stake_amt))),
                        "状态": str(r.status),
                        "盈亏(元)": None if pd.isna(r.pnl_amt) else round(float(r.pnl_amt), 1),
                        "有效CLV(%)": None if pd.isna(r.clv_pct) else round(float(r.clv_pct) * 100.0, 2),
                        "复核提示": str(r.verify_flag or "—"),
                    }
                )
            st.dataframe(pd.DataFrame(t_rows), width="stretch", hide_index=True)

        # 手动录入兜底（应对体彩网 567/SSL 限制）
        st.markdown("#### ✍️ 21:40 手动录入竞彩盘口比价（客队在前、主队在后、让分为主队视角）")
        with st.form("sporttery_manual_fallback_form"):
            sale_d = st.text_input("开售日期 (北京时间 YYYY-MM-DD)", value=datetime.now(BJ_TZ).strftime("%Y-%m-%d"))
            mc1, mc2 = st.columns(2)
            with mc1:
                away_in = st.text_input("客队（体彩左侧队名，如 热火）", value="热火")
                home_in = st.text_input("主队（体彩右侧队名，如 凯尔特人）", value="凯尔特人")
                mkt_in = st.selectbox("玩法", options=["spreads", "totals", "h2h"], format_func=lambda x: {"spreads": "让分胜负 (HDC)", "totals": "大小分 (HILO)", "h2h": "胜负 (MNL)"}[x])
                single_in = st.checkbox("官方开放单固 (single_allowed)", value=True)
            with mc2:
                st_line_in = st.number_input("体彩盘口线（主队视角让分如 -4.5，或总分如 224.5）", value=-4.5, step=0.5)
                st_o1_in = st.number_input("体彩主胜/让主/大分赔率", min_value=1.01, max_value=30.0, value=1.80, step=0.01)
                st_o2_in = st.number_input("体彩客胜/让客/小分赔率", min_value=1.01, max_value=30.0, value=1.75, step=0.01)
                pin_line_in = st.number_input("Pinnacle 21:40 主线（同视角）", value=-6.5, step=0.5)
                pin_o1_in = st.number_input("Pinnacle 主胜/让主/大分赔率", min_value=1.01, max_value=30.0, value=1.95, step=0.01)
                pin_o2_in = st.number_input("Pinnacle 客胜/让客/小分赔率", min_value=1.01, max_value=30.0, value=1.95, step=0.01)

            if st.form_submit_button("📐 折算 EV 并记入竞彩影子账本"):
                sm = build_manual_sporttery_match(
                    away_team=away_in,
                    home_team=home_in,
                    sale_date_bj=sale_d,
                    ml_home=st_o1_in if mkt_in == "h2h" else None,
                    ml_away=st_o2_in if mkt_in == "h2h" else None,
                    mnl_single=single_in if mkt_in == "h2h" else False,
                    hdc_line_home=st_line_in if mkt_in == "spreads" else None,
                    hdc_home=st_o1_in if mkt_in == "spreads" else None,
                    hdc_away=st_o2_in if mkt_in == "spreads" else None,
                    hdc_single=single_in if mkt_in == "spreads" else False,
                    hilo_line=st_line_in if mkt_in == "totals" else None,
                    hilo_over=st_o1_in if mkt_in == "totals" else None,
                    hilo_under=st_o2_in if mkt_in == "totals" else None,
                    hilo_single=single_in if mkt_in == "totals" else False,
                )
                p1_pin = devig_two_way(pin_o1_in, pin_o2_in)["p_power"]
                anchor_item: dict[str, Any] = {"match_id": f"MANUAL:{sale_d}:{sm['away_team']}@{sm['home_team']}", "tipoff_utc": f"{sale_d}T23:59:00Z"}
                if mkt_in == "h2h":
                    anchor_item["h2h"] = {"p_home": p1_pin}
                elif mkt_in == "spreads":
                    anchor_item["spreads"] = {"line": pin_line_in, "p_home": p1_pin}
                else:
                    anchor_item["totals"] = {"line": pin_line_in, "p_over": p1_pin}
                legs_eval = evaluate_sporttery_legs([sm], {(sm["home_team"], sm["away_team"]): anchor_item})
                c_w = get_connection(db_path)
                try:
                    tks = record_sporttery_tickets(
                        c_w,
                        sale_date_bj=sale_d,
                        evaluated_legs=legs_eval,
                        recorded_utc=to_utc_iso(datetime.now(timezone.utc)),
                    )
                finally:
                    c_w.close()
                best_ev_txt = ", ".join(f"{lg['side']} EV={lg['leg_ev']*100:+.2f}%{' ⚠️' if lg['verify_flag'] else ''}" for lg in legs_eval)
                st.success(f"✅ 折算完成：{best_ev_txt}｜新写入 {len(tks)} 票到 shadow_sporttery_ledger")
                st.rerun()

    # =========================================================================
    # TAB 8: 🏀 趣味交叉预测（纯比分/赛程简易三模型 + 物理隔离娱乐模拟盘，零微信推送）
    # =========================================================================
    with tab8:
        st.markdown(
            "### 🏀 趣味交叉预测（A/B/C 三模型对比 + 融合模型 D｜物理隔离娱乐盘）\n"
            "<span style='color:#64748b;font-size:13px'>"
            "零额外付费接口、零微信/Bark 打扰推送；独立读取沙盒报告 <code>experiments/simple_ensemble_predictor/outputs/</code>，"
            "与主账本 <code>paper_ledger</code> 及实盘风控 100% 物理隔离。"
            "</span>",
            unsafe_allow_html=True,
        )

        ent_dir = ROOT_DIR / "experiments" / "simple_ensemble_predictor" / "outputs"
        ent_json_path = ent_dir / "entertainment_report.json"
        ent_latest_csv = ent_dir / "match_predictions_latest.csv"
        ent_ledger_csv = ent_dir / "entertainment_ledger.csv"

        if not ent_json_path.exists():
            st.info(
                "📂 尚未检测到趣味交叉预测的本地沙盒报告。\n\n"
                "请在终端运行以下命令生成 957 场历史交叉对比与娱乐模拟复盘（0 外部 API 消耗）：\n"
                "```powershell\n"
                "& 'E:\\conda_envs\\aedrl\\python.exe' experiments/simple_ensemble_predictor/entertainment_pipeline.py\n"
                "```"
            )
        else:
            try:
                ent_rep = json.loads(ent_json_path.read_text(encoding="utf-8"))
            except Exception as exc:
                st.error(f"读取娱乐报告失败：{exc}")
                ent_rep = None

            if ent_rep:
                ent_led_sum = ent_rep.get("entertainment_ledger_summary", {})
                s1 = ent_led_sum.get("CONSENSUS_3OF3", {})
                s2 = ent_led_sum.get("MODEL_D_MAIN", {})
                c3_stats = ent_rep.get("consensus_3of3_stats", {})

                k1, k2, k3, k4 = st.columns(4)
                _kpi_card(
                    k1,
                    "样本外检验场次 (OOS)",
                    f"{ent_rep.get('oos_games', 0)} 场",
                    f"全量 {ent_rep.get('total_matches', 0)} 场（前 {ent_rep.get('warmup_games', 150)} 场预热）",
                )
                _kpi_card(
                    k2,
                    "策略1：3/3 全票精选净值",
                    f"¥{s1.get('final_bankroll', 10000.0):,.0f}",
                    f"{s1.get('n_bets', 0)}单｜胜率 {s1.get('hit_rate_ex_push', 0.0)*100:.1f}%｜ROI {s1.get('flat_roi', 0.0)*100:+.2f}%",
                )
                _kpi_card(
                    k3,
                    "策略2：模型D全赛程主推净值",
                    f"¥{s2.get('final_bankroll', 10000.0):,.0f}",
                    f"{s2.get('n_bets', 0)}单｜胜率 {s2.get('hit_rate_ex_push', 0.0)*100:.1f}%｜ROI {s2.get('flat_roi', 0.0)*100:+.2f}%",
                )
                h2h_c3 = c3_stats.get("h2h", {})
                _kpi_card(
                    k4,
                    "独赢 3/3 全票一致命中率",
                    f"{h2h_c3.get('hit_rate_3of3', 0.0)*100:.1f}%",
                    f"共 {h2h_c3.get('n_unanimous_3of3', 0)} 场（占比 {h2h_c3.get('share_of_games', 0.0)*100:.1f}%）",
                )

                # 1. 历史猜对率排行榜（A vs B vs C vs D vs Pinnacle）
                st.markdown("#### 🏆 历史猜对率排行榜（模型 A vs B vs C vs D vs Pinnacle 基准）")
                lb_data = ent_rep.get("leaderboard", {})
                mkt_names = {"h2h": "独赢 (H2H)", "spreads": "让分 (Spreads)", "totals": "大小分 (Totals)"}
                lb_rows = []
                for mkt_k in ("h2h", "spreads", "totals"):
                    mb = lb_data.get(mkt_k, {})
                    c3m = c3_stats.get(mkt_k, {})
                    if not mb:
                        continue
                    lb_rows.append(
                        {
                            "玩法赛道": mkt_names[mkt_k],
                            "模型A (进阶Elo+体能)": f"{mb.get('A', {}).get('accuracy', 0)*100:.1f}%",
                            "模型B (主客拆分+节奏)": f"{mb.get('B', {}).get('accuracy', 0)*100:.1f}%",
                            "模型C (SOS毕达+波动率)": f"{mb.get('C', {}).get('accuracy', 0)*100:.1f}%",
                            "模型D (融合模型)": f"{mb.get('D', {}).get('accuracy', 0)*100:.1f}%",
                            "Pinnacle 市场基准": f"{mb.get('sharp', {}).get('accuracy', 0)*100:.1f}%",
                            "3/3全票命中率": f"{c3m.get('hit_rate_3of3', 0)*100:.1f}% ({c3m.get('n_unanimous_3of3', 0)}场)",
                        }
                    )
                if lb_rows:
                    st.dataframe(pd.DataFrame(lb_rows), width="stretch", hide_index=True)

                # 2. 娱乐模拟账本净值曲线（策略1 vs 策略2）
                if ent_ledger_csv.exists():
                    st.markdown("#### 📈 娱乐模拟账户净值曲线（初始本金 ¥10,000，平推 ¥100/单，Push 退本计 0）")
                    ent_led_df = pd.read_csv(ent_ledger_csv)
                    ent_settled = ent_led_df[ent_led_df["status"].isin(["WON", "LOST", "PUSH"])].copy()
                    if not ent_settled.empty:
                        ent_settled["策略"] = ent_settled["strategy"].map(
                            {
                                "CONSENSUS_3OF3": "策略1: 3/3全票精选",
                                "MODEL_D_MAIN": "策略2: 模型D综合主推",
                            }
                        ).fillna(ent_settled["strategy"])
                        ent_settled["序号"] = ent_settled.groupby("策略").cumcount() + 1
                        ent_chart = (
                            alt.Chart(ent_settled)
                            .mark_line(strokeWidth=2.3)
                            .encode(
                                x=alt.X("序号:Q", title="已结算模拟注单序号"),
                                y=alt.Y("bankroll_after:Q", title="娱乐账户净值 (¥)", scale=alt.Scale(zero=False)),
                                color=alt.Color("策略:N", title="策略"),
                                tooltip=["策略", "market_type", "side", "odds", "status", "pnl_amt", "bankroll_after"],
                            )
                            .properties(height=260)
                        )
                        base_rule = (
                            alt.Chart(pd.DataFrame({"y": [10000.0]}))
                            .mark_rule(strokeDash=[5, 5], color="#94a3b8")
                            .encode(y="y:Q")
                        )
                        st.altair_chart(ent_chart + base_rule, width="stretch")

                # 3. 最新赛程三模型交叉对比表与大白话分析总结
                st.markdown("#### 🔎 最新赛程三模型交叉对比与大白话归因")
                if ent_latest_csv.exists():
                    lat_df = pd.read_csv(ent_latest_csv).tail(20).iloc[::-1].copy()
                    disp_rows = []
                    for r in lat_df.itertuples(index=False):
                        a_zh = to_chinese_team_name(str(r.away_team))
                        h_zh = to_chinese_team_name(str(r.home_team))
                        score_str = f"{int(r.away_score)}-{int(r.home_score)}" if pd.notna(r.home_score) else "未赛"
                        sp_l = f"{float(r.line_spreads):+.1f}" if pd.notna(r.line_spreads) else "—"
                        tot_l = f"{float(r.line_totals):.1f}" if pd.notna(r.line_totals) else "—"
                        disp_rows.append(
                            {
                                "日期": str(r.tipoff_utc)[:10],
                                "对阵 (客 @ 主)": f"{a_zh} @ {h_zh}",
                                "比分": score_str,
                                "A/B/C/D 主胜率": f"{r.p_h2h_A*100:.0f}% / {r.p_h2h_B*100:.0f}% / {r.p_h2h_C*100:.0f}% / {r.p_h2h_D*100:.0f}%",
                                "独赢共识": "🟢 3/3" if int(r.consensus_h2h) == 3 else "🟡 2/1",
                                "让分线 / 预期分差D": f"{sp_l} / {float(r.margin_D):+.1f}",
                                "总分线 / 预期总分D": f"{tot_l} / {float(r.total_D):.1f}",
                                "大白话归因分析": str(r.summary_zh),
                            }
                        )
                    st.dataframe(pd.DataFrame(disp_rows), width="stretch", hide_index=True)


if __name__ == "__main__":
    main()
