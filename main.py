"""
main.py — NBA 纯赔率微结构量化系统【PyCharm 一键运行总控台】
================================================================================
使用方法：
  1. 不用敲任何终端命令！
  2. 直接在下方【一键运行配置区】修改 MODE（默认 "all"），然后点击 PyCharm 绿色运行按钮 ▶ 即可。
  3. 看板启动后会自动在浏览器弹出 http://localhost:8501 （控制台也会打印可点击链接）。
"""
from __future__ import annotations

import os
import subprocess
import sys
import threading
import time
import webbrowser
from pathlib import Path

# ==============================================================================
# 【一键运行配置区】—— 改这里，然后点 PyCharm 绿色运行按钮 ▶
# ==============================================================================
# 可选 MODE：
#   "all"        -> 一键启动【自动采集 + 模拟扫描 + 自动弹出网页看板】（最推荐）
#   "dashboard"  -> 只打开实时网页看板（自动跳转浏览器，不消耗 API 额度）
#   "once"       -> 单次联调：抓 1 次盘口 + 跑 1 次模拟扫描（仅消耗 1 Credit）
#   "collector"  -> 只运行 24/7 自动阶梯采集器
#   "scanner"    -> 只运行定时临场模拟扫描器（每 SCANNER_INTERVAL_MIN 分钟一次）
#   "backtest"   -> 跑 Walk-Forward 滚动回测并刷新 data/backtest_report.json
#   "import_csv" -> 导入本地 Kaggle CSV / Parquet 历史赔率（免费离线回测用）
MODE: str = "all"

# 常用参数（直接在这里修改，无需命令行参数）
SETTINGS_PATH: str = "config/settings.yaml"
DB_PATH: str | None = None          # None 表示使用 settings.yaml 里的 data/nba_odds_market.db
DASHBOARD_PORT: int = 8501          # 实时网页看板端口
AUTO_OPEN_BROWSER: bool = True      # 启动看板后自动在浏览器弹出网页
SCANNER_INTERVAL_MIN: int = 5       # 临场模拟扫描间隔（分钟）

# 离线导入 Kaggle 历史数据时填写（仅 MODE = "import_csv" 时生效）
KAGGLE_FILE_PATH: str = ""          # 例如 r"E:\data\nba_odds_2024.csv"
KAGGLE_ODDS_FORMAT: str = "decimal" # 可选: "decimal" | "american" | "hk"
# ==============================================================================

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))


def _open_browser_later(url: str, delay_sec: float = 2.5) -> None:
    def _worker() -> None:
        time.sleep(delay_sec)
        try:
            webbrowser.open(url)
        except Exception:
            pass

    threading.Thread(target=_worker, daemon=True).start()


def _launch_dashboard() -> None:
    url = f"http://localhost:{DASHBOARD_PORT}"
    app_file = str(ROOT_DIR / "src" / "output" / "dashboard_app.py")

    print("=" * 72)
    print(f"  🏀 正在启动 NBA 实时量化监控看板...")
    print(f"  👉 浏览器访问地址（可直接点击）：{url}")
    print("  🛑 停止运行：点击 PyCharm 红色停止按钮，或按 Ctrl+C")
    print("=" * 72)

    if AUTO_OPEN_BROWSER:
        _open_browser_later(url, delay_sec=2.5)

    cmd = [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        app_file,
        "--server.port",
        str(DASHBOARD_PORT),
        "--server.headless",
        "true",
    ]
    subprocess.run(cmd, cwd=str(ROOT_DIR), check=False)


def _run_all() -> None:
    """后台同时启动采集器 + 定时模拟扫描，前台启动 Streamlit 看板并自动弹出浏览器。"""
    from scripts.run_collector import run_daemon
    from scripts.run_live_scanner import scan_once

    def _collector_thread() -> None:
        try:
            run_daemon(SETTINGS_PATH, DB_PATH)
        except Exception as exc:
            print(f"[采集器异常] {exc}")

    def _scanner_thread() -> None:
        # 稍等 8 秒让首次采集落盘，再开始周期扫描
        time.sleep(8)
        while True:
            try:
                scan_once(settings_path=SETTINGS_PATH, db_path=DB_PATH)
            except Exception as exc:
                print(f"[模拟扫描异常] {exc}")
            time.sleep(max(1, SCANNER_INTERVAL_MIN) * 60)

    print("🚀 [1/3] 后台启动 24/7 自动阶梯采集器...")
    threading.Thread(target=_collector_thread, name="collector", daemon=True).start()

    print(f"🚀 [2/3] 后台启动临场模拟扫描器（每 {SCANNER_INTERVAL_MIN} 分钟扫描一次）...")
    threading.Thread(target=_scanner_thread, name="scanner", daemon=True).start()

    print("🚀 [3/3] 启动 Streamlit 实时网页看板...")
    _launch_dashboard()


def main() -> None:
    os.chdir(ROOT_DIR)
    mode = MODE.strip().lower()

    if mode == "all":
        _run_all()
    elif mode == "dashboard":
        _launch_dashboard()
    elif mode == "once":
        from src.input.odds_collector import OddsCollector
        from scripts.run_live_scanner import scan_once

        collector = OddsCollector(settings_path=SETTINGS_PATH, db_path=DB_PATH)
        poll_res = collector.poll_once()
        collector.backfill_scores(days_from=3)
        scan_res = scan_once(settings_path=SETTINGS_PATH, db_path=DB_PATH)
        print("\n✅ 单次采集完成：", poll_res)
        print("✅ 单次模拟扫描完成：", scan_res)
    elif mode == "collector":
        from scripts.run_collector import run_daemon

        run_daemon(SETTINGS_PATH, DB_PATH)
    elif mode == "scanner":
        from scripts.run_live_scanner import scan_once

        print(f"🚀 启动定时模拟扫描器（每 {SCANNER_INTERVAL_MIN} 分钟一次）...")
        try:
            while True:
                scan_once(settings_path=SETTINGS_PATH, db_path=DB_PATH)
                time.sleep(max(1, SCANNER_INTERVAL_MIN) * 60)
        except KeyboardInterrupt:
            print("模拟扫描器已停止。")
    elif mode == "backtest":
        cmd = [sys.executable, str(ROOT_DIR / "scripts" / "run_backtest.py")]
        subprocess.run(cmd, cwd=str(ROOT_DIR), check=False)
    elif mode == "import_csv":
        if not KAGGLE_FILE_PATH:
            raise ValueError("请先在 main.py 顶部填写 KAGGLE_FILE_PATH（本地 .csv 或 .parquet 文件路径）！")
        from scripts.import_kaggle_odds import import_historical_odds_file

        res = import_historical_odds_file(
            input_path=KAGGLE_FILE_PATH,
            db_path=DB_PATH or "data/nba_odds_market.db",
            settings_path=SETTINGS_PATH,
            odds_format=KAGGLE_ODDS_FORMAT,
        )
        print("✅ Kaggle 历史数据导入完成：", res)
    else:
        raise ValueError(
            f"未知 MODE={MODE!r}，可选值：'all' | 'dashboard' | 'once' | 'collector' | 'scanner' | 'backtest' | 'import_csv'"
        )


if __name__ == "__main__":
    main()
