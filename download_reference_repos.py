#!/usr/bin/env python3
"""
一键批量下载篮球纯赔率微结构（Top-Down）建模参考开源项目脚本
====================================================================
功能：
1. 自动在当前目录下创建 reference_repos/ 文件夹。
2. 优先使用本机 git 执行浅克隆 (git clone --depth 1)，速度极快且节省空间；
   如果本机未安装 git 或克隆失败，自动降级通过 HTTPS 下载 GitHub ZIP 源码包并解压。
3. 克隆完成后打印推荐的 Python 依赖安装命令。

使用方法（Windows PowerShell / CMD / macOS / Linux 通用）：
    python download_reference_repos.py
"""

import os
import shutil
import subprocess
import urllib.request
import zipfile
from pathlib import Path

TARGET_DIR = Path("reference_repos")

REPOS = [
    {
        "name": "value-betting-scanner",
        "owner": "zakariae-boui",
        "branch": "main",
        "role": "【主骨架】The Odds API + Pinnacle 幂次去水 + EV扫描 + 1/4凯利纸面账本 + CLV结算",
    },
    {
        "name": "value-bet-model",
        "owner": "mperi1208",
        "branch": "main",
        "role": "【回测骨架】Walk-Forward 时间滚动验证 + ML与基准盘去水对照实验 + CLV评估",
    },
    {
        "name": "Sports-Betting",
        "owner": "koltbern15",
        "branch": "main",
        "role": "【看板与存储】SQLite 赔率快照存储 + 盘口漂移追踪 + Streamlit 暗色可视化面板",
    },
    {
        "name": "shin",
        "owner": "mberk",
        "branch": "master",
        "role": "【去水核心库】Python 工业级 Shin 法去水实现（亦支持 pip install shin）",
    },
    {
        "name": "devig-science",
        "owner": "octopus444",
        "branch": "main",
        "role": "【去水对比】无 I/O 纯 Python 二元赔率去水（Multiplicative / Additive / Power）",
    },
    {
        "name": "pinnapi",
        "owner": "pinnapi",
        "branch": "main",
        "role": "【高阶实时流】Pinnacle 实时赔率、降赔预警与 Steam Move 检测 Python SDK",
    },
    {
        "name": "player-props-analyzer",
        "owner": "SportsGameOdds",
        "branch": "main",
        "role": "【NBA盘口聚合】87+ 机构 NBA 盘口聚合、共识线计算与快照落盘参考",
    },
    {
        "name": "NBA-Machine-Learning-Sports-Betting",
        "owner": "kyleskom",
        "branch": "master",
        "role": "【NBA基础设施】仅借鉴其 NBA 球队映射、赛程同步与 SQLite 赛果回填代码",
    },
]


def has_git() -> bool:
    return shutil.which("git") is not None


def clone_with_git(url: str, dest: Path) -> bool:
    try:
        subprocess.run(
            ["git", "clone", "--depth", "1", url, str(dest)],
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        return True
    except Exception as e:
        print(f"   [!] git clone 失败 ({e})，尝试改用 ZIP 下载...")
        return False


def download_zip(owner: str, name: str, preferred_branch: str, dest: Path) -> bool:
    branches = [preferred_branch, "main" if preferred_branch == "master" else "master"]
    for br in branches:
        zip_url = f"https://github.com/{owner}/{name}/archive/refs/heads/{br}.zip"
        tmp_zip = TARGET_DIR / f"{name}.zip"
        try:
            urllib.request.urlretrieve(zip_url, tmp_zip)
            with zipfile.ZipFile(tmp_zip, "r") as zf:
                zf.extractall(TARGET_DIR)
            extracted_dir = TARGET_DIR / f"{name}-{br}"
            if extracted_dir.exists():
                if dest.exists():
                    shutil.rmtree(dest)
                extracted_dir.rename(dest)
            tmp_zip.unlink(missing_ok=True)
            return True
        except Exception:
            tmp_zip.unlink(missing_ok=True)
            continue
    return False


def main():
    TARGET_DIR.mkdir(parents=True, exist_ok=True)
    use_git = has_git()
    print(f"目标目录: {TARGET_DIR.resolve()}")
    print(f"下载模式: {'Git 浅克隆 (自动 ZIP 兜底)' if use_git else '直接下载 GitHub ZIP 包'}")
    print("=" * 72)

    success_cnt = 0
    for idx, repo in enumerate(REPOS, 1):
        owner, name = repo["owner"], repo["name"]
        url = f"https://github.com/{owner}/{name}.git"
        dest = TARGET_DIR / name
        print(f"[{idx}/{len(REPOS)}] {owner}/{name}")
        print(f"   用途: {repo['role']}")

        if dest.exists() and any(dest.iterdir()):
            print(f"   [跳过] 目录已存在: {dest}")
            success_cnt += 1
            continue

        ok = False
        if use_git:
            ok = clone_with_git(url, dest)
        if not ok:
            ok = download_zip(owner, name, repo["branch"], dest)

        if ok:
            print(f"   [成功] 已保存至 {dest}")
            success_cnt += 1
        else:
            print(f"   [失败] 请手动访问下载: https://github.com/{owner}/{name}")

    print("=" * 72)
    print(f"完成：{success_cnt}/{len(REPOS)} 个参考项目已就绪。")
    print("\n建议下一步安装核心 Python 依赖（推荐在独立 conda/venv 环境中执行）：")
    print("  pip install shin lightgbm catboost scikit-learn scipy statsmodels pandas numpy requests aiohttp apscheduler streamlit pyyaml")


if __name__ == "__main__":
    main()
