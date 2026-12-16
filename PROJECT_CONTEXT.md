# PROJECT_CONTEXT.md — NBA 赔率微结构量化系统全景维护档案

> **定位**：本项目是一套 **Top-Down（纯赔率微结构驱动）** 的 NBA 赛前量化定价与跨盘套利扫描系统，遵循《篮球赔率微结构模型_AI执行技术规范书-v2-AI版》。
> **当前状态**：云端全自动纸面模拟运行中（GitHub Actions 私有仓 + Release 持久化 + PushPlus/Bark 模式 2 推送）。
> **最后更新**：2026-12-15（基线版本 `v2.4-cloud-mode2`）

---

## 1. 项目目标与最终定调的战略结论

### 1.1 最终战略定调
经过 957 场真实 NBA 高频历史盘口数据的严格 Expanding Walk-Forward 大考与多窗口敏感性诊断，本项目正式锁定以下核心路线：

- **定价锚点**：**Pure Sharp（Pinnacle Power + Shin 双去水基准概率 $P_{\text{sharp}}$）**，**强制锁定 `use_residual_booster: false`（`booster=None`）**，不启用残差机器学习模型叠加预测。
- **盈利来源（Alpha 归因）**：放弃“比 Pinnacle 更懂赛果”的幻想，专注 **“跨盘狙击单家软盘临场滞后错价”**——当 Pinnacle 在临场完成定价更新而个别软盘（核心为 **Bet365、Unibet**）反应滞后、出现 **+3.0% ~ +12.0% 正 EV** 且报价实时在线时，以 1/8 凯利触发信号。

### 1.2 957 场 OddsPapi 真实 NBA 高频回测核心实证

数据来源：`data/oddspapi_nba_history.db`（957 场已结算 NBA 比赛、669,312 条赛前逐笔报价，按实盘 20 分钟网格 backward As-of 重采样），报告落盘于 `data/oddspapi_backtest_report.json` 与 `data/edge_landscape_report.json`。

| 实证维度 | 关键指标与结果 | 结论与工程决策 |
|---|---|---|
| **临场定价效率（T-30m / T-15m）** | Pure Sharp Log-Loss = **0.5665** / **0.5674**（Brier 0.1945 / 0.1949）；Tier 2 残差 LightGBM $\Delta\text{Log-Loss} = -0.00031$ / $-0.000007$（`GATE_PASS = False`），5 折温度缩放 `fold_alphas` 多数自动收缩为 **0.0**（T-30m 3/5 折为 0，T-15m 4/5 折为 0）。 | 临场独赢盘上 Pinnacle 已高度有效，强行叠残差模型只增方差；锁定 `use_residual_booster: false`。 |
| **中盘走势可预测性（T-6h / T-3h）** | 剔除收盘让分线选择偏差泄露后，纯 H2H 特征预测未来 Pinnacle 收盘位移的样本外相关系数仅 **$r = 0.005 \sim 0.039$**（接近随机游走）。 | 无法靠 H2H 盘口动量稳定提前预判 Pinnacle 走向；不采用中盘趋势博弈。 |
| **EV 边际收益拆解（2%~3% 区间）** | 在 T-6h / T-3h / T-1h / T-30m / T-15m 五个时间切片中，**EV 2%~3%** 边际区间的平均 CLV 全为负值（被去水误差与盘口噪声吞噬）。 | 放弃 `min_ev=0.02`（规则 B），收紧门槛至 **`min_ev=0.03`**（规则 C）。 |
| **【规则 C】跨盘扫货与死盘排雷（T-30m）** | 原始 35 笔均 CLV **+6.56%** / 平推 ROI **+34.74%**（`perm_p_vs_fair = 0.0291`）；剔除疑似死盘后 **27 笔活盘**均 CLV **+6.78%** / 平推 ROI **+38.85%**；最严活盘筛选 **21 笔**均 CLV **+7.58%** / 平推 ROI **+44.43%**（$p = 0.0383$）。 | 采纳【规则 C】并硬编码实盘“在线报价防死盘锁”，核心贡献软盘为 **Bet365** 与 **Unibet**。 |
| **让分/大小分多线大考（957 场）** | 新建零泄露多线库 `data/oddspapi_nba_multiline_history.db`（450 万条快照，`[1.50, 2.80]` + 赛前 12h 因果覆盖窗）；4 组 T-30m/T-15m Walk-Forward 残差 LightGBM **4/4 `GATE_PASS = False`**；跨盘错价 **100% 来自 `Pin-Alt-to-Soft-Main`**（移线滞后），收紧至因果 `Fresh_15m` 后事后活盘率达 **75%~89%**，`totals T-15m Rule_B` 达 `n=32, exact_CLV=+3.20%, ROI=+30.94%, p=0.0366`。 | 继续硬锁定 `use_residual_booster: false`；确认让分/大小分 Alpha 同样来自临场跨盘滞后。 |
| **纯主盘半分数换算代理（T-15m）** | 仅用 Pinnacle 单主盘 + Expanding 历史误差 $\hat{\sigma}_{\text{hist}}$（带整数盘 $\pm 0.5$ 连续性修正，$|L_{\text{soft}}-L_{\text{pin}}|\le 2.0$）：`totals` 拟合 `MAE=0.12%`、**Precision 100%**（`n=10, exact_CLV=+3.85%, ROI=+33.9%`）；`spreads` `MAE=0.46%`、**Precision 60%~75%**（`Fresh_30m Rule_B`: `n=8, exact_CLV=+5.10%, ROI=+67.9%, p=0.026`）。 | 采纳低成本落地路线：零新增副盘 API 费用，将 T-15m 纯主盘代理（`Rule_B min_ev=0.02` + 在线防死盘锁）接入**物理隔离影子复盘表**实测。 |
| **中盘走势预测证伪（T-6h/3h/1h）** | 957 场 Expanding WF 检验跨玩法 H2H 背离 + Steam 脉冲 + 跳线压力：主盘标签跳线 $\Delta L$ 可预测（$r=0.11\sim0.15$，Top 20% 方向命中率 **64%~73%**），但**固定盘口线真实概率位移 $\Delta p$ 为随机游走**（$r \in [-0.05, +0.08]$，因 `line_pressure` 已被当前赔率提前 Price-in），纯趋势与双信号叠加实战回测全线负 CLV。 | **正式彻底放弃“纯盘口中盘走势预测”路线**；纯盘口体系专注临场跨盘滞后错价，未来若要做中盘博弈须引入外部伤病/首发事件流。 |

---

## 2. 现行实盘参数与核心风控铁律

以下参数均直接对齐 `config/settings.yaml` 与 `scripts/run_live_scanner.py` 当前生效值：

| 参数类别 | 配置项 / 规则 | 当前生效值 | 说明与红线含义 |
|---|---|---|---|
| **规则 C 扫描门槛** | `channel_execution.mode` | `low_vig_ev` | 低抽水跨盘正 EV 模式 |
| | `min_ev` | **`0.030`**（3.0%） | 避开 2%~3% 负 CLV 噪声区 |
| | `max_ev_dirty_guard` | **`0.12`**（12.0%） | 超过 12% 视为疑似错盘/脏数据强制拦截 |
| | `max_odds` | **`3.00`** | 过滤高方差大冷门，聚焦主流赔率区间 |
| | `min_soft_deviating` | **`1`** | 允许单家滞后软盘触发（须通过防死盘锁） |
| **防死盘在线锁** | `filter_latest_poll_online_quotes()` | `last_seen_utc >= latest_poll_ts - 120s` | 目标软盘必须在**最近一次有效 API 轮询批次**内实时在线，严禁历史死价触发信号 |
| **仓位与敞口铁锁** | `kelly_fraction` | **`0.125`**（1/8 凯利） | 仅在真盘/实测样本 $N \ge 300$ 且 CLV > 0 后才评估放宽至 1/4 |
| | `max_single_match_pct` | **`0.015`**（1.5%） | 单场硬上限，且 `one_bet_per_match: true` |
| | `max_daily_exposure_pct` | **`0.080`**（8.0%） | 单 UTC 自然日总敞口硬上限 |
| **自动熔断机制** | `halt_max_drawdown` | **`0.150`**（15.0%） | 滚动回撤 $\ge 15\%$ 自动触发 `HALT_CIRCUIT_BREAKER` 停机锁单 |
| | `halt_rolling_100_clv` | **`0.000`**（0.0%） | 近 100 笔已结算主账本单均 CLV $< 0$ 自动触发熔断 |
| **上线安全锁** | `paper_trading` | **`true`** | 锁定纯纸面模拟盘，禁止自动真金下单 |
| | `use_residual_booster` | **`false`** | 锁定 `booster=None`，强制走 Pinnacle Power+Shin 基准定价 |
| **免费额度熔断** | `min_remaining_credits` | **`20`** | The Odds API `x-requests-remaining <= 20` 自动进入 `QUOTA_SLEEP` 休眠 |

---

## 3. 系统架构与核心文件地图

系统严格按 `Input（输入层）-> Process（特征与建模层）-> Output（决策、风控、推送与看板层）` 三层解耦：

| 目录 / 文件 | 核心职责 |
|---|---|
| `config/settings.yaml` | 全局配置（API 免费额度参数、10 家机构清单、规则 C、风控铁锁、模式 2 推送参数） |
| `config/feature_spec.yaml` | 5 大微结构簇共 23 个特征的规范定义 |
| `src/input/db_manager.py` | SQLite WAL 建表（5 张核心主表）、`last_seen_utc` 无变动去重写入、Windows 注册表环境变量回退读取 |
| `src/input/odds_collector.py` | The Odds API 免费优化采集器（禁用 `regions` 改用 `bookmakers<=10`、`markets=["h2h"]`、免费 `/events` 预检、额度休眠、`collector_runs` 日志落盘） |
| `src/input/cleaner.py` | 异常盘口清洗与基于 `last_seen_utc` 的零泄露 backward As-of 对齐 |
| `src/input/devig.py` | Power（`brentq`）与 Shin（`mberk/shin`）双去水引擎 |
| `src/input/nba_schedule_sync.py` | 30 支 NBA 球队英文标准化及中文队名映射（`NBA_TEAM_ZH_MAP`） |
| `src/input/sporttery_client.py` | 竞彩篮球低频只读比价客户端（优雅处理 567 校验，绝不用于训练主模型） |
| `src/process/microstructure.py` | 纯函数 `build_features()`（物理硬截断 `captured_utc <= as_of_utc`，杜绝未来泄露） |
| `src/process/baseline_logit.py` / `residual_lgbm.py` / `backtest_suite.py` | Tier 1 偏移逻辑回归、Tier 2 残差 LightGBM（含温度缩放 `alpha`）、Walk-Forward 统计检验与 `GATE_PASS` 套件 |
| `src/output/pricing_adapter.py` | 定价适配器（`booster=None` 时平滑回退至 Pinnacle 去水概率） |
| `src/output/decision_engine.py` | 规则 C 决策引擎（`TRIGGER_BET` / `NO_BET` / `HALT_CIRCUIT_BREAKER`） |
| `src/output/ledger_and_risk.py` / `monitoring.py` | 主账本 `paper_ledger` 原子写入、单场/单日风控、CLV 结算与 PSI 漂移监控 |
| `src/output/shadow_ledger.py` | **完全隔离**的三色影子复盘表 `shadow_daily_ledger`（🟢/🔵/🟣）、`system_kv_state`、`collector_runs` 与每日 CSV 导出 |
| `src/output/notifier.py` | Bark / PushPlus 推送通道、4 行极简绿卡模板、SQLite 防重轰炸日志 `notification_log` |
| `src/output/daily_digest.py` | 模式 2 早 9 点（北京时间）三合一早报组装与每日去重发送（支持 `--test` 手动预览推送） |
| `src/output/dashboard_app.py` | 浅色中文 5 页签 Streamlit 看板（极简绿卡零心算一键记账、主账本+强弱队 CLV、三色复盘曲线、风控锁、回测诊断） |
| `scripts/run_collector.py` | 单次（`--once`）或本地守护采集入口 |
| `scripts/run_live_scanner.py` | 临场扫描主脚本（含 `filter_latest_poll_online_quotes` 防死盘锁、影子表写入、模式 2 实时绿灯推送与早报触发） |
| `scripts/postgame_backfill.py` | 每日赛后 0 配额回补（免费 ESPN 终场比分 + 主/影子账本结算 + CLV 计算 + 导出 `daily_review_ledger.csv`） |
| `scripts/sync_cloud_db.ps1` | 本地一键从 GitHub Release `live-db` 同步最新云端数据库（同步前自动备份本地旧库） |
| `scripts/backfill_oddspapi_history.py` / `train_oddspapi_model.py` / `analyze_edge_landscape.py` | OddsPapi 免费历史高频回补、957 场正式 Walk-Forward 大考与规则 A/B/C 跨盘敏感性分析脚本 |
| `main.py` & `*.bat` | 本地快捷入口（`同步云端最新数据库.bat`、`打开实时网页看板.bat`、`一键启动全套模拟系统.bat`） |
| `tests/`（5 个文件共 **36 项测试**） | `test_devig.py`、`test_zero_leakage.py`、`test_positive_signal_recovery.py`、`test_risk_caps.py`、`test_shadow_and_digest.py` |

---

## 4. 云端自动化与数据持久化架构

项目托管于私有 GitHub 仓库，核心工作流定义在 `.github/workflows/nba_collector.yml`：

### 4.1 定时调度与配额控制
- **NBA 活跃窗口**：拆分标准 cron `cron: "7,27,47 21-23 * * *"` 与 `cron: "7,27,47 0-4 * * *"`（UTC 21:07–04:47，每 20 分钟错峰触发，每天 24 趟，消除区间与逗号混写隐患）。
- **赛后结算与周报 / 中盘巡检**：`cron: "7 11 * * *"`（UTC 11:07 = 北京时间 19:07，每日先跑赛后结算与备份，再跑扫描并在**每周六 19:00 BJ 后**触发周报）+ `cron: "15 17 * * *"`（UTC 17:15 巡检，共 2 趟/天）。
- **手动触发**：支持 `workflow_dispatch`（可选勾选 `backfill=true` 手动触发赛后回补与备份）。
- **并发锁**：`concurrency: { group: nba-collector-live-db, cancel-in-progress: false }`，杜绝并发写冲突。
- **免费额度核算**：每日 26 趟 × ~1 分钟/趟 ≈ 780 分钟/月（远低于 GitHub Actions 私有仓 **2,000 分钟/月** 免费上限）；配合免费 `/events` 预检，非比赛日/开赛后自动跳过 `/odds`，严格控制在 The Odds API **500 Credits/月** 免费额度内。

### 4.2 双 Release 持久化方案（零 `.db` 进 Git 历史）
1. **每次运行闭环**：从 Release `live-db` 下载 `nba_odds_market.db` -> 执行 `run_collector.py --once` & `run_live_scanner.py --once` -> 执行 `PRAGMA wal_checkpoint(TRUNCATE)` 将 WAL 合并回单文件 -> `gh release upload live-db --clobber` 覆盖上传。
2. **每日防损真备份（UTC 11:07 / 北京时间 19:07 批次）**：
   - 运行 `postgame_backfill.py` 完成终场比分、主账本与三色影子账本结算，导出 `daily_review_ledger.csv` 上传至 `live-db`。
   - 复制当日结算库为 `nba_odds_market_YYYY-MM-DD.db` 上传至独立 Release 标签 **`db-backups`**，自动清理超过 **14 天** 的日备份，**永久保留每月 1 号（`YYYY-MM-01.db`）月度快照**。

### 4.3 模式 2 手机推送规则（PushPlus / Bark）
所有密钥均通过 GitHub Secrets 注入（`ODDS_API_KEY`、`ODDSPAPI_API_KEY`、`PUSHPLUS_TOKEN`、`BARK_PUSH_URL`），代码内零硬编码：

- **每周六晚 7 点（北京时间 19:00）三合一周报**（复用周六 `11:07 UTC` 赛后结算后批次，由 `daily_digest_bj_weekday: 5` 与 `daily_digest_bj_hour: 19` 控制，按 `daily_digest_sent_date` 严格每周六仅发 1 条）：
  1. `【近7日结算复盘】`：近 7 天总场数，🟢绿灯 / 🔵蓝灯 / 🟣紫灯各自单数、胜负、虚拟盈亏与均 CLV，累计绿灯战绩、风控灯与 API 余量。
  2. `【明日赛程与三色状态】`：明日（周日）未开赛场次的推荐队伍、目标平台、当前赔率/底线价、建议注码或虚拟记账状态。
  3. `【☁️ 云端抓取体检｜过去 7 天】`（严格 4 行）：抓取量（成功次数/覆盖场次/7 天新增与累计条数/最新快照北京时间）、机构完整度（Pinnacle 到齐比例与场均机构数）、近 7 日赛后回补进度、剩余额度与异常预警（若 7 天新增为 0 / 采集报错 / Pinnacle 缺失 / API 余量 $\le 50$，顶部与本栏双标 `🔴`）。
- **临场 🟢 绿灯实时秒推**：仅当满足规则 C 且距开赛 **5~180 分钟** 内触发 4 行极简中文下单文案（同一场去重，除非赔率更高且 EV 再涨 $\ge 1.5\%$）；🔵 蓝灯与 🟣 紫灯**绝不**发实时推送。

---

## 5. 数据资产与免费额度边界

| 数据资产 / 接口 | 位置与体量 | 用途与隔离边界 | 免费配额与限流约束 |
|---|---|---|---|
| **实时云端库** `nba_odds_market.db` | GitHub Release `live-db`（本地通过 `sync_cloud_db.ps1` 只读同步） | 实时采集、纸面扫描、三色影子复盘、早报与看板展示；**严禁**写入历史回测或测试数据 | 永不 `git commit`；WAL 每次上传前 `TRUNCATE` |
| **历史高频回测库** `data/oddspapi_nba_history.db` | 仅存本地（已 `.gitignore`）：**957 场**已结算 NBA / **669,312 条**赛前快照 | 离线 Walk-Forward 训练、特征消融与规则敏感性研究 | 严禁污染 `nba_odds_market.db` |
| **The Odds API**（v4） | 实时盘口采集主力源 | 仅抓 `markets=["h2h"]`、`bookmakers<=10`（1 Credit/次） | **500 Credits/月**；`/events` 免费预检；余额 $\le 20$ 自动 `QUOTA_SLEEP` |
| **OddsPapi**（v4） | 历史高频补录源 | 历史逐笔赔率走免费 `/v4/historical-odds` | 常规接口 **250 次/月**；强制间隔 $\ge 3.2\text{s}$ + 429 指数退避；终场比分优先走免费 ESPN API（0 配额） |

---

## 6. 日常运维与下一阶段验收里程碑

### 6.1 日常轻量运维（本地不再挂机）
- **无需本地挂机跑采集器**：日常采集、扫描、结算与早报已 100% 迁移至 GitHub Actions 云端自动运行。
- **本地看盘两步走**：
  1. 双击 `同步云端最新数据库.bat`（或运行 `powershell -ExecutionPolicy Bypass -File scripts/sync_cloud_db.ps1`）拉取最新云端库；
  2. 双击 `打开实时网页看板.bat` 在浏览器查看极简绿卡、主账本与三色复盘曲线。
- **60 天防休眠提醒**：GitHub 会在仓库连续 **60 天无新 commit** 时自动暂停定时 Workflow；每 1~2 个月在 GitHub Actions 页面点击一次 `Enable workflow` 或提交一次小更新（如更新本档案变更日志）即可续期。

### 6.2 从纸面模拟切小资金真盘的验收里程碑
必须同时满足以下全部条件，才允许讨论解除 `paper_trading: true`：
1. **样本量达标**：云端实盘运行攒满 **50~100 笔** 已结算 🟢 绿灯主账本单（覆盖足够多真实比赛日）；
2. **定价优势成立**：主账本滚动 **平均 CLV 稳定 > 0**，且强队（$\le 2.0$）与冷门（$> 2.0$）分组均无系统性负偏差；
3. **实盘滑点可控**：通过看板一键记账实测“报警赔率 vs 实际成交赔率”滑点流失率，确认真实成交后的净优势未被滑点吃光（仍保留正 EV）；
4. **系统零故障**：云端抓取、Pinnacle 到齐率、防死盘锁与风控熔断连续运行无未解释异常。

---

## 7. 变更日志（Changelog）

> 约定：每次实质性改动（策略参数、风控规则、云端调度、数据库结构、核心模块）均按**日期倒序**在下方追加一行记录。

| 日期 | 版本 / Commit | 变更摘要 | 测试状态 |
|---|---|---|---|
| 2026-12-16 | `v2.12-euroleague-sandbox` | 接入【欧篮联（EuroLeague）40 分钟 FIBA 趣味多模型交叉预测与每日 22:00 实时模拟盘】：新增免费官方公开接口客户端 `src/input/euroleague_client.py`（主备双源+限流+本地缓存+22队三字码/中文映射）、扩展 `sporttery_client.py` 支持欧篮联筛选与567优雅降级、`models_abc.py` 参数化隔离40分钟赛制（Expanding基准分/波动率+欧洲高主场优势+双赛周体能+中立场归零，零影响NBA）、新增物理隔离沙盒表 `euroleague_daily_predictions`/`euroleague_daily_ledger` 与 `euroleague_live_runner.py`、`daily_live_runner.py` 支持 `--league nba\|euroleague\|all`、`postgame_backfill.py` 挂载异常隔离结算钩子，并在看板【🏀 趣味交叉预测】页签新增 NBA/欧篮联独立切换（零付费API消耗、零微信秒推） | 64/64 PASSED |
| 2026-12-16 | `v2.11-daily-panoramic-digest` | 升级 `src/output/daily_digest.py` 与 `config/settings.yaml` 为【每日 19:00 BJ 全景复盘简报】（复用每日 11:07 UTC 赛后结算批次、`daily_digest_sent_date` 按北京自然日严格去重、周六底部追加近 7 日周度累计小结）：只读整合主账本/CLV、三色影子盘、让分大小分二号模拟盘（最多展开 5 条明细）、竞彩模拟盘、独立沙盒趣味交叉预测与赛果（`mode=ro` 缺失容错）及 4 行精简云端运行体检，新增 PushPlus/Bark 文本长度防截断保护，不改动任何临场秒推与风控安全锁 | 61/61 PASSED |
| 2026-12-15 | `v2.10-daily-live-ensemble` | 升级趣味交叉预测支持【每日 22:00 BJ 封盘前实时预测 + 次日自动结算与累积复盘】：新增 `daily_live_runner.py`（零泄露合并历史与本地已完赛比分热身、体彩盘口对齐与断连降级、22:00 BJ 冻结锁、独立沙盒实时表 `live_daily_predictions`/`live_daily_ledger`、`postgame_backfill.py` 异常隔离结算钩子），升级看板【🏀 趣味交叉预测】双板块 + 957 场历史基准折叠，并调整页签顺序将模拟预测置前、风控铁锁与回测体检置后 | 60/60 PASSED |
| 2026-12-15 | `v2.9-entertainment-ensemble` | 升级物理隔离【NBA 趣味多模型交叉预测与娱乐模拟盘】：`models_abc.py` 新增 4天3战/≥3连客疲惫、主客场拆分净胜分与 EWM 节奏、SOS 毕达哥拉斯+球队波动率；新增 `entertainment_pipeline.py`（A/B/C/D 同场交叉对比、大白话中文归因、独立沙盒表 `shadow_entertainment_ensemble_ledger` 策略1/策略2、免费 ESPN 结算及 Markdown/CSV 复盘）；在 `dashboard_app.py` 新增静默第 8 页签【🏀 趣味交叉预测】（零微信推送、零额外付费 API） | 57/57 PASSED |
| 2026-12-15 | `v2.8-sporttery-shadow` | 新增物理隔离【竞彩篮球 22:00 模拟盘】：补齐 `sporttery_client.py` 大小分(`hilo`)/单固标记/停售时间与手动兜底；新增 `shadow_sporttery_ledger`（独立 10,000 本金、2 元向下取整、5.5 分大移线代理折算、`>15%` 伤停复核标、真单固/2串1/照妖镜对照组 + 防假 CLV 守卫）、本地 `run_sporttery_2140.py`（OddsPapi 免费配额≤200/月 + 21:42 专属去重推送）、赛后 CSV 导出及看板第 7 页签 | 53/53 PASSED |
| 2026-12-15 | `v2.7-st-account2` | 将让分/大小分影子表升级为完整【独立二号模拟盘】：向后兼容迁移 1/8 凯利（单场≤1.5%/单日≤8.0%）与实盘滑点字段、新增【📐 让分/大小分模拟】4 行专属去重实时推送、赛后独立 CSV 导出、周六周报最多 5 条逐笔明细展开，以及中文看板第 6 页签与一键记录实盘滑点 | 49/49 PASSED |
| 2026-12-15 | `v2.6-st-proxy-shadow` | 上线【方案 A】两级临场门控（`H2H <= 30m` + `Spreads/Totals 5~25m` 单场限 1 次，月耗压至 ~412 Cr）、`line_value` 兼容去重、物理隔离表 `shadow_st_proxy_ledger`（T-15m 纯主盘代理 Rule B + 防单快照假 CLV 守卫 + 整数盘 Push 退本）及周报代理影子汇总行 | 46/46 PASSED |
| 2026-12-15 | `v2.5-st-research` | 完成 957 场多线 `spreads`/`totals` 离线大考（4/4 `GATE_PASS=False`）、中盘走势预测证伪（$\Delta L$ 可预测但 $\Delta p$ 随机游走）及 T-15m 纯主盘半分数换算代理验证（`totals` 100% / `spreads` 60%~75% Precision），定调低成本影子表接入路线 | 43/43 PASSED |
| 2026-12-15 | `v2.5-weekly-digest` | 将早 9 点早报升级为**每周六晚 7 点（19:00 BJ / 11:00 UTC）周报**（近 7 日三色复盘 + 明日赛程 + 过去 7 天云端体检），并将 `nba_collector.yml` 每日赛后结算/备份调整至 `11:07 UTC`（19:07 BJ）且先结算后发周报 | 36/36 PASSED |
| 2026-12-15 | `v2.4-cron-fix` | 拆分 `nba_collector.yml` 标准 cron（`21-23` 与 `0-4` 分列）并取消 `daily_digest.py` 早报 3 小时上界（09:00 BJ 后当日首次有效扫描即发、靠 `daily_digest_sent_date` 严格去重），防 Actions 调度延迟漏发 | 36/36 PASSED |
| 2026-12-15 | `v2.4-docs` | 新增标准化项目交接档案 `PROJECT_CONTEXT.md` 与本地编程 AI 操作规范 `AGENTS.md` | 36/36 PASSED |
| 2026-12-14 | `d91c344` | 新增 `collector_runs` 采集日志表，在早 9 点早报底部合并 4 行【☁️ 云端抓取体检｜过去 24 小时】及双标 `🔴` 异常预警 | 36/36 PASSED |
| 2026-12-14 | `36a84ff` | 上线模式 2（隔离表 `shadow_daily_ledger` 三色分层复盘 + 早 9 点早报 + 5~180m 🟢 绿灯实时秒推）及 `db-backups` 14 天日备/月度永久快照 | 35/35 PASSED |
| 2026-12-14 | `rule-c-live` | 基于 957 场 OddsPapi 真实回测定调【规则 C】（`min_ev=0.03`, `max_ev_dirty_guard=0.12`, `max_odds=3.00`, `min_soft_deviating=1`）并上线防死盘在线锁与 PushPlus/Bark 推送 | 32/32 PASSED |
| 2026-12-14 | `v2.0-core` | 完成 MODULE 1~3 全栈落地（SQLite WAL + Power/Shin 去水 + 23 维零泄露微结构特征 + Walk-Forward 套件 + 1/8 凯利风控熔断 + Streamlit 浅色中文极简看板 + GitHub Actions 云端化） | 30/30 PASSED |
