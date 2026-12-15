# AGENTS.md — 本地编程 AI 操作规范与硬红线

> 在修改本仓库任何代码前，请先阅读 [PROJECT_CONTEXT.md](./PROJECT_CONTEXT.md) 了解系统全景、957 场真实回测结论与现行实盘参数。

## 1. 绝对不可逾越的 6 条硬红线

1. **严禁泄露密钥或提交二进制数据库**：
   - 严禁在任何受 Git 跟踪的文件（含 `.md` / `.py` / `.yaml` / `.yml`）中写入明文 `ODDS_API_KEY`、`ODDSPAPI_API_KEY`、`PUSHPLUS_TOKEN`、`BARK_PUSH_URL` 等敏感凭证；所有密钥必须通过环境变量或 GitHub Secrets 读取。
   - 严禁将 `data/*.db`、`data/*.db-wal`、`data/*.db-shm`、`data/raw/` 提交进 Git 历史；严禁向实时库 `data/nba_odds_market.db` 写入离线回测或测试假数据。
2. **严禁破坏主账本与影子表的物理隔离**：
   - `shadow_daily_ledger`（🟢/🔵/🟣 虚拟复盘）、`system_kv_state`、`collector_runs` **绝不允许**写入 `paper_ledger` / `clv_settlements`，也绝不允许影响滚动回撤与近 100 场 CLV 熔断判定。
3. **严禁引入未来函数与收盘选线泄露**：
   - `src/process/microstructure.py:build_features()` 必须保持纯函数特性并严格执行 `captured_utc <= as_of_utc` 物理截断；禁止用 `mins_to_tipoff <= 0` 的滚球盘污染赛前表。
   - 离线回测与特征构造严禁捏造不存在的高频时间点，严禁使用“按收盘让分线倒推/筛选”的前视泄露特征，严禁跳过 `last_seen_utc >= as_of_utc - tolerance` 的活跃校验。
4. **严禁擅自解除上线安全锁与规则 C 风控铁律**：
   - 未经用户明确指令，**严禁**将 `config/settings.yaml` 中的 `use_residual_booster: false` 改为 `true` 或将 `paper_trading: true` 改为 `false`。
   - 严禁弱化规则 C（`min_ev=0.030`、`max_ev_dirty_guard=0.12`、`max_odds=3.00`）、在线报价防死盘锁（`filter_latest_poll_online_quotes`）、1/8 凯利（`0.125`）、单场 `1.5%` / 单日 `8.0%` 敞口上限及 `15%` 回撤 / 负 CLV 自动熔断。
5. **严禁突破免费 API 额度防线**：
   - The Odds API 必须保持 `bookmakers<=10`（禁用 `regions`）、先调免费 `/events` 预检、剩余额度 `<= 20` 自动 `QUOTA_SLEEP`。
   - OddsPapi 历史抓取必须保持请求间隔 `>= 3.2s` 与 429 指数退避，严禁无上限消耗月度常规配额。
6. **严禁绕过反爬/验证机制**：
   - 遇第三方站点验证门（如体彩网 HTTP 567 或 OddsPortal 限制），只能优雅降级或跳过，严禁编写绕过/破解脚本。

## 2. 开发环境与验证交付闭环

- **Python 解释器（Windows 本地）**：`E:\conda_envs\aedrl\python.exe`（Python 3.10）。
- **每次修改代码必须完成以下 4 步闭环**：
  1. **全量回归测试**：运行 `& 'E:\conda_envs\aedrl\python.exe' -m pytest -v`，确保现有全部测试（当前 **36/36**）100% 通过；若新增核心逻辑，必须同步补充对应的单元测试。
  2. **敏感信息与脏文件自检**：执行 `git status` 与 `git diff`，确认无 `.db` 文件、无明文密钥混入暂存区。
  3. **同步更新变更日志**：若涉及策略参数、风控、表结构、云端调度或核心模块改动，必须在 `PROJECT_CONTEXT.md` 第 7 节【变更日志】顶部按日期倒序追加一行记录。
  4. **按需推送**：仅在测试全绿且用户要求推送时执行 `git commit` 与 `git push origin main`。

## 3. 常用只读/测试命令速查

```powershell
# 1. 运行全量单元测试
& 'E:\conda_envs\aedrl\python.exe' -m pytest -v

# 2. 发送一条早报预览测试推送到微信（不改写每日去重标记）
& 'E:\conda_envs\aedrl\python.exe' -m src.output.daily_digest --test

# 3. 从 GitHub Release 同步最新云端库到本地（自动备份旧库）
powershell -ExecutionPolicy Bypass -File scripts/sync_cloud_db.ps1
```
