# ⚽ Football Match Prediction System（可解释足球赛事预测系统）

一个**零付费 API Key 开箱即用、纯本地运行、白盒可解释**的足球赛事预测与复盘系统。

融合 **去水市场赔率先验 / Elo 动态战力锚点 + 五维防重复计价边际残差 + Dixon-Coles 比分矩阵 + 4.5 万场历史训练机器学习融合模型 + 冬歇期断层衰减 + 防退化门禁滚动进化**，提供**淡绿色球场记分牌风 Web 看板**与 **CLI 命令行工具**。

---

## ✨ 核心特性

- **零 Key 开箱即用**：无需配置任何收费 API 密钥即可抓取实时未来 7 天欧洲主流赛程、DraftKings 公开赔率、实时积分榜动态 Elo、近 8 场射门质量 xG、Top 5 核心球员伤停、近 5 年 H2H 与 BBC / ESPN / Google News 赛前新闻。
- **双引擎择优融合（公式 vs 机器学习）**：
  - 经过 **10 个赛季 × 13 个欧洲联赛（39,348 场有效比赛，严格按时间切分防未来穿越）** 盲测对比验证；
  - **有实时赔率时**：由盲测第一的 **Dixon-Coles 混合公式（v1.2）** 主导（全 13 联赛与核心 7 联赛 Log-Loss 均跑赢收盘赔率），同时在看板同屏展示本地训练的 ML 模型作交叉对照；
  - **无实时赔率时（早盘 / 冷门杯赛）**：自动升级为 **ML 融合主引擎**（MLP + 逻辑回归 + LightGBM 泊松/1X2，6,711 场盲测显著跑赢纯公式 `p = 0.004`），并叠加线上实时伤停与赛前舆情。
- **五大可解释研判维度（D1～D5）**：
  - **D1 对手实力加权状态**：结合对手强弱 Sigmoid 加权、射门质量 xG、**惨败次战反弹 / 崩盘心理冲击**，以及经 3.2 万场实证校准的**冬歇期（19～45 天）真断层衰减机制**；
  - **D2 核心球员伤停与临场官宣首发**：区分长期伤缺（市场已定价折减）与赛前 1 小时突发轮换；
  - **D3 体能储备与密集赛程**：统计 7 天 / 14 天赛程负荷与休息天数，防守损耗高于进攻；
  - **D4 历史交锋与血仇德比压缩**：支持多级德比知识库（如 Tier 3 鲁尔德比自动压缩强弱差距、抬升平局概率）；
  - **D5 实时赛前舆情与 5 道防幻觉护栏**：内置零 Key 规则引擎，支持接入任意 OpenAI 兼容大模型（DeepSeek / Gemini / Qwen / Ollama），代码层强制 URL 白名单、事件去重、低可信源归零、高压催化剂温度平滑与残差封顶。
- **UVI 冷门/波动预警 & 自动复盘闭环**：输出 0～100 波动指数、0～5 球 Dixon-Coles 比分热力图、前后快照变化对比（`SnapshotDiff`）、赛后自动联网同步完赛比分入库、以及五维留一法（Leave-One-Factor-Out）功过归因。
- **冬歇期 / 半赛季滚动进化（`football evolve`）**：一行命令自动拉取最新完赛数据、执行跨赛季时间衰减加权训练，并通过**锁死盲测防退化门禁**验证，只有新版更准才自动晋级替换。

---

## 📊 10 赛季 × 13 欧洲联赛严格盲测成绩（锁死测试集 `25/26 + 26/27`）

数据切分：`17/18` 热身 → `18/19～23/24` 训练集（28,039 场）→ `24/25` 验证集（4,598 场）→ **`25/26 + 26/27` 锁死盲测集（6,711 场，其中核心 7 联赛 3,784 场）**。详细报告见 [`docs/05-formula-vs-ml-benchmark-report.md`](docs/05-formula-vs-ml-benchmark-report.md)。

| 赛道 | 模型 | Log-Loss ↓ | Brier Score ↓ | 命中率 Acc ↑ | 结论 |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **含赔率** | 去水市场收盘赔率基准 | 0.99750 | 0.59615 | 50.78% | 市场基准 |
| **含赔率** | **Dixon-Coles 混合公式（现行主引擎）** | **0.99704** | **0.59604** | 50.81% | **全 13 联赛 & 核心 7 联赛均第 1，跑赢赔率** |
| **含赔率** | 公式 + ML 融合 | 0.99740 | 0.59606 | 51.04% | 核心 7 联赛 Brier 最优（0.59539） |
| **无赔率** | Dixon-Coles 纯基本面公式 | 1.01434 | 0.60768 | 48.88% | 旧无赔率基准 |
| **无赔率** | **ML 融合升级（现行无赔率主引擎）** | **1.01122** | **0.60539** | **49.20%** | **配对 Bootstrap 显著胜出（`p = 0.004`）** |

> 仓库已内置训练好的轻量模型包 [`data/models/ml_bundle.joblib`](data/models/ml_bundle.joblib)（~943 KB），克隆后无需重训即可开箱使用双模式对比与无赔率 ML 升级！

---

## 🚀 快速开始（3 步启动）

需要 **Python 3.12+**。

### 方式一：使用 `uv`（推荐，极速隔离环境）

```bash
git clone https://github.com/NO10JAMAL/football-predictor.git
cd football-predictor
uv sync
uv run football web
```

### 方式二：使用标准 `pip`

```bash
git clone https://github.com/NO10JAMAL/football-predictor.git
cd football-predictor
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# macOS / Linux:      source .venv/bin/activate
pip install -e .
football web
```

启动后在浏览器访问 **http://127.0.0.1:8000** 即可使用可视化球场记分牌看板。

### 方式三：Docker 一键部署

```bash
docker compose up -d --build
# 访问 http://127.0.0.1:8000（数据库持久化保存在 ./data/）
```

---

## 🛠️ 常用 CLI 命令

```bash
# 1. 启动本机可视化 Web 看板（支持 --host 0.0.0.0 --port 8000）
uv run football web

# 2. 单场比赛实时预测（支持中英文队名/简称，可手工指定赔率）
uv run football predict 阿森纳 热刺 --date 2026-12-30
uv run football predict 沙尔克04 多特蒙德 --odds 5.20,4.20,1.58

# 3. 离线运行内置标杆演示（沙尔克 vs 多特鲁尔德比 + 曼联围堵大巴高压催化）
uv run football demo

# 4. 自动联网同步已踢完比赛的 90 分钟比分入库并完成复盘
uv run football sync-results

# 5. 查看历史复盘校准指标与五维留一法功过榜
uv run football stats

# 6. 下载 10 赛季 × 13 欧洲联赛免费历史赛程至 data/historical_csv/
uv run football download-data

# 7. 每过冬歇期/半赛季执行滚动进化（拉最新数据 -> 时间衰减重训 -> 盲测门禁通过才升级）
uv run football evolve

# 8. 运行全套自动化测试
uv sync --extra dev
uv run pytest -v
```

---

## 🔑 可选环境变量配置（非必填）

所有外部 API Key 均**非必填**。如需接入更强的深度大模型舆情抽取或欧洲专业赔率，复制 `.env.example` 为 `.env` 按需填写：

```bash
cp .env.example .env
```

支持接入任意 OpenAI 兼容模型（`LLM_BASE_URL` / `LLM_API_KEY` / `LLM_MODEL`，如 DeepSeek、Gemini、Qwen 或本机 Ollama）、`ODDS_API_KEY`（The Odds API）、`API_FOOTBALL_KEY`、`FOOTBALL_DATA_KEY`、`TAVILY_API_KEY` / `SERPER_API_KEY`。

---

## 📁 目录结构与技术文档

```text
├── config/
│   ├── model_params.yaml         # 实证校准参数与冬歇期衰减/安全围栏配置 (v1.2.0)
│   ├── derbies.yaml              # 欧洲死敌/德比烈度知识库
│   └── team_aliases.yaml         # 中英文队名与多源简称映射
├── data/
│   └── models/ml_bundle.joblib   # 预训练 10 赛季 × 13 联赛 ML 融合模型包 (943 KB)
├── docs/
│   ├── 01-system-architecture.md             # 系统架构与 SQLite ER 设计
│   ├── 02-judgment-methodology-protocol.md   # 防重复计价残差管线、五维数学公式与 UVI 协议
│   ├── 03-data-and-interface-protocol.md     # 数据源降级矩阵与 LLM 防幻觉护栏
│   ├── 04-backtest-calibration-report.md     # 9,004 场历史回测与 v1.1 参数校准报告
│   └── 05-formula-vs-ml-benchmark-report.md  # 4.5 万场公式 vs ML 严格盲测对比报告
├── src/football_predictor/
│   ├── domain/                   # 数据契约、配置加载、队名归一与完备度评估
│   ├── engine/                   # Anchor、D1~D5、Dixon-Coles、UVI、ML 特征与推理
│   ├── adapters/                 # 共享长连接池、ClubElo、ESPN、赔率与免 Key 新闻源
│   ├── storage/                  # 本地 SQLite 持久化与 TTL 缓存
│   ├── pipeline/                 # 实时编排、快照 Diff、复盘调参、回测、ML 训练与滚动进化
│   └── interfaces/               # Typer+Rich CLI 与 FastAPI 可视化 Web 看板
└── tests/                        # 24 项 pytest 单元测试与端到端集成测试
```

---

## ⚠️ 免责声明

本项目仅供**体育数据分析、统计学与机器学习研究及个人兴趣交流**使用，所有概率、预期进球及冷门预警均为基于公开历史与实时信息的定量参考模型输出，不构成任何形式的投注或投资建议。

## 📄 License

本项目基于 [MIT License](LICENSE) 开源。
