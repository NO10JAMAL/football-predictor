# ⚽ 绿茵赛前前瞻 — 可解释足球赛事预测与战术分析系统

<p align="center">
  <strong>零付费 API Key 开箱即用 · 纯本地运行 · 白盒可解释 · 双引擎融合 · 全员赛季定妆照与战术对位</strong>
</p>

<p align="center">
  <img alt="Python 3.12+" src="https://img.shields.io/badge/Python-3.12%2B-144A32?style=flat-square&logo=python&logoColor=white" />
  <img alt="FastAPI" src="https://img.shields.io/badge/Web-FastAPI%20%2B%20Zero--Build%20UI-1F6B47?style=flat-square&logo=fastapi&logoColor=white" />
  <img alt="Tests" src="https://img.shields.io/badge/Tests-28%20pytest%20passing-198754?style=flat-square" />
  <img alt="Benchmark" src="https://img.shields.io/badge/Benchmark-39%2C348%20Matches%20%C3%97%2013%20Leagues-2B5B84?style=flat-square" />
  <img alt="License" src="https://img.shields.io/badge/License-MIT-4A6154?style=flat-square" />
</p>

![绿茵赛前前瞻主界面 — 球场记分牌与双引擎交叉验证](docs/images/01-hero-scoreboard.png)

---

## 📖 项目简介

**Football Match Prediction System（绿茵赛前前瞻）** 是一套面向足球爱好者与体育数据分析研究者的**纯本地、零服务器成本、白盒可解释**足球赛前预测与复盘系统。

与只给一个黑盒数字的“猜比分脚本”不同，本项目把**定量概率建模**、**历史大数据机器学习**与**面向球迷的交互式战术复盘看板**整合在一起：

- **无需任何收费 API Key**：克隆安装后直接联网拉取英超、西甲、意甲、德甲、法甲与欧冠未来 7 天赛程、实时盘口赔率、全球 ClubElo 实力榜、全赛事近期战绩（含欧冠与国内杯赛、自动剔除友谊赛）、近 30 天真实首发阵型、球员官方赛季定妆照与赛前权威新闻；
- **纯球迷化白盒解读**：不仅给出 90 分钟胜平负、预期进球与 0–5 球比分分布，更将影响胜负的**五大看点**、**冷门/爆冷指数**、**近 30 天预测首发阵型图**、**4 组关键战术对位**与**核心球员六维雷达 PK** 可视化呈现；
- **39,348 场严格盲测 + 自动复盘进化**：融合经 10 个赛季欧洲联赛验证的 **Dixon-Coles 校准公式（v1.2）** 与 **本地机器学习模型（MLP + 逻辑回归 + LightGBM）**，并内置赛后自动同步完赛比分、五维功过归因与防退化门禁滚动进化闭环。

---

## 🖼️ 功能全景图解

### 1. 比赛日赛程横带、球场 LED 记分牌与双引擎交叉验证

顶部采用英超/BBC 风格比赛日赛程横带，覆盖**英超、西甲、意甲、德甲、法甲、欧冠**六大赛事，配备高对比度球场深绿左右翻页按钮与滚轮横向滑动，并自动标注「实时盘口」或「德比战」标签。

点选任意场次后，主视觉区以**主客队球衣主色调 106° 对角切分球场记分牌**呈现：
- **球队核心概览**：官方队徽、动态 ClubElo 实力值、距上一战休整天数、以及近 5 场**全赛事正式赛程**胜平负走势圆点；
- **场边滚动 LED 信息条 & 爆冷指数（0–100）**：一眼识别强弱清晰局、舆论高压局或防线承压冷门风险；
- **胜平负概率 & 双视角交叉验证**：主概率条下方叠加机构盘口参考线，并同屏对比 **「综合战术模型」** 与 **「AI 历史大数据（10 赛季欧洲联赛）」**，有盘口时由稳健的校准公式主导，无盘口早盘/杯赛自动切换 AI 大数据融合主引擎。

*(界面实拍见页面顶部首图)*

---

### 2. 五大看点背靠背对比、最可能比分与主力出勤定妆照

![五大看点走势拆解与关键球员出勤](docs/images/02-five-factors.png)

- **五大看点 0–10 分背靠背双色柱**：以主客球衣色从中心轴向左右展开，直观呈现双方在**近期状态与对手含金量、核心球员与伤停阵容、体能储备与赛程负荷、历史交锋与德比战意、赛前新闻与更衣室动态**上的此消彼长；
- **情绪冲击与休赛期识别**：自动识别强队惨败反弹、连败崩盘承压、以及经 3.2 万场实证校准的**冬歇期（19–45 天）旧状态衰减**，并在维度标题旁打上风险标签；
- **赛前热点新闻引用**：内置 5 道代码层防幻觉护栏（URL 白名单、事件去重、低可信源归零、高压催化平滑、单队残差封顶），每条舆情要点均附可点击的原始媒体出处；
- **右侧速览区**：集中展示 Top 5 最可能比分、全场 3 球及以上 / 双方都有进球概率，以及双方核心球员的赛季定妆照与出勤状态。

---

### 3. 近 30 天预测首发绿茵阵型图、全员官方定妆照与 4 组关键对位

![近 30 天预测首发阵型图与 4 组战术对位](docs/images/03-tactical-pitch-matchups.png)

- **基于真实近月比赛自动推演 11 人阵型**：复用近 30 天已完成正式赛的真实首发位置与出勤频次，通过**匈牙利算法（全局最优分配）** 自动落位三中卫 / 四后卫各类主流阵型；若临场伤停或轮休则自动由近月替补顶位并标注 **「替」**，赛前 1 小时官宣首发后自动切换官方名单；
- **全员透明赛季定妆照（免 Key · 30 天本地缓存）**：内置三级免费头像解析（ESPN 阵容原生头像 → 英超官方 FPL 赛季定妆照全量缓存 → FotMob 公开搜索五大联赛高清大头照），支持巴西/西葡语多段中间名精准匹配，加载异常自动无痕兜底球衣号码徽章；
- **4 组关键战术对位卡联动**：自动提炼**锋卫焦点对决、左路走廊碰撞、右路走廊碰撞、中场枢纽博弈** 4 组核心对抗；点击任意对位卡或球场上的任意球员，绿茵场立即绘制金色 **`VS`** 连线并同步驱动下方六维雷达图。

---

### 4. 核心球员六维数据雷达图 PK（11 人自由切换）

![核心球员六维数据雷达图 PK](docs/images/04-player-radar-pk.png)

- **三处实时联动**：支持点击绿茵阵型图球员、点击 4 组战术对位卡、或通过右上角主客 11 人下拉框任意配对 PK（也可一键「切回双方头牌核心对比」）；
- **真实统计驱动的六大维度**：基于本赛季与近 30 天真实比赛统计换算**进球火力、助攻创造、射门威胁、突破牵制、对抗防守、出勤稳定** 6 项指标（满分 100），右侧辅以背靠背对比条与原始数据卡片（近月首发/进球/助攻/射正/造犯规与本季累计数据）。

---

### 5. 90 分钟常见比分概率热力图（0–5 球）

![90 分钟常见比分概率分布热力图](docs/images/05-score-matrix.png)

- 由双变量 **Dixon-Coles 低比分相关性修正模型** 计算 0–5 球完整 36 格比分概率矩阵；
- 绿色越深表示出现概率越高，深绿边框标出最热门比分组合，帮助直观判断小球僵局、单边大胜或对攻格局。

---

### 6. 历史战绩追踪、自动同步比分与五维功过复盘

![历史战绩与五维复盘贡献榜](docs/images/06-history-review.png)

- **全自动跨周完赛同步**：页面与 CLI 均支持自动联网检索已踢完比赛的 90 分钟官方比分并写入本地 SQLite（兼容五大联赛、欧冠及各国国内杯赛）；
- **预测准度看板与留一法功过榜**：自动统计已完赛场次的胜平负首选命中率、概率准确度评分以及**相对机构盘口的领先幅度**；同时通过**五维留一法（Leave-One-Factor-Out）** 量化每个看点究竟是拉近了真实赛果（绿色记功）还是判断偏了（红色记过）；
- **赛前走势快照回看**：每次重复分析同一场比赛（例如「赛前 2 天早盘」→「赛前 1 小时官宣首发」）都会自动归档快照并生成 `SnapshotDiff`，点击表格右侧「赛前变化」可完整回放胜率与爆冷指数演变过程。

---

### 7. 球场战术雷达动态加载器

![球场战术雷达动态加载动画](docs/images/07-stadium-loader.png)

分析单场比赛时呈现深绿球场风格战术雷达扫描动效，配合 4 阶段实时进度胶囊（`① 球队实力与战绩` → `② 近 30 天首发与定妆照` → `③ 赛前盘口与热点新闻` → `④ 90 分钟比分与对位`），清晰反馈数据汇集进度，并原生兼容系统 `prefers-reduced-motion` 减弱动效偏好。

---

## 🧠 核心算法与防重复计价架构

传统规则模型容易把「强队最近连胜」在赔率里算一遍、在状态里再加一遍，造成极端过拟合。本项目采用**双层混合残差架构**：

```text
  市场去水盘口（无盘口自动降级 ClubElo 战力） ──▶ 基准期望进球先验 (λ₀_home, λ₀_away)
                                                          │
        ┌────────────── 五维防重复计价边际残差 (Δlnλ) ──────────────┐
        │  D1 对手加权状态 + xG + 惨败情绪冲击 + 冬歇期真断层衰减    │
        │  D2 核心伤停折减（区分市场已定价老伤 vs 临场突发缺阵）      │
        │  D3 7天/14天密集赛程与休整天数（防守体能损耗 > 进攻）      │
        │  D4 历史交锋与多级死敌德比强弱压缩（抬升平局权重）          │
        │  D5 赛前新闻双维建模（方向残差 + 波动增幅，5道硬护栏）      │
        └──────────────────────────┬──────────────────────────────┘
                                   ▼
             Dixon-Coles 0–5 球矩阵 & 1X2 概率 ◀──▶ 本地 10 赛季 ML 融合引擎
                                   │                      (无盘口自动切主引擎)
                                   ▼
            UVI 爆冷预警 (0-100) + SnapshotDiff + 赛后复盘留一法 + Evolve 防退化进化
```

### 零 Key 多级数据降级矩阵

| 数据维度 | 主数据源（免 Key / 自动） | 可选增强 Key（`.env`） | 本地缓存 & 兜底机制 |
| :--- | :--- | :--- | :--- |
| **赛程 / 比分 / 首发 / 伤停** | ESPN 公开全赛事 JSON（剔除友谊赛） | API-Football / Football-Data | SQLite 缓存 + 跨周完赛回查 |
| **赛前赔率** | ESPN DraftKings 公开盘口 | The Odds API / 手动录入 | 无赔率自动降级 ClubElo + ML 主引擎 |
| **球队实力与射门质量** | ClubElo 实时 API + ESPN 射门/xG | — | 欧陆俱乐部重音剥离防撞名解析（96+ 队） |
| **球员赛季定妆照** | ESPN 原生 → 英超官方 FPL → FotMob 公开索引 | — | SQLite 30 天本地缓存 + 球衣号兜底 |
| **赛前热点新闻与解读** | BBC / ESPN / Google News RSS + 内置规则引擎 | 任意 OpenAI 兼容大模型（DeepSeek/Gemini/Ollama）+ Tavily | 代码层 5 道防幻觉硬护栏 |

---

## 📊 10 赛季 × 13 欧洲联赛严格盲测成绩（39,348 场）

为杜绝未来穿越，全量历史回测严格按赛季时间轴切分：`17/18` 热身 → `18/19～23/24` 训练集（28,039 场）→ `24/25` 验证集（4,598 场）→ **`25/26 + 26/27` 锁死盲测集（6,711 场，核心 7 联赛 3,784 场）**。详细实证报告见 [`docs/05-formula-vs-ml-benchmark-report.md`](docs/05-formula-vs-ml-benchmark-report.md)。

| 赛道 | 模型 | Log-Loss ↓ | Brier Score ↓ | 命中率 Acc ↑ | 盲测结论 |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **含赔率** | 去水市场收盘赔率基准 | 0.99750 | 0.59615 | 50.78% | 市场基准 |
| **含赔率** | **Dixon-Coles 混合公式（v1.2 主引擎）** | **0.99704** | **0.59604** | 50.81% | **全 13 联赛 & 核心 7 联赛均第 1，跑赢盘口** |
| **含赔率** | 公式 + ML 融合 | 0.99740 | 0.59606 | **51.04%** | 核心 7 联赛 Brier 最优（0.59539） |
| **无赔率** | Dixon-Coles 纯基本面公式 | 1.01434 | 0.60768 | 48.88% | 旧无赔率基准 |
| **无赔率** | **ML 融合升级（无盘口主引擎）** | **1.01122** | **0.60539** | **49.20%** | **配对 Bootstrap 显著胜出（`p = 0.004`）** |

> 仓库已预置训练好的轻量模型包 [`data/models/ml_bundle.joblib`](data/models/ml_bundle.joblib)（~943 KB），克隆后无需重训即可开箱体验双引擎交叉验证与无盘口 ML 自动升级；每过冬歇期或半赛季运行 `uv run football evolve` 可自动拉取最新完赛数据、执行时间衰减加权训练，并通过**锁死盲测防退化门禁**安全晋级。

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

启动后打开浏览器访问 **http://127.0.0.1:8000** 即可使用可视化球场记分牌看板。

### 方式三：Docker 一键部署

```bash
docker compose up -d --build
# 访问 http://127.0.0.1:8000（SQLite 数据库持久化保存在 ./data/）
```

---

## 🛠️ 常用 CLI 命令

```bash
# 1. 启动本机可视化 Web 看板（支持 --host 0.0.0.0 --port 8000）
uv run football web

# 2. 单场比赛实时预测（支持中英文队名/简称，可手工覆盖赔率）
uv run football predict 阿森纳 热刺 --date 2026-12-30
uv run football predict 沙尔克04 多特蒙德 --odds 5.20,4.20,1.58

# 3. 离线运行内置经典案例（鲁尔德比压缩 + 赛前舆论高压催化）
uv run football demo

# 4. 自动联网同步已踢完比赛的 90 分钟官方比分并完成复盘入库
uv run football sync-results

# 5. 查看历史复盘准确度与五维留一法功过榜
uv run football stats

# 6. 下载 10 赛季 × 13 欧洲联赛免费历史赛程至 data/historical_csv/
uv run football download-data

# 7. 每过冬歇期/半赛季执行滚动进化（拉最新数据 -> 时间衰减重训 -> 盲测门禁验证）
uv run football evolve

# 8. 运行全套 28 项自动化测试
uv sync --extra dev
uv run pytest -v
```

---

## 🔑 可选环境变量配置（非必填）

所有外部 API Key 均**非必填**。如需接入大模型深度舆情抽取或专业赔率源，复制 `.env.example` 为 `.env` 按需填写：

```bash
cp .env.example .env
```

支持接入任意 OpenAI 兼容模型（`LLM_BASE_URL` / `LLM_API_KEY` / `LLM_MODEL`，如 DeepSeek、Gemini、Qwen 或本机 Ollama）、`ODDS_API_KEY`（The Odds API）、`API_FOOTBALL_KEY`、`FOOTBALL_DATA_KEY`、`TAVILY_API_KEY` / `SERPER_API_KEY`。

---

## 📁 目录结构与技术文档

```text
├── config/
│   ├── model_params.yaml         # 实证校准参数、冬歇期真断层衰减与安全围栏 (v1.2.0)
│   ├── derbies.yaml              # 欧洲死敌/德比烈度知识库
│   └── team_aliases.yaml         # 五大联赛 96+ 支球队中英文别名与多源简称映射
├── data/
│   └── models/ml_bundle.joblib   # 预训练 10 赛季 × 13 联赛 ML 融合模型包 (943 KB)
├── docs/
│   ├── images/                   # 本 README 内嵌的 7 张真实运行界面高清截图
│   ├── 01-system-architecture.md             # 系统架构与 SQLite ER 设计
│   ├── 02-judgment-methodology-protocol.md   # 防重复计价残差管线、五维数学公式与 UVI 协议
│   ├── 03-data-and-interface-protocol.md     # 数据源降级矩阵与 LLM 防幻觉护栏
│   ├── 04-backtest-calibration-report.md     # 9,004 场历史回测与 v1.1 参数校准报告
│   └── 05-formula-vs-ml-benchmark-report.md  # 4.5 万场公式 vs ML 严格盲测对比报告
├── src/football_predictor/
│   ├── domain/                   # 数据契约、配置加载、重音防撞名队名解析与完备度评估
│   ├── engine/                   # Anchor、D1~D5、Dixon-Coles、UVI、ML 特征与推理引擎
│   ├── adapters/                 # 共享连接池、ClubElo、ESPN 全赛事/首发、赔率与免 Key 新闻源
│   ├── storage/                  # 本地 SQLite 持久化与 TTL 缓存
│   ├── pipeline/                 # 实时编排、快照 Diff、复盘调参、回测、ML 训练与滚动进化
│   └── interfaces/
│       ├── cli.py                # Typer + Rich 命令行入口
│       └── web/                  # FastAPI + 淡绿球场记分牌 UI + 首发阵型/对位/雷达 + 定妆照解析
└── tests/                        # 28 项 pytest 单元测试与端到端集成测试
```

---

## ⚠️ 免责声明

本项目仅供**体育数据分析、统计学与机器学习研究及个人兴趣交流**使用，所有概率、预期进球、阵型推演及冷门预警均为基于公开历史与实时信息的定量参考模型输出，不构成任何形式的投注或投资建议。

## 📄 License

本项目基于 [MIT License](LICENSE) 开源。
