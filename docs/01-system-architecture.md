# 足球赛事预测系统 — 整体系统架构设计

> **文档版本**：v1.0  
> **适用范围**：欧洲主流联赛（五大联赛）、次级主流联赛（英冠/德乙/西乙等）、欧战（欧冠/欧联/欧协联）及国内杯赛（90 分钟常规时间预测）  
> **运行形态**：纯本地运行（Python 核心预测引擎 + 本机 Web 看板 / CLI + 本地 SQLite 单文件存储，零服务器租赁成本）

---

## 1. 设计目标与差异化定位

### 1.1 系统目标
本系统面向足球比赛赛前研判，针对任意输入的欧洲职业对阵，输出四类高可解释性成果：
1. **校准概率分布**：90 分钟常规时间胜 / 平 / 负概率、主客队预期进球（$\lambda_H^*, \lambda_A^*$）、最可能比分矩阵（Top Scorelines）及大小球/双方进球倾向。
2. **冷门与高波动预警（UVI）**：显式量化比赛的不确定性与冷门风险，区分“稳胆格局”与“高压/德比高熵局”。
3. **五维因子逐项归因**：将最终预测拆解为**先验基准 + 五大维度边际残差**，每项结论均附原始数据指标或新闻来源 URL，拒绝黑盒拍脑袋。
4. **赛前双阶段快照对比 & 赛后复盘闭环**：支持对比早盘初评（T-24h~48h）与官宣首发终评（T-45m~60m）的概率变动，并在赛后自动回填真实赛果，追踪模型相对市场的超额预测能力（Skill Score）。

### 1.2 与现有 GitHub 开源仓库的差异化定位
调研表明，现有开源项目如 `Football-Skill/football-match-forecasting`、`IanDublew/QuantIntelli`、`FootballGPT/football-model`、`jeffreyfernandezmero/GoalMine` 已验证了“定量基线 + LLM 新闻修正”的可行性，但本系统针对实战痛点强化了五项独有机制：
- **防重复计价（Anti-Double-Counting）**：以去水市场赔率为先验锚点时，五维因子严格计算**边际超额残差**而非重复叠加绝对实力；无赔率时自动无缝切换为 ClubElo 独立基线。
- **对手实力加权 + 虐菜边际递减**：基于跨级别连续 Elo 刻画对手含金量，并对弱队大比分刷球做对数折损。
- **非线性舆情催化建模**：区分“确定性硬冲击（伤停/罢训/复出）”与“高压催化剂（球迷围堵大巴/下课边缘）”，拒绝简单情绪正负线性扣分。
- **死敌德比“差距压缩”机制**：内置欧洲德比知识库，在强弱悬殊的德比战（如沙尔克 vs 多特蒙德）中显式压缩期望实力差并抬升低比分平局相关性。
- **纯本地零成本与可插拔降级**：所有外部数据均走统一适配器与缺失降级协议，个人电脑即开即用。

---

## 2. 总体分层架构

系统采用 **六层解耦架构**，核心预测引擎完全独立于外部数据源与前端界面，便于独立单测、离线回测及后续平滑迁移上云或封装为 MCP 服务。

```mermaid
flowchart TD
    subgraph L6["交互与展示层 (Local UI & CLI)"]
        WEB["本地 Web 看板 (FastAPI + HTMX/ECharts, localhost:8000)"]
        CLI["命令行工具 (Typer CLI: predict / diff / review / tune)"]
    end

    subgraph L5["编排与工作流层 (Orchestrator)"]
        ORC["预测编排器 (MatchPredictionOrchestrator)"]
        DIFF["快照对比引擎 (SnapshotDiffEngine)"]
        REV["赛后复盘与离线调参器 (ReviewAndCalibrator)"]
    end

    subgraph L4["预测引擎层 (Hybrid Prediction Core)"]
        ANCHOR["先验锚点层: 去水赔率反解 λ / 无赔率降级 ClubElo"]
        F1["D1 对手加权状态引擎"]
        F2["D2 核心球员状态与轮换引擎"]
        F3["D3 7d/14d 体能与赛程引擎"]
        F4["D4 H2H 与死敌德比引擎"]
        F5["D5 LLM 实时舆情与事件催化引擎"]
        DC["Dixon-Coles 概率合成与冷门预警引擎 (UVI)"]
    end

    subgraph L3["标准化与容错层 (Canonical & Fallback)"]
        NORM["实体对齐与队名映射 (TeamResolver)"]
        DEGRADE["数据完备度评估与优雅降级器 (DegradationGuard)"]
        CACHE["本地 TTL 缓存层 (SQLite / Disk Cache)"]
    end

    subgraph L2["可插拔数据适配层 (Data Adapters)"]
        A_FIX["赛程/比分/首发/赔率 Adapter (API-Football / Football-Data / Odds API)"]
        A_ELO["跨级别战力 Adapter (ClubElo CSV/API)"]
        A_STAT["进阶统计 Adapter (FBref / Understat xG & 球员评分)"]
        A_NEWS["实时舆情 Adapter (Tavily / Serper + 体育媒体 RSS)"]
    end

    subgraph L1["本地持久化与配置层 (Local Storage & Config)"]
        DB[("本地 SQLite 数据库 (football.db)")]
        CFG["外置 YAML 配置 (model_params.yaml / derbies.yaml)"]
    end

    WEB --> ORC
    CLI --> ORC
    WEB --> REV
    CLI --> REV

    ORC --> A_FIX & A_ELO & A_STAT & A_NEWS
    A_FIX & A_ELO & A_STAT & A_NEWS --> CACHE --> NORM --> DEGRADE

    DEGRADE --> ANCHOR
    DEGRADE --> F1 & F2 & F3 & F4 & F5

    ANCHOR --> DC
    F1 & F2 & F3 & F4 --> DC
    F5 --> DC

    DC --> DIFF
    DIFF --> DB
    REV --> DB
    CFG --> ANCHOR & F1 & F2 & F3 & F4 & F5 & DC
```

---

## 3. 核心业务时序流（早盘初评 → 官宣首发终评 → 赛后复盘）

系统围绕单场比赛的完整生命周期运行，支持用户在赛前任意时刻多次触发，并自动识别阶段变更生成前后差异报告：

```mermaid
sequenceDiagram
    actor User as 用户 (本地浏览器 / CLI)
    participant Orc as 编排器 (Orchestrator)
    participant Adp as 数据适配器集群 + 缓存
    participant Engine as 双层混合引擎 (锚点+5维+DC)
    participant LLM as LLM 事件催化模块
    participant DB as 本地 SQLite

    Note over User,DB: 阶段一：赛前 T-24h~48h 早盘初评 (EARLY_PRE_MATCH)
    User->>Orc: 输入对阵 (如 "沙尔克 vs 多特蒙德", 比赛日期)
    Orc->>Adp: 并行拉取赛程/赔率/ClubElo/近8场数据/核心球员/72h新闻
    Adp-->>Orc: 返回 CanonicalMatchContext + 数据完备度标签
    Orc->>Engine: 计算去水赔率先验 λ 与 D1~D4 量化残差
    Orc->>LLM: 提交结构化新闻摘要，按事件分类抽取 JSON 证据
    LLM-->>Orc: 返回事件类别、有界方向偏移与波动率增量
    Engine-->>Orc: 合成 Dixon-Coles 概率矩阵、UVI 预警与归因报告
    Orc->>DB: 写入 Snapshot #1 (stage=EARLY_PRE_MATCH)
    Orc-->>User: 展示完整预测报告

    Note over User,DB: 阶段二：赛前 T-45m~60m 官宣首发终评 (LINEUP_CONFIRMED)
    User->>Orc: 再次查询同一场对阵 (刷新临场状态)
    Orc->>Adp: 强制刷新官宣首发 XI、临场赔率与最新 24h 突发新闻
    Adp-->>Orc: 返回含官宣首发的上下文
    Orc->>Engine: 重算残差 (重点更新 D2 轮换缺阵 + D5 最新事件)
    Orc->>DB: 读取 Snapshot #1 并写入 Snapshot #2 (stage=LINEUP_CONFIRMED)
    Orc-->>User: 展示最新报告 + SnapshotDiff 变化归因卡片

    Note over User,DB: 阶段三：赛后复盘 (POST_MATCH)
    User->>Orc: 触发一键复盘 (review)
    Orc->>Adp: 拉取 90 分钟最终比分与赛后统计
    Orc->>DB: 计算 Brier Score / Log-Loss / Skill Score / 单因子贡献并归档
    Orc-->>User: 展示历史准确率曲线与因子功过排行榜
```

---

## 4. 模块职责与推荐工程目录结构

```text
football-predictor/
├── config/
│   ├── model_params.yaml         # 全部先验权重、衰减系数、残差上下界与预警阈值
│   ├── derbies.yaml              # 欧洲死敌/德比知识库（烈度分级、差距压缩系数）
│   └── team_aliases.yaml         # 多源队名/中英文别名映射（如 "沙尔克04" <-> "Schalke 04"）
├── docs/
│   ├── 01-system-architecture.md
│   ├── 02-judgment-methodology-protocol.md
│   └── 03-data-and-interface-protocol.md
├── src/football_predictor/
│   ├── adapters/                 # 可插拔外部数据源（统一实现 BaseAdapter 接口）
│   │   ├── base.py
│   │   ├── clubelo.py            # ClubElo 跨级别战力抓取与本地缓存
│   │   ├── football_api.py       # API-Football / Football-Data 赛程、首发、伤停
│   │   ├── stats_scraper.py      # FBref / Understat xG 与球员场均评分
│   │   ├── odds_provider.py      # 市场赔率抓取与去水工具
│   │   └── news_search.py        # Tavily / Serper + 体育媒体 RSS 舆情采集
│   ├── domain/
│   │   ├── schemas.py            # Pydantic 数据契约（严格校验输入/输出/LLM JSON）
│   │   ├── team_resolver.py      # 队名归一化与赛事级别识别
│   │   └── degradation.py        # 数据缺口检测与置信度/权重自动重分配
│   ├── engine/
│   │   ├── anchor.py             # 去水赔率反解 λ + 无赔率 ClubElo 降级基线
│   │   ├── form_factor.py        # D1: 对手实力加权近期状态
│   │   ├── player_factor.py      # D2: 核心球员状态与首发轮换冲击
│   │   ├── fitness_factor.py     # D3: 7d/14d 体能负荷与相对体能差
│   │   ├── h2h_derby_factor.py   # D4: 衰减 H2H + 死敌德比差距压缩
│   │   ├── sentiment_agent.py    # D5: LLM 事件分类抽取与受控围栏修正
│   │   ├── dixon_coles.py        # Dixon-Coles 比分矩阵合成器
│   │   └── volatility.py         # 冷门与高波动预警指数 (UVI)
│   ├── pipeline/
│   │   ├── orchestrator.py       # 端到端预测编排
│   │   ├── snapshot_diff.py      # 双阶段快照变化归因
│   │   └── reviewer.py           # 赛后回填、Brier/Log-Loss 评估与离线调参
│   ├── storage/
│   │   └── sqlite_repo.py        # 本地 SQLite 仓储与 TTL 缓存管理
│   └── interfaces/
│       ├── cli.py                # Typer CLI 入口
│       └── web/                  # FastAPI + Jinja2/ECharts 本机轻量 Web 看板
└── data/
    └── football.db               # 本地单文件数据库（运行时自动创建）
```

---

## 5. 本地存储模型设计（SQLite ER 图）

所有历史快照、原始抓取证据、缓存与复盘记录统一保存在本地 `data/football.db`，确保**每一次预测都可以 100% 溯源复现**，并为后续离线调参提供零穿越（No-Lookahead）特征集。

```mermaid
erDiagram
    MATCHES ||--o{ PREDICTION_SNAPSHOTS : "has snapshots"
    PREDICTION_SNAPSHOTS ||--o{ FACTOR_BREAKDOWNS : "contains 5 factors"
    PREDICTION_SNAPSHOTS ||--o{ EVIDENCE_ITEMS : "cites raw sources"
    MATCHES ||--o| MATCH_RESULTS : "resolved by"
    MATCH_RESULTS ||--o{ POST_MATCH_REVIEWS : "evaluated by"

    MATCHES {
        string match_uid PK
        string home_team_id
        string away_team_id
        string competition_code
        string competition_type
        datetime kickoff_utc
        int derby_tier
    }

    PREDICTION_SNAPSHOTS {
        string snapshot_id PK
        string match_uid FK
        string stage
        datetime created_at
        string anchor_source
        float prob_home
        float prob_draw
        float prob_away
        float lambda_home
        float lambda_away
        float dixon_coles_rho
        float uvi_score
        string data_completeness_grade
        json raw_context_json
        string params_version
    }

    FACTOR_BREAKDOWNS {
        int id PK
        string snapshot_id FK
        string dimension_code
        float home_score
        float away_score
        float delta_log_lambda_home
        float delta_log_lambda_away
        float delta_rho
        float volatility_add
        json detail_metrics_json
    }

    EVIDENCE_ITEMS {
        int id PK
        string snapshot_id FK
        string dimension_code
        string event_category
        string source_name
        string source_url
        datetime published_at
        float credibility_weight
        string excerpt
    }

    MATCH_RESULTS {
        string match_uid PK
        int home_goals_90m
        int away_goals_90m
        string outcome_90m
        float closing_prob_home
        float closing_prob_draw
        float closing_prob_away
        datetime recorded_at
    }

    POST_MATCH_REVIEWS {
        int id PK
        string snapshot_id FK
        float brier_score
        float log_loss
        float market_brier_score
        float brier_skill_score
        json factor_ablation_json
        string notes
    }
```

---

## 6. 容错、缓存与成本控制架构

由于采用免费/低成本混合数据源，系统在架构层强制内建三项保护机制：

1. **分级 TTL 缓存（避免刷爆免费 API 额度）**
   - `ClubElo` 战力表：每日全局缓存 1 次（单次下载全欧洲球队，几乎零额度消耗）。
   - 历史赛程 / H2H / 球员赛季基线：TTL = 12 小时。
   - 赔率与 72h 舆情搜索：早盘阶段 TTL = 2 小时；临场刷新（`--refresh`）强制绕过缓存实时拉取。
   - 官宣首发名单：仅在 `kickoff - 90min` 窗口内轮询或按需触发，拿到后永久固化到该场快照。
2. **字段缺失优雅降级（Degradation Guard）**
   - 任何单一数据源超时或反爬失效，**绝不阻塞整体预测**，而是按预设降级矩阵自动回退（详见 [03-data-and-interface-protocol.md](file:///d:/search/football/docs/03-data-and-interface-protocol.md)），同时降低报告顶部的 **数据完备度等级（A/B/C）** 与置信度提示。
3. **LLM 成本与幻觉围栏**
   - 单场预测仅触发 1 次主结构化抽取调用（输入经去重截断的 Top 12~15 条高相关新闻摘要），单场 Token 成本可控在几分钱级别。
   - 强制要求 LLM 输出符合 Pydantic Schema 的 JSON；凡未提供有效 `source_url` 或发布时间早于 7 天（非德比/伤停背景）的推断均由代码层自动过滤。
