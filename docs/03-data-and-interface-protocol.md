# 足球赛事预测系统 — 数据契约、接口协议与配置规范

> **文档版本**：v1.0  
> **目标**：定义外部数据源适配器接口、缺失降级矩阵、系统内部标准数据契约（JSON Schema / Pydantic 口径）、LLM 舆情抽取提示词协议、双阶段快照对比规范及本地接口契约。

---

## 1. 外部数据源适配与降级矩阵

所有外部源均通过统一 `BaseAdapter` 接口接入，确保未来可零侵入替换数据源。

### 1.1 推荐免费/低成本数据源组合

| 数据领域 | 主数据源（Primary） | 备选 / 兜底数据源（Fallback） | 缓存 TTL | 关键覆盖字段 |
| :--- | :--- | :--- | :---: | :--- |
| **跨级别战力基准** | **ClubElo**（免费 HTTP CSV/API） | 本地历史 Elo 快照 / 联赛积分榜估算 | 24h | 全欧洲 1～4 级俱乐部连续 Elo 分 |
| **赛程 / 比分 / 首发 / 伤停** | **API-Football**（免费层 100 次/天） | **Football-Data.org**（免费主流联赛） + 实时新闻搜索抽取伤停 | 赛程 12h / 首发实时 | 近 14 天全赛事时间、H2H、伤停、赛前 1h 官宣首发 XI |
| **xG 与核心球员评分** | **Understat**（五大联赛 xG） + **FBref**（公开统计） | API-Football 球员场均评分 / 仅使用真实进球 + 射正 | 12h | 球队单场 xG/xGA、核心 Top 5 近 5 场评分与 G+A |
| **赛前市场赔率** | **The Odds API**（免费层 500 次/月） | API-Football 赔率接口 / **降级为纯 ClubElo 锚点** | 早盘 2h / 终盘实时 | 1X2 欧赔（优选 Pinnacle/中位数）、大小球 2.5 盘口 |
| **赛前实时网页舆情** | **Tavily / Serper**（低成本搜索 API） + 主流体育 RSS（BBC/Sky/Kicker/ESPN） | DuckDuckGo / Google News RSS 免费抓取 | 早盘 2h / 终盘实时 | 近 72h～7d 球队新闻、发布会、球迷动态、更衣室报道 |

### 1.2 数据缺失优雅降级与完备度评级协议

系统在进入预测引擎前，必须由 `DegradationGuard` 逐项体检并签发 **数据完备度等级（A / B / C）**：

| 缺失场景 | 自动降级行为 | 对模型参数与报告的影响 |
| :--- | :--- | :--- |
| **缺失市场赔率** | 先验锚点切换为 `CLUBELO_FALLBACK` | D1～D4 权重自动从“残差模式（$\beta_{\text{res}}$）”切换为“全量基本面模式（$\beta_{\text{full}}$）”，报告顶部标注“纯基本面基线” |
| **缺失 xG 数据**（如德乙/国内杯赛） | D1 自动置 $\theta_{\text{xg}} = 0$，改用真实进球 + 射正修正 | 保持对数边际递减与对手 Elo 加权，数据完备度扣 10 分 |
| **缺失球员场均评分** | D2 改用“近 5 场进球/助攻 + 出场时间 + 伤停状态”计算 | 关闭评分偏离项，仅保留产出偏离与缺阵/轮换冲击 |
| **未到首发官宣时间**（早盘阶段） | D2 标记为 `EARLY_PRE_MATCH`，采用预计首发 + 已知伤停 | 报告显式提醒“官宣首发未出，建议赛前 45～60 分钟刷新终评”；UVI 增加不确定性分 |
| **新闻检索超时 / 无有效结果** | D5 置 $\Delta^{(5)} = 0$，不阻塞整体输出 | 报告标注“舆情通道暂缺，本次仅含前四维定量分析”，不伪造任何事件 |

**完备度评级映射**：
- **A 级（85～100 分）**：含市场赔率 + 官宣首发（或完整伤停）+ xG/评分 + 实时舆情；
- **B 级（60～84 分）**：缺失 1～2 项进阶数据（如早盘无首发或次级联赛无 xG），核心主干完整；
- **C 级（< 60 分）**：缺失赔率且缺少核心球员或舆情数据，系统强提醒“信息缺口较大，谨慎参考”。

---

## 2. 核心标准化数据契约（Canonical Schemas）

### 2.1 查询输入协议：`MatchQueryRequest`
```json
{
  "home_team": "沙尔克04",
  "away_team": "多特蒙德",
  "kickoff_date": "2026-11-21",
  "competition_hint": "DFB-Pokal",
  "neutral_venue": false,
  "force_refresh": false,
  "manual_odds_override": null
}
```
> 注：支持用户输入中文/英文/简称队名，经 `TeamResolver` 查 `team_aliases.yaml` 对齐至标准球队 ID；允许用户临时通过 `manual_odds_override` 手工填入刚看到的最新赔率，无需强依赖付费赔率 API。

### 2.2 标准化赛前上下文：`CanonicalMatchContext`
所有外部数据源抓取完毕后，统一折叠为以下标准只读对象，再送入预测引擎（并原样存入 SQLite 供复盘重放）：

```json
{
  "match_uid": "20261121_schalke04_dortmund_dfbpokal",
  "stage": "EARLY_PRE_MATCH",
  "captured_at_utc": "2026-11-20T12:00:00Z",
  "competition": {
    "code": "DFB_POKAL",
    "name": "德国杯",
    "type": "DOMESTIC_CUP",
    "avg_goals_per_match": 2.95,
    "is_knockout_90m_prediction": true
  },
  "market_odds": {
    "available": true,
    "bookmaker": "pinnacle_median",
    "home_win": 5.40,
    "draw": 4.10,
    "away_win": 1.60,
    "over_2_5": 1.68,
    "under_2_5": 2.18,
    "devig_method": "power"
  },
  "home": {
    "team_id": "schalke_04",
    "club_elo": 1525.0,
    "recent_matches": [
      {
        "date": "2026-11-14",
        "opponent_name": "Hamburg",
        "opponent_elo": 1615.0,
        "is_home": false,
        "competition_type": "LEAGUE_TIER2",
        "goals_for": 1,
        "goals_against": 1,
        "xg_for": 1.25,
        "xg_against": 1.10,
        "red_card_before_60m": false
      }
    ],
    "key_players": [
      {
        "player_name": "Player A",
        "role_group": "ATTACK",
        "importance_weight": 0.28,
        "season_base_rating": 7.05,
        "recent5_avg_rating": 7.45,
        "recent5_ga": 4,
        "season_ga_per_app": 0.48,
        "availability": "PROBABLE",
        "missed_consecutive_matches": 0,
        "replacement_drop_factor": 0.75
      }
    ],
    "schedule_fitness": {
      "rest_days": 6,
      "matches_last_7d": 1,
      "matches_last_14d": 2,
      "prev_match_extra_time": false,
      "prev_match_long_haul_away": false,
      "prev_match_starter_overlap": 0.90
    }
  },
  "away": {
    "team_id": "borussia_dortmund",
    "club_elo": 1830.0,
    "recent_matches": [],
    "key_players": [],
    "schedule_fitness": {
      "rest_days": 3,
      "matches_last_7d": 2,
      "matches_last_14d": 4,
      "prev_match_extra_time": false,
      "prev_match_long_haul_away": true,
      "prev_match_starter_overlap": 0.91
    }
  },
  "h2h_and_rivalry": {
    "derby_id": "revierderby",
    "derby_name": "鲁尔区德比",
    "derby_tier": 3,
    "recent_5y_meetings": []
  },
  "raw_news_articles": [
    {
      "title": "...",
      "source_name": "Kicker",
      "source_tier": "A",
      "url": "https://...",
      "published_at_utc": "2026-11-20T09:15:00Z",
      "snippet": "..."
    }
  ],
  "completeness": {
    "score": 82,
    "grade": "B",
    "missing_fields": ["confirmed_lineups", "tier2_xg_partial"]
  }
}
```

---

## 3. LLM 实时舆情与事件抽取协议（D5 严控规范）

### 3.1 检索查询模板规范
每次预测针对主队、客队与双方交锋共发出 4～6 组精准检索查询（限定最近 7 天，优先英文+本地主流体育语言+中文补充）：
1. `"{home_team}" injury news OR lineup OR press conference`
2. `"{home_team}" fans protest OR dressing room OR manager pressure OR morale`
3. `"{away_team}" injury news OR lineup OR press conference`
4. `"{away_team}" fans protest OR dressing room OR manager pressure OR morale`
5. `"{home_team}" vs "{away_team}" preview OR derby OR rotation`

### 3.2 LLM 强制结构化输出协议：`NewsEventExtractionOutput`
LLM 严禁自由发挥直接输出最终胜率，必须严格输出以下 JSON 结构，并由 Python Pydantic 校验器强制审核：

```json
{
  "events": [
    {
      "event_key": "manutd_fans_block_team_bus_202611",
      "target_team": "HOME",
      "event_category": "PRESSURE_CATALYST",
      "summary": "曼联连败后，大批球迷赛前在训练基地外围堵球队大巴表达不满；队长与主帅赛前发布会上均强调全队团结背水一战。",
      "secondary_evidence_direction": "SLIGHT_POSITIVE_RALLY",
      "recommended_delta_log_lambda": 0.03,
      "volatility_boost": 20,
      "confidence": 0.85,
      "already_priced_in_market": false,
      "sources": [
        {
          "source_name": "BBC Sport",
          "source_tier": "A",
          "url": "https://...",
          "published_at_utc": "2026-11-19T18:30:00Z",
          "quote": "Captain insists squad is united ahead of Sunday clash despite fan protests outside Carrington."
        }
      ]
    }
  ],
  "rivalry_fallback_detected": {
    "is_derby": false,
    "suggested_tier": 0,
    "reason": null
  },
  "overall_narrative_note": "主队处于舆论风暴中心，属于典型高波动催化剂局，谨防强队惯性或连败惯性被打破。"
}
```

### 3.3 代码层硬性校验护栏（LLM Guardrails）
收到 LLM 输出后，Python 代码层必须执行 5 条不可绕过的硬审查：
1. **无证拒收**：凡 `sources` 为空、或 `url` 不在本次输入 `raw_news_articles` 白名单中的事件，直接丢弃（根绝编造链接/幻觉）。
2. **事件去重**：按 `event_key` 去重，同一物理事件跨媒体转载只计 1 次，以最高 `source_tier` 为准。
3. **分级限权**：仅含 Tier C（论坛/自媒体）信源的事件，强行把 `recommended_delta_log_lambda` 归零，最多允许贡献 $\le 5$ 分的 `volatility_boost`。
4. **高压催化剂反线性约束**：凡 `event_category == "PRESSURE_CATALYST"` 的事件，代码强制将 `recommended_delta_log_lambda` 钳位在 $[-0.06, +0.06]$ 之间；若无明确更衣室团结/分裂实锤（`secondary_evidence_direction == "AMBIGUOUS"`），强制置方向修正为 `0.0`，只保留高 `volatility_boost` 与温度平滑系数 $\tau$。
5. **总残差封顶**：汇总同队所有事件后，按 `confidence * credibility_weight` 加权，若超过单队上限 `0.15`，强制截断至 `[-0.15, +0.15]`。

---

## 4. 最终预测输出协议：`PredictionReport`

```json
{
  "snapshot_id": "snap_20261120_120501_a1b2",
  "match_uid": "20261121_schalke04_dortmund_dfbpokal",
  "stage": "EARLY_PRE_MATCH",
  "anchor_source": "MARKET_ODDS",
  "data_completeness": {
    "grade": "B",
    "score": 82,
    "warnings": ["官方首发尚未公布，建议开赛前 45-60 分钟刷新终评"]
  },
  "probabilities_90m": {
    "market_prior": { "home": 0.175, "draw": 0.230, "away": 0.595 },
    "final_model":  { "home": 0.218, "draw": 0.296, "away": 0.486 },
    "delta_vs_market": { "home": 0.043, "draw": 0.066, "away": -0.109 }
  },
  "goals_and_scorelines": {
    "lambda_home": 0.96,
    "lambda_away": 1.68,
    "rho": -0.16,
    "over_2_5_prob": 0.512,
    "btts_prob": 0.498,
    "top_scorelines": [
      { "score": "1-1", "prob": 0.128 },
      { "score": "0-1", "prob": 0.119 },
      { "score": "1-2", "prob": 0.104 },
      { "score": "0-0", "prob": 0.098 },
      { "score": "0-2", "prob": 0.095 }
    ]
  },
  "volatility_alert": {
    "uvi_score": 68,
    "level": "HIGH",
    "headline": "高波动冷门预警：Tier 3 鲁尔德比差距压缩 + 客队周中欧战体能劣势",
    "risk_tags": ["TIER3_DERBY_COMPRESSION", "AWAY_FATIGUE_CONGESTION"]
  },
  "five_dimension_breakdown": [
    {
      "dimension": "D1_OPPONENT_WEIGHTED_FORM",
      "label": "对手实力加权近期状态",
      "home_display_score": 6.8,
      "away_display_score": 6.1,
      "delta_log_lambda_home": 0.032,
      "delta_log_lambda_away": -0.015,
      "explanation": "主队近 6 场面对多支强队场均 xG 占优；客队大胜多来自下游弱旅，对数折损后含金量略低于表面战绩。"
    },
    {
      "dimension": "D2_KEY_PLAYERS",
      "label": "核心球员状态与可用性",
      "home_display_score": 6.5,
      "away_display_score": 6.9,
      "delta_log_lambda_home": 0.010,
      "delta_log_lambda_away": -0.025,
      "explanation": "客队主力中卫出战成疑；主队头号射手近 5 场评分 7.45 明显高于赛季均值。"
    },
    {
      "dimension": "D3_FITNESS_CONGESTION",
      "label": "体能储备与赛程密集度",
      "home_display_score": 8.4,
      "away_display_score": 4.9,
      "delta_log_lambda_home": 0.048,
      "delta_log_lambda_away": -0.036,
      "explanation": "客队仅休息 3 天且刚经历欧战客场（14 天 4 赛），主队休整 6 天以逸待劳。"
    },
    {
      "dimension": "D4_H2H_AND_DERBY",
      "label": "历史交锋与死敌德比",
      "home_display_score": 7.5,
      "away_display_score": 5.5,
      "derby_compression_kappa": 0.72,
      "delta_rho": -0.10,
      "explanation": "命中 Tier 3 鲁尔区死敌德比，强弱对数差距压缩 28%，低比分死磕相关性显著提升。"
    },
    {
      "dimension": "D5_NEWS_AND_CATALYST",
      "label": "实时舆情与事件催化",
      "home_display_score": 6.0,
      "away_display_score": 5.8,
      "delta_log_lambda_home": 0.0,
      "delta_log_lambda_away": 0.0,
      "volatility_boost": 8,
      "cited_events": []
    }
  ]
}
```

---

## 5. 双阶段快照对比协议：`SnapshotDiffReport`

当用户对同一场 `match_uid` 发起第二次查询（例如早盘初评后，在开赛前 50 分钟官宣首发时再次点击刷新），`SnapshotDiffEngine` 自动对比上一条快照与当前快照，输出变化归因卡：

```json
{
  "match_uid": "20261121_schalke04_dortmund_dfbpokal",
  "from_snapshot": { "snapshot_id": "snap_1", "stage": "EARLY_PRE_MATCH", "at": "2026-11-20T12:05:01Z" },
  "to_snapshot":   { "snapshot_id": "snap_2", "stage": "LINEUP_CONFIRMED", "at": "2026-11-21T16:45:10Z" },
  "probability_shift": {
    "home": 0.062,
    "draw": 0.021,
    "away": -0.083
  },
  "uvi_shift": 11,
  "top_change_drivers": [
    {
      "dimension": "D2_KEY_PLAYERS",
      "summary": "官宣首发显示客队主力中锋与核心后腰轮休替补，进攻/防守核心项合计导致客队胜率下降约 6.4%。"
    },
    {
      "dimension": "MARKET_ODDS",
      "summary": "客队临场欧赔由 1.60 升至 1.76，市场同步反映轮换影响。"
    }
  ]
}
```

---

## 6. 本机交互接口规范（CLI & Local Web API）

系统运行于个人本机（默认绑定 `127.0.0.1:8000`，无需公网服务器）：

### 6.1 本地 CLI 命令契约
```bash
# 1. 按需预测单场比赛（自动匹配最新快照并输出差异）
football predict "沙尔克04" "多特蒙德" --date 2026-11-21

# 2. 赛前 1 小时强制刷新（绕过缓存抓取官宣首发与最新舆情，自动生成 Diff）
football predict "沙尔克04" "多特蒙德" --date 2026-11-21 --refresh

# 3. 赛后录入或自动拉取 90 分钟比分并生成复盘归因报告
football review --match-uid 20261121_schalke04_dortmund_dfbpokal --score 0-0

# 4. 查看历史校准指标（Brier Score / Skill Score / 五维因子功过榜）
football stats --last 100

# 5. 样本满 100 场后运行防穿越离线权重校准（生成候选配置文件）
football tune --min-samples 100 --output config/model_params_candidate.yaml

# 6. 启动本机 Web 看板（浏览器打开 http://localhost:8000）
football web --port 8000
```

### 6.2 本地 Web API 契约（FastAPI）
- `POST /api/v1/predict`：接收 `MatchQueryRequest`，返回 `PredictionReport` + 可选 `SnapshotDiffReport`。
- `GET /api/v1/matches/{match_uid}/snapshots`：获取该场比赛所有历史快照与前后对比时间轴。
- `POST /api/v1/matches/{match_uid}/review`：触发赛后比分回填与因子功过计算。
- `GET /api/v1/analytics/calibration`：返回累计 Brier Score、BSS（相对市场超额表现）与五维留一法功过汇总，驱动本机复盘看板图表。
