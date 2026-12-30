/* Football Match Prediction System — Fan-Friendly Interactive Frontend Controller */

(() => {
  "use strict";

  const state = {
    page: "predict",
    league: "EPL",
    upcomingCache: {},
    upcomingList: [],
    selectedFixtureIdx: -1,
    subTab: "overview", // overview | matrix | radar | news
    inFlight: false,
    seq: 0,
    lastReport: null,
    lastDiff: null,
    lastMeta: null,
    lastElapsedSec: null,
    autoSyncedOnce: false,
    tacticalHomeId: null,
    tacticalAwayId: null,
    tacticalMatchupId: null,
    loaderTimer: null,
  };

  // -------------------------------------------------------------------------
  // Football-Fan Presentation Dictionaries (Never Expose Raw Codes/Variables)
  // -------------------------------------------------------------------------
  const LEAGUE_NAMES = {
    EPL: "英超",
    LA_LIGA: "西甲",
    SERIE_A: "意甲",
    BUNDESLIGA: "德甲",
    BUNDESLIGA2: "德乙",
    LIGUE_1: "法甲",
    CHAMPIONSHIP: "英冠",
    UCL: "欧冠",
    UEL: "欧联",
    UECL: "欧协联",
    DFB_POKAL: "德国杯",
    FA_CUP: "足总杯",
    UNKNOWN: "足球赛事",
  };

  const STAGE_NAMES = {
    EARLY_PRE_MATCH: "赛前早盘",
    LINEUP_CONFIRMED: "官宣首发",
  };

  const ANCHOR_NAMES = {
    MARKET_ODDS: "结合赛前盘口",
    CLUBELO_FALLBACK: "凭球队实力推演",
  };

  const GRADE_NAMES = {
    A: "情报充足",
    B: "情报良好",
    C: "基础情报",
  };

  const UVI_LEVEL_NAMES = {
    LOW: "格局清晰",
    MEDIUM: "略有变数",
    HIGH: "冷门预警",
    EXTREME: "极易爆冷",
  };

  const DIM_INFO = {
    D1_OPPONENT_WEIGHTED_FORM: { name: "近期状态与对手含金量", short: "近期状态" },
    D2_KEY_PLAYERS: { name: "核心球员与伤停阵容", short: "核心伤停" },
    D3_FITNESS_CONGESTION: { name: "体能储备与赛程负荷", short: "体能赛程" },
    D4_H2H_AND_DERBY: { name: "历史交锋与德比战意", short: "交锋德比" },
    D5_NEWS_AND_CATALYST: { name: "赛前新闻与更衣室动态", short: "赛前热点" },
    MARKET_ODDS: { name: "赛前盘口变动", short: "盘口变动" },
    NO_MATERIAL_CHANGE: { name: "走势基本稳定", short: "基本稳定" },
  };

  const RISK_TAG_NAMES = {
    TIER3_DERBY_COMPRESSION: "顶级死敌德比 · 强弱差距缩小",
    TIER2_DERBY_INTENSITY: "焦点宿敌德比 · 对抗升级",
    PRESSURE_CATALYST_REBOUND_RISK: "舆论高压 · 谨防反弹或失衡",
    POST_THRASHING_BOUNCE_RISK: "上场惨败 · 警惕知耻后勇",
    POST_THRASHING_COLLAPSE_RISK: "连败受挫 · 防线士气承压",
    POST_THRASHING_VOLATILITY: "惨败次战 · 心态变数较大",
    POST_SUMMER_BREAK_RUST: "新季初段 · 磨合变数偏高",
    POST_WINTER_BREAK_RETURN: "冬歇期复赛 · 谨防慢热",
    POST_INTL_BREAK: "国际比赛日归来",
    FATIGUE_CLIFF_ASYMMETRY: "体能差距明显 · 下半场隐忧",
    MODEL_MARKET_DIVERGENCE: "基本面偏离盘口 · 暗藏冷意",
    LINEUP_OR_DATA_UNCERTAINTY: "首发尚未公布 · 留意临场名单",
  };

  const SHOCK_BADGE_MAP = {
    BOUNCE_BACK_RALLY: { text: "惨败后看反弹", cls: "good" },
    SLUMP_COLLAPSE: { text: "连败士气承压", cls: "bad" },
    MIXED_SHOCK: { text: "惨败次战变数大", cls: "warn" },
    BIG_WIN_COOLOFF: { text: "大胜防轻敌", cls: "warn" },
    BREAK_CLEARED: { text: "长休已消化上场情绪", cls: "" },
  };

  const BREAK_BADGE_MAP = {
    WINTER_BREAK: { text: "冬歇复赛", cls: "warn" },
    SUMMER_BREAK: { text: "新季初段", cls: "warn" },
    INTL_BREAK: { text: "间歇期归来", cls: "" },
  };

  const EVENT_CATEGORY_NAMES = {
    HARD_NEGATIVE: "伤停/减员",
    HARD_POSITIVE: "复出/利好",
    PRESSURE_CATALYST: "舆论焦点",
    ROTATION_SIGNAL: "轮换风声",
  };

  const SOURCE_TIER_NAMES = {
    A: "权威媒体",
    B: "主流体育",
    C: "球迷传闻",
  };

  const OUTCOME_NAMES = {
    H: "主胜",
    D: "平局",
    A: "客胜",
  };

  const DERBY_TIER_NAMES = {
    3: "顶级死敌德比",
    2: "焦点德比",
    1: "宿敌德比",
  };

  function leagueLabel(code) {
    return LEAGUE_NAMES[String(code || "").toUpperCase()] || code || "足球赛事";
  }

  function stageLabel(stage) {
    return STAGE_NAMES[stage] || "赛前前瞻";
  }

  function anchorLabel(src) {
    return ANCHOR_NAMES[src] || "综合推演";
  }

  function gradeLabel(grade) {
    return GRADE_NAMES[grade] || "情报可用";
  }

  function uviLevelLabel(level) {
    return UVI_LEVEL_NAMES[level] || "正常";
  }

  function dimName(code, fallback) {
    return (DIM_INFO[code] && DIM_INFO[code].name) || fallback || "综合看点";
  }

  function dimShortName(code, fallback) {
    return (DIM_INFO[code] && DIM_INFO[code].short) || (fallback ? fallback.slice(0, 4) : "看点");
  }

  function derbyTierLabel(tier) {
    return DERBY_TIER_NAMES[Number(tier)] || "德比战";
  }

  function riskTagLabel(tag) {
    return RISK_TAG_NAMES[tag] || null;
  }

  function eventCategoryLabel(cat) {
    return EVENT_CATEGORY_NAMES[cat] || "赛前动态";
  }

  function sourceTierLabel(tier) {
    return SOURCE_TIER_NAMES[tier] || "体育资讯";
  }

  function outcomeLabel(code) {
    return OUTCOME_NAMES[code] || code || "-";
  }

  function shortTeamName(name) {
    const s = String(name || "").trim();
    return s.length > 6 ? s.slice(0, 6) : s;
  }

  // Clean up any legacy technical phrasing from older saved SQLite snapshots
  function humanizeText(raw) {
    if (!raw) return "";
    let s = String(raw);
    const replacements = [
      [/D1_OPPONENT_WEIGHTED_FORM/g, "近期状态"],
      [/D2_KEY_PLAYERS/g, "核心伤停"],
      [/D3_FITNESS_CONGESTION/g, "体能赛程"],
      [/D4_H2H_AND_DERBY/g, "交锋德比"],
      [/D5_NEWS_AND_CATALYST/g, "赛前热点"],
      [/PRESSURE_CATALYST/g, "舆论高压"],
      [/HARD_NEGATIVE/g, "伤停/减员"],
      [/HARD_POSITIVE/g, "复出/利好"],
      [/ROTATION_SIGNAL/g, "轮换风声"],
      [/CONFIRMED_XI/g, "官宣首发"],
      [/EXPECTED_XI/g, "预计首发"],
      [/PROBABLE/g, "预计首发"],
      [/DOUBTFUL/g, "出战成疑"],
      [/BENCHED/g, "替补轮休"],
      [/MARKET_ODDS/g, "赛前盘口"],
      [/CLUBELO_FALLBACK/g, "球队实力基线"],
      [/去水市场赔率先验/g, "赛前盘口走势"],
      [/ClubElo 跨级别纯基本面基线（全量基本面权重模式）/g, "球队长期实力与 AI 大数据综合推演"],
      [/ClubElo 跨级别纯基本面基线/g, "球队长期实力排名"],
      [/10 赛季机器学习融合基线（无赔率自动升级）/g, "10 赛季欧洲联赛 AI 大数据"],
      [/Dixon-Coles 混合公式/g, "综合战术模型"],
      [/Dixon-Coles/g, "综合战术模型"],
      [/极高熵 \/ 剧本高危局/g, "极易爆冷"],
      [/低波动 \/ 格局清晰/g, "格局清晰"],
      [/中波动 \/ 关注边际变量/g, "略有变数"],
      [/高波动 \/ 冷门预警/g, "冷门预警"],
      [/Tier 3 血仇德比/g, "顶级死敌德比"],
      [/Tier 2 强宿敌德比/g, "焦点宿敌德比"],
      [/烈度 Tier (\d)/g, "重点德比"],
      [/Tier 3/g, "顶级"],
      [/Tier 2/g, "焦点"],
      [/Tier 1/g, "宿敌"],
      [/Tier A/g, "权威媒体"],
      [/Tier B/g, "主流体育"],
      [/Tier C/g, "球迷传闻"],
      [/平均对手 Elo /g, "对手平均实力 "],
      [/对手 Elo /g, "对手实力 "],
      [/（攻\/防超额分 [^）]+）/g, ""],
      [/（超额交锋均值 [^）]+）/g, ""],
      [/（差距压缩系数 1\.00）/g, ""],
      [/（常规 H2H 残差置 0）/g, ""],
      [/（0 残差）/g, ""],
      [/，攻防残差变动 [^。]+/g, ""],
      [/，触发高压催化剂熵拉平 τ=[0-9.]+/g, "，因赛前舆论压力极大，已适当拉平极端胜负倾向"],
      [/；已拦截无效\/编造来源 \d+ 条/g, ""],
      [/（已拦截无效来源 \d+ 条）/g, ""],
      [/，波动率增幅 \+[0-9.]+/g, ""],
      [/波动率变化 [+-]?[0-9.]+/g, "赛前变数已更新"],
      [/（未配置 LLM API Key，配置后可升级深度语义解读）/g, ""],
      [/规则引擎已基于实时新闻完成结构化事件抽取/g, "已自动梳理赛前重点新闻动态"],
      [/D1 对手加权状态/g, "近期状态对比"],
      [/D1 已自动降级为真实进球对数折损模式/g, "已依据真实比分与对手强弱评估近期状态"],
      [/D1 状态维度/g, "近期状态"],
      [/D2 核心球员状态/g, "核心球员项"],
      [/D2 维度/g, "核心球员项"],
      [/D2 /g, "伤停阵容"],
      [/D3 体能维度/g, "体能项"],
      [/D5 舆情催化通道/g, "赛前新闻项"],
      [/D5 维度/g, "赛前新闻项"],
      [/D5 舆情/g, "赛前热点新闻"],
      [/先验锚点已自动降级为/g, "已自动切换为"],
      [/以(.+?)为锚点，综合五大维度残差后给出/g, "结合$1与五大看点，给出"],
      [/强弱对数差距压缩/g, "双方强弱差距收窄"],
      [/低比分平局相关性调整 [+-]?[0-9.]+/g, "平局与小比分可能抬升"],
      [/残差更新：主[+-]?[0-9.]+ \/ 客[+-]?[0-9.]+/g, "评估较早盘出现明显变化"],
      [/公式与 ML /g, "战术模型与 AI 大数据"],
      [/公式偏/g, "战术模型偏向"],
      [/ML偏/g, "AI 大数据偏向"],
      [/ML 融合引擎（6,711 场盲测显著跑赢纯公式 p=0\.004）/g, "AI 大数据增强模式"],
      [/ML 模型/g, "AI 大数据模型"],
      [/ML 融合/g, "AI 大数据"],
    ];
    for (const [pat, rep] of replacements) {
      s = s.replace(pat, rep);
    }
    return s.replace(/  +/g, " ").trim();
  }

  function formatDimensionLean(d, homeName, awayName, hColor, aColor) {
    if (d.derby_compression_kappa && d.derby_compression_kappa < 0.995) {
      const pct = Math.round((1 - Number(d.derby_compression_kappa)) * 100);
      return { text: `德比拉近 ${pct}%`, cls: "warn", dotColor: null };
    }
    const net = Number(d.delta_log_lambda_home || 0) - Number(d.delta_log_lambda_away || 0);
    const hShort = shortTeamName(homeName);
    const aShort = shortTeamName(awayName);
    if (net >= 0.045) return { text: `明显利好 ${hShort}`, cls: "side", dotColor: hColor };
    if (net >= 0.012) return { text: `小幅偏向 ${hShort}`, cls: "side", dotColor: hColor };
    if (net <= -0.045) return { text: `明显利好 ${aShort}`, cls: "side", dotColor: aColor };
    if (net <= -0.012) return { text: `小幅偏向 ${aShort}`, cls: "side", dotColor: aColor };
    return { text: "势均力敌", cls: "zero", dotColor: null };
  }

  function formatEventImpact(ev, homeName, awayName) {
    const teamTxt =
      ev.target_team === "HOME"
        ? homeName
        : ev.target_team === "AWAY"
        ? awayName
        : "双方";
    const delta = Number(ev.recommended_delta_log_lambda || 0);
    const vol = Number(ev.volatility_boost || 0);
    const bits = [];
    if (delta >= 0.015) bits.push(`对${teamTxt}偏利好`);
    else if (delta <= -0.015) bits.push(`对${teamTxt}偏不利`);
    else if (ev.event_category === "PRESSURE_CATALYST") bits.push(`${teamTxt}处于舆论风口，胜负变数放大`);
    else bits.push(`影响偏中性`);
    if (vol >= 12) bits.push("爆冷风险明显升温");
    else if (vol >= 6) bits.push("赛前变数有所增加");
    return bits.join(" · ");
  }

  // -------------------------------------------------------------------------
  // Formatting & Color Helpers
  // -------------------------------------------------------------------------
  function escHtml(val) {
    return String(val ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function fmtPct(v) {
    return (Number(v || 0) * 100).toFixed(1) + "%";
  }

  function fmtDeltaPct(v) {
    const n = Number(v || 0) * 100;
    return (n >= 0 ? "+" : "") + n.toFixed(1) + "%";
  }

  function hexToRgb(hex) {
    const h = String(hex || "#144A32").replace("#", "");
    const full = h.length === 3 ? h.split("").map((c) => c + c).join("") : h;
    const n = parseInt(full, 16);
    if (Number.isNaN(n)) return [20, 74, 50];
    return [(n >> 16) & 255, (n >> 8) & 255, n & 255];
  }

  function shadeClubColor(hex, darkRatio) {
    const [r, g, b] = hexToRgb(hex);
    const lum = (0.299 * r + 0.587 * g + 0.114 * b) / 255;
    const extra = lum > 0.52 ? 0.18 : lum > 0.38 ? 0.08 : 0;
    const k = Math.min(0.72, darkRatio + extra);
    const nr = Math.round(r * (1 - k) + 16 * k);
    const ng = Math.round(g * (1 - k) + 24 * k);
    const nb = Math.round(b * (1 - k) + 20 * k);
    return `rgb(${nr}, ${ng}, ${nb})`;
  }

  function showToast(msg, kind = "info") {
    const stack = document.getElementById("toast-stack");
    if (!stack) return;
    const el = document.createElement("div");
    el.className = "toast" + (kind === "error" ? " error" : kind === "warn" ? " warn" : "");
    el.textContent = msg;
    stack.appendChild(el);
    setTimeout(() => {
      el.style.opacity = "0";
      setTimeout(() => el.remove(), 220);
    }, 3400);
  }

  function playerAvatarHtml(photoUrl, jersey, name, color, size = 40, showBadge = true) {
    const safeCol = escHtml(color || "#144A32");
    const safeNum = escHtml(jersey && jersey !== "-" ? jersey : (name || "P").slice(0, 1).toUpperCase());
    const fontSz = Math.max(10, Math.round(size * 0.34));
    const badgeHtml = showBadge && jersey && jersey !== "-"
      ? `<span class="p-avatar-num num">${escHtml(jersey)}</span>`
      : "";
    if (!photoUrl) {
      return `<span class="p-avatar" style="width:${size}px;height:${size}px;--av-col:${safeCol};"><span class="p-avatar-fb num" style="font-size:${fontSz}px;">${safeNum}</span></span>`;
    }
    return `<span class="p-avatar" style="width:${size}px;height:${size}px;--av-col:${safeCol};"><img class="p-avatar-img" src="${escHtml(photoUrl)}" alt="${escHtml(name || "")}" loading="lazy" onerror="this.outerHTML='<span class=\\'p-avatar-fb num\\' style=\\'font-size:${fontSz}px;\\'>${safeNum}</span>'" />${badgeHtml}</span>`;
  }

  function crestHtml(logoUrl, abbr, bgColor, size = 48) {
    const safeAbbr = escHtml((abbr || "FC").slice(0, 3));
    const safeBg = escHtml(bgColor || "#144A32");
    const fontSz = Math.max(9, Math.round(size * 0.32));
    const fallback = `<span class="crest-fallback" style="width:${size}px;height:${size}px;background:${safeBg};font-size:${fontSz}px;">${safeAbbr}</span>`;
    if (!logoUrl) return fallback;
    return `<img class="crest-img" src="${escHtml(logoUrl)}" alt="${safeAbbr}" width="${size}" height="${size}" style="width:${size}px;height:${size}px;" loading="lazy" onerror="this.outerHTML='<span class=\\'crest-fallback\\' style=\\'width:${size}px;height:${size}px;background:${safeBg};font-size:${fontSz}px;\\'>${safeAbbr}</span>'" />`;
  }

  function uviCardIcon(level) {
    if (level === "EXTREME") {
      return `<svg width="13" height="16" viewBox="0 0 13 16" fill="none" aria-hidden="true"><rect x="1.5" y="1" width="10" height="14" rx="1.6" fill="#D93829"/></svg>`;
    }
    if (level === "HIGH") {
      return `<svg width="13" height="16" viewBox="0 0 13 16" fill="none" aria-hidden="true"><rect x="1.5" y="1" width="10" height="14" rx="1.6" fill="#E9A825"/></svg>`;
    }
    if (level === "MEDIUM") {
      return `<svg width="12" height="12" viewBox="0 0 12 12" fill="none" aria-hidden="true"><circle cx="6" cy="6" r="4.5" fill="#E9A825"/></svg>`;
    }
    return `<svg width="12" height="12" viewBox="0 0 12 12" fill="none" aria-hidden="true"><circle cx="6" cy="6" r="4.5" fill="#32A872"/></svg>`;
  }

  function formDotsHtml(items) {
    if (!items || !items.length) {
      return `<span class="team-sub" style="opacity:.75;">暂无近期战绩</span>`;
    }
    return (
      `<div class="form-dots" aria-label="近5场正式赛战绩（从左到右由近及远）">` +
      `<span class="form-caption">近${items.length}场</span>` +
      items
        .map((m, idx) => {
          const compTxt = m.competition ? `[${m.competition}] ` : "";
          const orderTxt = idx === 0 ? "（最近一场）" : "";
          const tip = `${m.date} ${compTxt}${m.is_home ? "主" : "客"} ${m.score} 对阵 ${m.opponent}${orderTxt}`;
          return `<span class="form-dot ${escHtml(m.result)}" title="${escHtml(tip)}">${escHtml(m.label)}</span>`;
        })
        .join("") +
      `</div>`
    );
  }

  function availBadgeHtml(avail) {
    if (avail === "OUT" || avail === "BENCHED") {
      const txt = avail === "BENCHED" ? "轮休/替补" : "缺阵";
      return `<span class="avail-pill out"><svg width="9" height="9" viewBox="0 0 12 12" fill="none" aria-hidden="true"><path d="M5 1H7V5H11V7H7V11H5V7H1V5H5V1Z" fill="currentColor"/></svg>${txt}</span>`;
    }
    if (avail === "DOUBTFUL") {
      return `<span class="avail-pill doubt"><span style="width:6px;height:6px;border-radius:999px;background:currentColor;"></span>存疑</span>`;
    }
    const txt = avail === "CONFIRMED_XI" ? "官宣首发" : "预计首发";
    return `<span class="avail-pill ok"><span style="width:6px;height:6px;border-radius:999px;background:currentColor;"></span>${txt}</span>`;
  }

  function formatKickoffShort(kickoffUtc, kickoffDate) {
    if (!kickoffUtc) return kickoffDate || "";
    try {
      const dt = new Date(kickoffUtc);
      if (Number.isNaN(dt.getTime())) return kickoffDate || "";
      const m = String(dt.getMonth() + 1).padStart(2, "0");
      const d = String(dt.getDate()).padStart(2, "0");
      const hh = String(dt.getHours()).padStart(2, "0");
      const mm = String(dt.getMinutes()).padStart(2, "0");
      return `${m}-${d} ${hh}:${mm}`;
    } catch {
      return kickoffDate || "";
    }
  }

  // -------------------------------------------------------------------------
  // Navigation, Status Popover & Modals
  // -------------------------------------------------------------------------
  window.switchPage = function switchPage(name) {
    state.page = name;
    const isPredict = name === "predict";
    document.getElementById("page-predict").classList.toggle("hidden", !isPredict);
    document.getElementById("page-history").classList.toggle("hidden", isPredict);
    document.getElementById("ticker-bar").classList.toggle("hidden", !isPredict);
    document.getElementById("kit-ribbon").classList.toggle("hidden", !isPredict);

    document.getElementById("nav-predict").classList.toggle("active", isPredict);
    document.getElementById("nav-history").classList.toggle("active", !isPredict);

    if (!isPredict) {
      loadHistoryAndCalibration();
      if (!state.autoSyncedOnce) {
        state.autoSyncedOnce = true;
        window.syncFinishedResults(true);
      }
    }
  };

  window.toggleStatusPopover = function toggleStatusPopover(ev) {
    if (ev) ev.stopPropagation();
    const pop = document.getElementById("status-popover");
    if (pop) pop.classList.toggle("hidden");
  };

  window.openCustomModal = function openCustomModal() {
    document.getElementById("custom-modal").classList.remove("hidden");
    const homeInput = document.getElementById("home_team");
    if (homeInput) setTimeout(() => homeInput.focus(), 40);
  };

  window.closeCustomModal = function closeCustomModal() {
    document.getElementById("custom-modal").classList.add("hidden");
  };

  window.closeSnapshotModal = function closeSnapshotModal() {
    document.getElementById("snapshot-modal").classList.add("hidden");
  };

  document.addEventListener("click", (e) => {
    const pop = document.getElementById("status-popover");
    const chip = document.getElementById("status-chip-btn");
    if (pop && !pop.classList.contains("hidden") && !pop.contains(e.target) && chip && !chip.contains(e.target)) {
      pop.classList.add("hidden");
    }
  });

  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape") {
      window.closeCustomModal();
      window.closeSnapshotModal();
      const pop = document.getElementById("status-popover");
      if (pop) pop.classList.add("hidden");
    }
  });

  // -------------------------------------------------------------------------
  // Upcoming Fixtures Ticker
  // -------------------------------------------------------------------------
  function renderUpcomingList(list, labelSuffix) {
    state.upcomingList = list;
    const scroller = document.getElementById("fixture-scroller");
    if (!scroller) return;

    if (!list.length) {
      scroller.innerHTML = `<div class="fixture-empty">该联赛未来 7 天暂无待开赛场次，可切换其他联赛、点击刷新或打开「自选比赛」</div>`;
      return;
    }

    scroller.innerHTML = list
      .slice(0, 18)
      .map((fx, idx) => {
        const isActive = idx === state.selectedFixtureIdx;
        const accent = fx.home_color || "#144A32";
        const timeStr = formatKickoffShort(fx.kickoff_utc, fx.kickoff_date);
        const tag = fx.derby_tier > 0
          ? `<span class="fx-tag-derby">${fx.derby_tier >= 3 ? "死敌德比" : "德比战"}</span>`
          : fx.has_live_odds
          ? `<span class="fx-tag-odds">实时盘口</span>`
          : `<span>${escHtml(leagueLabel(fx.league_code))}</span>`;
        return `
          <button class="fx-card ${isActive ? "active" : ""}" style="--fx-accent:${escHtml(accent)};" ${
          state.inFlight ? "disabled" : ""
        } onclick="pickFixtureByIdx(${idx})" title="${escHtml(fx.home_team_zh)} vs ${escHtml(fx.away_team_zh)} (${escHtml(timeStr)})">
            <div class="fx-meta">
              ${tag}
              <span class="num">${escHtml(timeStr)}</span>
            </div>
            <div class="fx-team-row">${crestHtml(fx.home_logo, fx.home_abbr, fx.home_color, 16)} <span>${escHtml(fx.home_team_zh)}</span></div>
            <div class="fx-team-row">${crestHtml(fx.away_logo, fx.away_abbr, fx.away_color, 16)} <span>${escHtml(fx.away_team_zh)}</span></div>
          </button>
        `;
      })
      .join("");

    if (labelSuffix) {
      const hint = document.getElementById("welcome-ticker-hint");
      if (hint) hint.textContent = `已为你同步 ${list.length} 场近期赛程${labelSuffix}，点击上方任意场次即可生成赛前前瞻`;
    }
    requestAnimationFrame(updateTickerScrollButtons);
  }

  function updateTickerScrollButtons() {
    const scroller = document.getElementById("fixture-scroller");
    const prevBtn = document.getElementById("ticker-prev-btn");
    const nextBtn = document.getElementById("ticker-next-btn");
    if (!scroller || !prevBtn || !nextBtn) return;
    const maxScroll = Math.max(0, scroller.scrollWidth - scroller.clientWidth);
    prevBtn.disabled = scroller.scrollLeft <= 4;
    nextBtn.disabled = maxScroll <= 4 || scroller.scrollLeft >= maxScroll - 4;
  }

  window.scrollFixtures = function scrollFixtures(dir) {
    const scroller = document.getElementById("fixture-scroller");
    if (!scroller) return;
    const step = Math.max(260, Math.round(scroller.clientWidth * 0.72));
    scroller.scrollBy({ left: dir * step, behavior: "smooth" });
    setTimeout(updateTickerScrollButtons, 280);
  };

  window.loadUpcoming = async function loadUpcoming(league, btnEl, forceRefresh = false) {
    state.league = league;
    state.selectedFixtureIdx = -1;
    if (btnEl) {
      document.querySelectorAll(".lg-btn").forEach((b) => b.classList.remove("active"));
      btnEl.classList.add("active");
    }

    const cached = !forceRefresh ? state.upcomingCache[league] : null;
    if (cached && Date.now() - cached.ts < 10 * 60 * 1000) {
      renderUpcomingList(cached.list, "");
      return;
    }

    const scroller = document.getElementById("fixture-scroller");
    if (scroller) scroller.innerHTML = `<div class="fixture-empty">正在同步未来 7 天赛程...</div>`;

    try {
      const res = await fetch(`/api/v1/upcoming?league=${encodeURIComponent(league)}&refresh=${forceRefresh ? "true" : "false"}`);
      const data = await res.json();
      const list = data.fixtures || [];
      if (list.length) {
        state.upcomingCache[league] = { list, ts: Date.now() };
      }
      renderUpcomingList(list, "");
    } catch {
      if (scroller) {
        scroller.innerHTML = `<div class="fixture-empty">赛程同步暂时受限，可点击刷新重试或打开「自选比赛」</div>`;
      }
    }
  };

  window.refreshCurrentLeague = function refreshCurrentLeague() {
    window.loadUpcoming(state.league || "EPL", null, true);
  };

  window.pickFixtureByIdx = function pickFixtureByIdx(idx) {
    if (state.inFlight) return;
    const fx = state.upcomingList[idx];
    if (!fx) return;
    state.selectedFixtureIdx = idx;
    renderUpcomingList(state.upcomingList, "");

    document.getElementById("home_team").value = fx.home_team_zh;
    document.getElementById("away_team").value = fx.away_team_zh;
    document.getElementById("kickoff_date").value = fx.kickoff_date;
    document.getElementById("competition_hint").value = leagueLabel(fx.league_code);
    ["odds_h", "odds_d", "odds_a", "odds_o25", "odds_u25"].forEach((id) => {
      const el = document.getElementById(id);
      if (el) el.value = "";
    });
    window.runLivePredict();
  };

  // -------------------------------------------------------------------------
  // Prediction & Demo Execution
  // -------------------------------------------------------------------------
  function setLoading(flag, label) {
    state.inFlight = flag;
    const btn = document.getElementById("predict-submit-btn");
    if (btn) {
      btn.disabled = flag;
      btn.textContent = flag ? "正在分析..." : "生成赛前前瞻";
    }
    document.querySelectorAll(".fx-card").forEach((el) => {
      el.disabled = flag;
    });
    const skel = document.getElementById("loading-skeleton");
    const skelText = document.getElementById("loading-skeleton-text");
    if (skel) skel.classList.toggle("hidden", !flag);
    if (skelText && label) skelText.textContent = label;

    if (state.loaderTimer) {
      clearInterval(state.loaderTimer);
      state.loaderTimer = null;
    }
    if (flag) {
      const welcome = document.getElementById("welcome-state");
      if (welcome) welcome.classList.add("hidden");
      const stepEls = Array.from(document.querySelectorAll("#loader-steps .loader-step"));
      let stepIdx = 0;
      const paintSteps = () => {
        stepEls.forEach((el, i) => {
          el.classList.toggle("done", i < stepIdx);
          el.classList.toggle("active", i === stepIdx);
        });
      };
      paintSteps();
      state.loaderTimer = setInterval(() => {
        stepIdx = Math.min(stepEls.length - 1, stepIdx + 1);
        paintSteps();
      }, 650);
    }
  }

  window.runLivePredict = async function runLivePredict() {
    if (state.inFlight) return;
    const home = document.getElementById("home_team").value.trim();
    const away = document.getElementById("away_team").value.trim();
    if (!home || !away) {
      showToast("请输入主队和客队名称", "warn");
      return;
    }

    const oh = parseFloat(document.getElementById("odds_h").value);
    const od = parseFloat(document.getElementById("odds_d").value);
    const oa = parseFloat(document.getElementById("odds_a").value);
    const o25 = parseFloat(document.getElementById("odds_o25").value);
    const u25 = parseFloat(document.getElementById("odds_u25").value);

    let manualOdds = null;
    if (oh > 1.01 && od > 1.01 && oa > 1.01) {
      manualOdds = {
        home_win: oh,
        draw: od,
        away_win: oa,
        over_2_5: o25 > 1.01 ? o25 : null,
        under_2_5: u25 > 1.01 ? u25 : null,
      };
    }

    const payload = {
      home_team: home,
      away_team: away,
      kickoff_date: document.getElementById("kickoff_date").value || null,
      competition_hint: document.getElementById("competition_hint").value.trim() || null,
      neutral_venue: document.getElementById("neutral_venue").checked,
      force_refresh: document.getElementById("force_refresh").checked,
      manual_odds_override: manualOdds,
    };

    window.closeCustomModal();
    if (state.page !== "predict") window.switchPage("predict");

    const seq = ++state.seq;
    const t0 = performance.now();
    setLoading(true, `正在汇总 ${home} vs ${away} 的实力战绩、盘口、伤停与赛前新闻...`);
    try {
      const res = await fetch("/api/v1/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "分析请求失败");
      if (seq === state.seq) {
        state.lastReport = data.report;
        state.lastDiff = data.diff;
        state.lastMeta = data.match_meta || {};
        state.lastElapsedSec = ((performance.now() - t0) / 1000).toFixed(2);
        renderPredictionStage();
      }
    } catch (err) {
      if (seq === state.seq) showToast("分析出错：" + err.message, "error");
    } finally {
      if (seq === state.seq) setLoading(false);
    }
  };

  window.runDemo = async function runDemo(scenario) {
    if (state.inFlight) return;
    window.closeCustomModal();
    if (state.page !== "predict") window.switchPage("predict");
    state.selectedFixtureIdx = -1;
    renderUpcomingList(state.upcomingList, "");

    const seq = ++state.seq;
    const t0 = performance.now();
    setLoading(true, "正在加载经典比赛场景并生成赛前前瞻...");
    try {
      const res = await fetch("/api/v1/demo", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ scenario }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "案例加载失败");
      if (seq === state.seq) {
        state.lastReport = data.report;
        state.lastDiff = data.diff;
        state.lastMeta = data.match_meta || {};
        state.lastElapsedSec = ((performance.now() - t0) / 1000).toFixed(2);
        renderPredictionStage();
      }
    } catch (err) {
      if (seq === state.seq) showToast("案例加载出错：" + err.message, "error");
    } finally {
      if (seq === state.seq) setLoading(false);
    }
  };

  window.setSubTab = function setSubTab(tab) {
    state.subTab = tab;
    renderSubPanel();
  };

  // -------------------------------------------------------------------------
  // Render Prediction Hero + Club-Split Stadium Scoreboard + 4 Sub-Tabs
  // -------------------------------------------------------------------------
  function renderPredictionStage() {
    const report = state.lastReport;
    if (!report) return;
    const diff = state.lastDiff;
    const meta = state.lastMeta || {};

    document.getElementById("welcome-state").classList.add("hidden");
    const area = document.getElementById("result-area");
    area.classList.remove("hidden");

    const hColor = meta.home_color || "#1A5E3E";
    const aColor = meta.away_color || "#1F436E";

    // Update top Club-Kit Split Ribbon
    document.getElementById("kit-ribbon").innerHTML = `
      <div class="kit-ribbon-half" style="background:${escHtml(hColor)};"></div>
      <div class="kit-ribbon-half" style="background:${escHtml(aColor)};"></div>
    `;

    // 1. Pre-Match Change Comparison Banner
    const diffBox = document.getElementById("diff-box");
    if (diff) {
      const ps = diff.probability_shift || {};
      const drivers = (diff.top_change_drivers || [])
        .map(
          (d) =>
            `<li><strong>【${escHtml(dimShortName(d.dimension))}】</strong> ${escHtml(humanizeText(d.summary))}</li>`
        )
        .join("");
      diffBox.innerHTML = `
        <div class="diff-head">
          <span class="diff-pill">临场变化对比</span>
          <strong>${escHtml(stageLabel(diff.from_snapshot.stage))} → ${escHtml(stageLabel(diff.to_snapshot.stage))}</strong>
          <span class="num">主胜 <b>${fmtDeltaPct(ps.home)}</b> · 平局 <b>${fmtDeltaPct(ps.draw)}</b> · 客胜 <b>${fmtDeltaPct(ps.away)}</b> · 爆冷指数 <b>${diff.uvi_shift >= 0 ? "+" : ""}${diff.uvi_shift}</b></span>
        </div>
        ${drivers ? `<ul class="diff-drivers">${drivers}</ul>` : ""}
      `;
      diffBox.classList.remove("hidden");
    } else {
      diffBox.classList.add("hidden");
    }

    // 2. Club-Color Split Stadium Scoreboard Background
    const hOuter = shadeClubColor(hColor, 0.34);
    const hInner = shadeClubColor(hColor, 0.16);
    const aInner = shadeClubColor(aColor, 0.16);
    const aOuter = shadeClubColor(aColor, 0.34);
    const splitBg = `
      radial-gradient(rgba(255, 255, 255, 0.055) 1px, transparent 0),
      linear-gradient(106deg,
        ${hOuter} 0%,
        ${hInner} 49.4%,
        rgba(250, 252, 250, 0.32) 49.55%,
        rgba(250, 252, 250, 0.32) 50.05%,
        ${aInner} 50.2%,
        ${aOuter} 100%)
    `;

    const uvi = report.volatility_alert;
    const comp = report.data_completeness;
    const gs = report.goals_and_scorelines;
    const fm = report.probabilities_90m.final_model;
    const dlt = report.probabilities_90m.delta_vs_anchor || {};
    const mkt = report.probabilities_90m.market_prior;
    const deltaRefLabel = mkt ? "较盘口" : "较实力基准";

    const topScore = (gs.top_scorelines && gs.top_scorelines[0]) ? gs.top_scorelines[0].score : "-";
    const odds = meta.odds || {};
    const oddsText = odds.available && odds.home_win && odds.draw && odds.away_win
      ? `${Number(odds.home_win).toFixed(2)} / ${Number(odds.draw).toFixed(2)} / ${Number(odds.away_win).toFixed(2)}`
      : "暂无盘口 · 凭实力推演";

    const matchBadge = meta.derby_name
      ? `${meta.derby_name} · ${derbyTierLabel(meta.derby_tier)}`
      : stageLabel(report.stage);

    const kickoffShort = formatKickoffShort(meta.kickoff_utc, report.kickoff_date);
    const homeRestTxt = meta.home_rest_days != null ? ` · 休整 ${meta.home_rest_days} 天` : "";
    const awayRestTxt = meta.away_rest_days != null ? ` · 休整 ${meta.away_rest_days} 天` : "";
    const uviLvlTxt = uviLevelLabel(uvi.level);
    const uviHeadlineClean = humanizeText(uvi.headline);

    // Perimeter LED Hoarding Items (100% Football-Fan Language)
    const hoardingParts = [
      { txt: matchBadge, accent: true },
      { txt: meta.venue || report.competition_name, accent: false },
      { txt: `预计进球 ${gs.lambda_home.toFixed(2)} : ${gs.lambda_away.toFixed(2)}`, accent: false },
      { txt: `赛前赔率 ${oddsText}`, accent: false },
      { txt: `全场 3 球及以上 ${fmtPct(gs.over_2_5_prob)} · 双方都有进球 ${fmtPct(gs.btts_prob)}`, accent: false },
      { txt: `赛前${gradeLabel(comp.grade)} (${comp.score}分)`, accent: false },
      { txt: `爆冷指数 ${uvi.uvi_score}/100 · ${uviLvlTxt}`, accent: true },
    ];
    const hoardingUnit = hoardingParts
      .map(
        (it) =>
          `<span class="hoarding-item led-font ${it.accent ? "accent" : ""}"><span>${escHtml(it.txt)}</span><span class="hoarding-sep">//</span></span>`
      )
      .join("");

    // Dual-Perspective Comparison (Tactical Fundamentals vs AI Big Data)
    const mc = report.model_comparison;
    let mcHtml = "";
    if (mc) {
      const fp = mc.formula_probs;
      const mp = mc.ml_probs;
      const isMlPrimary = mc.active_mode === "ML_FUSION_PRIMARY";
      mcHtml = `
        <div class="mc-box">
          <div class="mc-head">
            <span class="mc-title">双视角交叉验证（综合战术模型 vs AI 历史大数据）</span>
            <span class="mc-badge ${isMlPrimary ? "" : "formula"}">${
              isMlPrimary ? "本场主用：AI 大数据增强（无盘口自动启用）" : "本场主用：综合战术模型（含盘口更稳健）"
            }</span>
          </div>
          <div class="mc-grid">
            <div>
              <div class="mc-row-head">
                <span>综合战术模型</span>
                <span class="num">${fmtPct(fp.home)} / ${fmtPct(fp.draw)} / ${fmtPct(fp.away)}</span>
              </div>
              <div class="mc-bar">
                <div style="width:${fp.home * 100}%;background:${escHtml(hColor)};"></div>
                <div style="width:${fp.draw * 100}%;background:#c5d5cb;"></div>
                <div style="width:${fp.away * 100}%;background:${escHtml(aColor)};"></div>
              </div>
            </div>
            <div>
              <div class="mc-row-head">
                <span>AI 历史大数据（10 赛季欧洲联赛）</span>
                <span class="num">${fmtPct(mp.home)} / ${fmtPct(mp.draw)} / ${fmtPct(mp.away)}</span>
              </div>
              <div class="mc-bar">
                <div style="width:${mp.home * 100}%;background:${escHtml(hColor)};"></div>
                <div style="width:${mp.draw * 100}%;background:#c5d5cb;"></div>
                <div style="width:${mp.away * 100}%;background:${escHtml(aColor)};"></div>
              </div>
            </div>
          </div>
          ${mc.consensus_note ? `<div class="mc-note">${escHtml(humanizeText(mc.consensus_note))}</div>` : ""}
        </div>
      `;
    }

    const warnsHtml = (comp.warnings && comp.warnings.length)
      ? `<ul class="warn-list">${comp.warnings.map((w) => `<li>${escHtml(humanizeText(w))}</li>`).join("")}</ul>`
      : "";

    const riskTagsInline = (uvi.risk_tags || [])
      .map((t) => riskTagLabel(t))
      .filter(Boolean)
      .slice(0, 4)
      .map((label) => `<span class="chip warn">${escHtml(label)}</span>`)
      .join(" ");

    document.getElementById("hero-container").innerHTML = `
      <section class="hero-card">
        <div class="stadium-hero" style="background:${splitBg};background-size:7px 7px, 100% 100%;">
          <svg class="stadium-watermark" viewBox="0 0 900 280" preserveAspectRatio="xMidYMid slice" aria-hidden="true">
            <g stroke="rgba(255,255,255,0.11)" stroke-width="1.4" fill="none">
              <circle cx="450" cy="145" r="78"/>
              <circle cx="450" cy="145" r="3" fill="rgba(255,255,255,0.2)"/>
              <rect x="20" y="64" width="84" height="162" rx="2"/>
              <rect x="796" y="64" width="84" height="162" rx="2"/>
            </g>
          </svg>

          <div class="stadium-top">
            <div class="stadium-meta">
              <span class="stadium-tag">${escHtml(matchBadge)}</span>
              <span>${escHtml(report.competition_name)}</span>
              <span style="opacity:.45;">|</span>
              <span class="led-font" style="opacity:.86;">${escHtml(meta.venue || report.kickoff_date)}</span>
            </div>
            <div class="stadium-uvi" title="${escHtml(uviHeadlineClean)}">
              ${uviCardIcon(uvi.level)}
              <span class="num">爆冷指数 ${uvi.uvi_score} · ${escHtml(uviLvlTxt)}</span>
            </div>
          </div>

          <div class="stadium-grid">
            <div class="team-side home">
              <div class="team-ident">
                <div class="team-text">
                  <div class="team-en led-font">${escHtml(meta.home_en || "")}</div>
                  <div class="team-name">${escHtml(report.home_team)}</div>
                  <div class="team-sub num">实力值 ${meta.home_elo ?? "-"}${escHtml(homeRestTxt)}</div>
                </div>
                <div class="crest-medallion">${crestHtml(meta.home_logo, meta.home_abbr, hColor, 48)}</div>
              </div>
              ${formDotsHtml(meta.home_recent_form)}
            </div>

            <div class="led-window" aria-label="预计进球比分牌">
              <div class="led-caption">预计进球</div>
              <div class="led-score-row led-font">
                <span class="led-xg-val" style="border-bottom-color:${escHtml(hColor)};" title="${escHtml(report.home_team)} 预计进球">${gs.lambda_home.toFixed(2)}</span>
                <span class="colon">:</span>
                <span class="led-xg-val" style="border-bottom-color:${escHtml(aColor)};" title="${escHtml(report.away_team)} 预计进球">${gs.lambda_away.toFixed(2)}</span>
              </div>
              <div class="led-foot led-font">
                <span>${escHtml(kickoffShort)}</span>
                <span style="opacity:.45;margin:0 5px;">·</span>
                <span>最热比分 <b class="amber">${escHtml(topScore)}</b></span>
              </div>
            </div>

            <div class="team-side away">
              <div class="team-ident">
                <div class="crest-medallion">${crestHtml(meta.away_logo, meta.away_abbr, aColor, 48)}</div>
                <div class="team-text">
                  <div class="team-en led-font">${escHtml(meta.away_en || "")}</div>
                  <div class="team-name">${escHtml(report.away_team)}</div>
                  <div class="team-sub num">实力值 ${meta.away_elo ?? "-"}${escHtml(awayRestTxt)}</div>
                </div>
              </div>
              ${formDotsHtml(meta.away_recent_form)}
            </div>
          </div>
        </div>

        <div class="led-hoarding" aria-label="赛场实时信息条">
          <div class="hoarding-track">${hoardingUnit}${hoardingUnit}</div>
        </div>
        <div class="mowed-turf" aria-hidden="true"></div>

        <div class="hero-verdict">
          <div class="prob-row">
            <div class="prob-col">
              <div class="prob-lbl">${escHtml(report.home_team)} 胜</div>
              <div class="prob-val num" style="color:${escHtml(hColor)};">${fmtPct(fm.home)}</div>
              <div class="prob-delta num ${(dlt.home || 0) >= 0 ? "pos" : "neg"}">${deltaRefLabel} ${fmtDeltaPct(dlt.home)}</div>
            </div>
            <div class="prob-col center">
              <div class="prob-lbl">90 分钟平局</div>
              <div class="prob-val num" style="color:#4a6154;">${fmtPct(fm.draw)}</div>
              <div class="prob-delta num ${(dlt.draw || 0) >= 0 ? "pos" : "neg"}">${deltaRefLabel} ${fmtDeltaPct(dlt.draw)}</div>
            </div>
            <div class="prob-col right">
              <div class="prob-lbl">${escHtml(report.away_team)} 胜</div>
              <div class="prob-val num" style="color:${escHtml(aColor)};">${fmtPct(fm.away)}</div>
              <div class="prob-delta num ${(dlt.away || 0) >= 0 ? "pos" : "neg"}">${deltaRefLabel} ${fmtDeltaPct(dlt.away)}</div>
            </div>
          </div>

          <div class="bar-group">
            <div class="bar-main" aria-label="胜平负预测概率条">
              <div style="width:${fm.home * 100}%;background:${escHtml(hColor)};"></div>
              <div style="width:${fm.draw * 100}%;background:#c6d7cd;"></div>
              <div style="width:${fm.away * 100}%;background:${escHtml(aColor)};"></div>
            </div>
            ${
              mkt
                ? `<div class="bar-ref-wrap">
                    <div class="bar-ref" aria-label="机构盘口隐含胜率条">
                      <div style="width:${mkt.home * 100}%;background:${escHtml(hColor)};"></div>
                      <div style="width:${mkt.draw * 100}%;background:#c6d7cd;"></div>
                      <div style="width:${mkt.away * 100}%;background:${escHtml(aColor)};"></div>
                    </div>
                    <span class="bar-ref-label num">机构盘口参考 ${fmtPct(mkt.home)} / ${fmtPct(mkt.draw)} / ${fmtPct(mkt.away)}</span>
                  </div>`
                : ""
            }
          </div>

          ${mcHtml}

          <div class="narrative-box">
            <div style="margin-bottom:${riskTagsInline ? "8px" : "0"};">${escHtml(humanizeText(report.narrative_summary))}</div>
            ${riskTagsInline ? `<div style="display:flex;flex-wrap:wrap;gap:6px;">${riskTagsInline}</div>` : ""}
          </div>
          ${warnsHtml}
        </div>
      </section>
    `;

    // Clean, fan-friendly status summary next to sub-tabs
    const elapsedEl = document.getElementById("predict-elapsed");
    if (elapsedEl) {
      elapsedEl.textContent = `${gradeLabel(comp.grade)}（${comp.score}分）· ${anchorLabel(report.anchor_source)} · 用时 ${state.lastElapsedSec || "-"}秒`;
    }

    // Initialize tactical preview selection (default: first star pair / matchup)
    const tp = meta.tactical_preview;
    if (tp && tp.available && tp.default_radar_pair && tp.default_radar_pair.length === 2) {
      state.tacticalHomeId = tp.default_radar_pair[0];
      state.tacticalAwayId = tp.default_radar_pair[1];
      const matched = (tp.matchups || []).find(
        (m) => m.home_player_id === state.tacticalHomeId && m.away_player_id === state.tacticalAwayId
      );
      state.tacticalMatchupId = matched ? matched.id : null;
    } else {
      state.tacticalHomeId = null;
      state.tacticalAwayId = null;
      state.tacticalMatchupId = null;
    }

    renderSubPanel();
  }

  function renderSubPanel() {
    const report = state.lastReport;
    if (!report) return;
    const meta = state.lastMeta || {};
    const hColor = meta.home_color || "#1A5E3E";
    const aColor = meta.away_color || "#1F436E";

    ["overview", "matrix", "radar", "news"].forEach((k) => {
      const btn = document.getElementById("sub-" + k);
      if (btn) btn.classList.toggle("active", state.subTab === k);
    });

    const container = document.getElementById("sub-panel-body");
    const gs = report.goals_and_scorelines;
    const dims = report.five_dimension_breakdown || [];

    if (state.subTab === "overview") {
      const dimsHtml = dims
        .map((d) => {
          const hScore = Number(d.home_display_score || 0);
          const aScore = Number(d.away_display_score || 0);
          const hBarPct = Math.max(8, Math.min(100, (hScore / 10) * 100));
          const aBarPct = Math.max(8, Math.min(100, (aScore / 10) * 100));
          const hLead = hScore > aScore + 0.05;
          const aLead = aScore > hScore + 0.05;
          const lean = formatDimensionLean(d, report.home_team, report.away_team, hColor, aColor);
          const leanDot = lean.dotColor
            ? `<span class="lean-dot" style="background:${escHtml(lean.dotColor)};"></span>`
            : "";

          const extraChips = [];
          if (d.volatility_boost >= 5) {
            extraChips.push(`<span class="chip warn">变数升温</span>`);
          }

          const dm = d.detail_metrics || {};
          const homeShock = (dm.home_shock && dm.home_shock.regime) || dm.home_shock_type;
          const awayShock = (dm.away_shock && dm.away_shock.regime) || dm.away_shock_type;
          if (homeShock && SHOCK_BADGE_MAP[homeShock]) {
            const b = SHOCK_BADGE_MAP[homeShock];
            extraChips.push(`<span class="chip ${b.cls}">主队${escHtml(b.text)}</span>`);
          }
          if (awayShock && SHOCK_BADGE_MAP[awayShock]) {
            const b = SHOCK_BADGE_MAP[awayShock];
            extraChips.push(`<span class="chip ${b.cls}">客队${escHtml(b.text)}</span>`);
          }

          const homeBrk = dm.home_break && dm.home_break.regime;
          const awayBrk = dm.away_break && dm.away_break.regime;
          const sharedBrk =
            homeBrk && homeBrk !== "NORMAL"
              ? homeBrk
              : awayBrk && awayBrk !== "NORMAL"
              ? awayBrk
              : null;
          if (sharedBrk && BREAK_BADGE_MAP[sharedBrk]) {
            const b = BREAK_BADGE_MAP[sharedBrk];
            extraChips.push(`<span class="chip ${b.cls}">${escHtml(b.text)}</span>`);
          }

          const citedHtml =
            d.cited_events && d.cited_events.length
              ? `<ul class="cited-list">${d.cited_events
                  .map((ev) => {
                    const srcs = (ev.sources || [])
                      .map(
                        (s) =>
                          `<a href="${escHtml(s.url)}" target="_blank" rel="noopener">[${escHtml(sourceTierLabel(s.source_tier))} · ${escHtml(s.source_name)}]</a>`
                      )
                      .join(" ");
                    return `<li><strong>【${escHtml(eventCategoryLabel(ev.event_category))}】</strong> ${escHtml(humanizeText(ev.summary))} ${srcs}</li>`;
                  })
                  .join("")}</ul>`
              : "";

          return `
            <div class="dim-row">
              <div class="dim-top">
                <div class="dim-name-wrap">
                  <span class="dim-name">${escHtml(dimName(d.dimension, d.label))}</span>
                  ${extraChips.join("")}
                </div>
                <span class="dim-delta ${lean.cls}">${leanDot}${escHtml(lean.text)}</span>
              </div>
              <div class="b2b-row" title="${escHtml(report.home_team)} ${hScore.toFixed(1)} 分 vs ${escHtml(report.away_team)} ${aScore.toFixed(1)} 分（满分 10 分）">
                <span class="b2b-score left num ${hLead ? "lead" : ""}" style="color:${hLead ? escHtml(hColor) : "var(--ink-2)"};">${hScore.toFixed(1)}</span>
                <div class="b2b-track">
                  <div class="b2b-half left">
                    <div class="b2b-fill left" style="width:${hBarPct.toFixed(1)}%;background:${escHtml(hColor)};opacity:${aLead ? "0.52" : "0.96"};"></div>
                  </div>
                  <div class="b2b-axis"></div>
                  <div class="b2b-half right">
                    <div class="b2b-fill right" style="width:${aBarPct.toFixed(1)}%;background:${escHtml(aColor)};opacity:${hLead ? "0.52" : "0.96"};"></div>
                  </div>
                </div>
                <span class="b2b-score right num ${aLead ? "lead" : ""}" style="color:${aLead ? escHtml(aColor) : "var(--ink-2)"};">${aScore.toFixed(1)}</span>
              </div>
              <p class="dim-exp">${escHtml(humanizeText(d.explanation))}</p>
              ${citedHtml}
            </div>
          `;
        })
        .join("");

      const topScoreHtml = (gs.top_scorelines || [])
        .map(
          (s, i) => `
          <div class="scoreline-item ${i === 0 ? "top" : ""}">
            <span class="scoreline-val led-font">${escHtml(s.score)}</span>
            <span class="scoreline-prob num">${fmtPct(s.prob)}</span>
          </div>`
        )
        .join("");

      const renderPlayers = (arr, col) => {
        if (!arr || !arr.length) return `<div class="panel-sub">暂未获取到关键球员出勤信息</div>`;
        return arr
          .map(
            (p) => `
            <div class="player-row">
              <div class="player-ident">
                ${playerAvatarHtml(p.photo, "", p.name, col, 26, false)}
                <span class="player-name" title="${escHtml(p.name)}（${escHtml(p.role_zh)}）">${escHtml(p.name)}</span>
              </div>
              ${availBadgeHtml(p.availability)}
            </div>`
          )
          .join("");
      };

      container.innerHTML = `
        <div class="split-grid">
          <section class="panel">
            <div class="panel-head">
              <h2 class="panel-title">五大看点走势拆解</h2>
              <span class="panel-sub b2b-legend">
                <span class="lean-dot" style="background:${escHtml(hColor)};"></span>${escHtml(shortTeamName(report.home_team))}（左）
                <span style="opacity:.45;margin:0 3px;">vs</span>
                <span class="lean-dot" style="background:${escHtml(aColor)};"></span>${escHtml(shortTeamName(report.away_team))}（右）· 满分 10 分
              </span>
            </div>
            ${dimsHtml}
          </section>

          <div>
            <section class="panel">
              <div class="panel-head">
                <h2 class="panel-title">最可能比分与进球走势</h2>
                <button class="link-btn" onclick="setSubTab('matrix')">查看完整比分表</button>
              </div>
              <div class="scoreline-list">${topScoreHtml}</div>
              <div class="mini-kpis">
                <div class="mini-kpi"><div class="k-l">全场 3 球及以上</div><div class="k-v num">${fmtPct(gs.over_2_5_prob)}</div></div>
                <div class="mini-kpi"><div class="k-l">双方都有进球</div><div class="k-v num">${fmtPct(gs.btts_prob)}</div></div>
              </div>
            </section>

            <section class="panel">
              <div class="panel-head">
                <h2 class="panel-title">关键球员出勤与历史交锋</h2>
                <span class="panel-sub">${report.stage === "LINEUP_CONFIRMED" ? "已同步官宣首发" : "赛前预计出勤"}</span>
              </div>
              <div class="players-grid">
                <div class="players-col">
                  <div class="players-col-head">${crestHtml(meta.home_logo, meta.home_abbr, hColor, 18)} <span>${escHtml(report.home_team)}</span></div>
                  ${renderPlayers(meta.home_players, hColor)}
                </div>
                <div class="players-col away">
                  <div class="players-col-head">${crestHtml(meta.away_logo, meta.away_abbr, aColor, 18)} <span>${escHtml(report.away_team)}</span></div>
                  ${renderPlayers(meta.away_players, aColor)}
                </div>
              </div>
              <div class="h2h-foot">${escHtml(meta.h2h_summary || "近 5 年暂无正式交手记录")}</div>
            </section>
          </div>
        </div>

        <div id="tactical-preview-root"></div>
      `;
      renderTacticalPreviewSection();
    } else if (state.subTab === "matrix") {
      const mat = gs.matrix_0_to_5 || [];
      const topScore = (gs.top_scorelines && gs.top_scorelines[0]) ? gs.top_scorelines[0].score : "-";
      let maxP = 0.01;
      mat.forEach((row) => row.forEach((v) => { if (v > maxP) maxP = v; }));
      let tbl = `<table class="heatmap num"><thead><tr><th>${escHtml(report.home_team)} \\ ${escHtml(report.away_team)}</th>`;
      for (let c = 0; c < (mat[0] ? mat[0].length : 6); c++) tbl += `<th>${c} 球</th>`;
      tbl += `</tr></thead><tbody>`;
      for (let r = 0; r < mat.length; r++) {
        tbl += `<tr><th>${r} 球</th>`;
        for (let c = 0; c < mat[r].length; c++) {
          const p = mat[r][c];
          const alpha = Math.min(0.68, (p / maxP) * 0.52);
          const isPeak = p >= maxP * 0.85;
          tbl += `<td class="${isPeak ? "peak" : ""}" style="background:rgba(20,107,69,${alpha.toFixed(2)});" title="${escHtml(report.home_team)} ${r} - ${c} ${escHtml(report.away_team)}：约 ${(p * 100).toFixed(1)}%">${(p * 100).toFixed(1)}%</td>`;
        }
        tbl += `</tr>`;
      }
      tbl += `</tbody></table>`;

      container.innerHTML = `
        <section class="panel">
          <div class="panel-head">
            <h2 class="panel-title">90 分钟常见比分概率分布（0–5 球）</h2>
            <span class="panel-sub num">预计进球：${escHtml(report.home_team)} ${gs.lambda_home.toFixed(2)} 球 vs ${escHtml(report.away_team)} ${gs.lambda_away.toFixed(2)} 球 · 最热比分 ${escHtml(topScore)}</span>
          </div>
          <div class="heatmap-wrap">${tbl}</div>
          <div class="h2h-foot">绿色越深表示该比分出现可能性越大；带深绿边框的格子为本场最热门比分。</div>
        </section>
      `;
    } else if (state.subTab === "radar") {
      const cx = 180, cy = 148, r = 92;
      const n = dims.length || 5;
      const pt = (idx, score) => {
        const ang = -Math.PI / 2 + (2 * Math.PI * idx) / n;
        const dist = (Math.max(0, Math.min(10, score)) / 10) * r;
        return [cx + dist * Math.cos(ang), cy + dist * Math.sin(ang)];
      };
      let rings = "";
      [2, 4, 6, 8, 10].forEach((lv) => {
        const pts = Array.from({ length: n }, (_, i) => pt(i, lv).join(",")).join(" ");
        rings += `<polygon points="${pts}" fill="none" stroke="#d0e1d7" stroke-width="1"/>`;
      });
      let axes = "";
      dims.forEach((d, i) => {
        const [x, y] = pt(i, 10);
        const [lx, ly] = pt(i, 12.6);
        axes += `<line x1="${cx}" y1="${cy}" x2="${x}" y2="${y}" stroke="#d0e1d7" stroke-width="1"/>`;
        axes += `<text x="${lx}" y="${ly}" fill="#2e4a3b" font-size="12" font-weight="600" text-anchor="middle" dominant-baseline="middle">${escHtml(dimShortName(d.dimension, d.label))}</text>`;
      });
      const homePts = dims.map((d, i) => pt(i, d.home_display_score).join(",")).join(" ");
      const awayPts = dims.map((d, i) => pt(i, d.away_display_score).join(",")).join(" ");

      const svg = `
        <svg width="360" height="305" viewBox="0 0 360 305" role="img" aria-label="五大能力对比雷达图">
          ${rings}${axes}
          <polygon points="${homePts}" fill="${escHtml(hColor)}" fill-opacity="0.20" stroke="${escHtml(hColor)}" stroke-width="2.2"/>
          <polygon points="${awayPts}" fill="${escHtml(aColor)}" fill-opacity="0.18" stroke="${escHtml(aColor)}" stroke-width="2.2"/>
          <circle cx="72" cy="288" r="5" fill="${escHtml(hColor)}"/>
          <text x="84" y="292" fill="#0f2318" font-size="12.5" font-weight="600">${escHtml(report.home_team)}</text>
          <circle cx="204" cy="288" r="5" fill="${escHtml(aColor)}"/>
          <text x="216" y="292" fill="#0f2318" font-size="12.5" font-weight="600">${escHtml(report.away_team)}</text>
        </svg>
      `;

      const rows = dims
        .map(
          (d) => `
          <div class="radar-table-row">
            <span style="font-weight:600;color:var(--ink);">${escHtml(dimName(d.dimension, d.label))}</span>
            <span class="num"><strong style="color:${escHtml(hColor)};">${escHtml(shortTeamName(report.home_team))} ${d.home_display_score}</strong> <span style="color:var(--muted);margin:0 4px;">vs</span> <strong style="color:${escHtml(aColor)};">${d.away_display_score} ${escHtml(shortTeamName(report.away_team))}</strong></span>
          </div>`
        )
        .join("");

      container.innerHTML = `
        <section class="panel">
          <div class="radar-grid">
            <div class="radar-wrap">${svg}</div>
            <div>
              <h2 class="panel-title" style="margin-bottom:10px;">双方五大综合能力对比（满分 10 分）</h2>
              ${rows}
            </div>
          </div>
        </section>
      `;
    } else {
      // Tab 4: Pre-Match Hot News & Verified Highlights
      const d5 = dims.find((d) => d.dimension === "D5_NEWS_AND_CATALYST" || d.dimension === "D5") || {};
      const events = d5.cited_events || [];
      const scanned = (d5.detail_metrics && d5.detail_metrics.scanned_articles) || [];

      const evHtml = events.length
        ? `<div class="news-list" style="margin-bottom:16px;">${events
            .map((ev) => {
              const srcs = (ev.sources || [])
                .map(
                  (s) =>
                    `<a href="${escHtml(s.url)}" target="_blank" rel="noopener">[${escHtml(sourceTierLabel(s.source_tier))} · ${escHtml(s.source_name)}]</a>`
                )
                .join(" ");
              const impactTxt = formatEventImpact(ev, report.home_team, report.away_team);
              return `<div class="news-item" style="background:var(--warn-bg);border-color:#ebd6a7;">
                <div>
                  <div class="news-title">【${escHtml(eventCategoryLabel(ev.event_category))}】 ${escHtml(humanizeText(ev.summary))}</div>
                  <div class="news-meta">${escHtml(impactTxt)} · ${srcs}</div>
                </div>
                <span class="tier-badge">重点动态</span>
              </div>`;
            })
            .join("")}</div>`
        : "";

      const artHtml = scanned.length
        ? `<div class="news-list">${scanned
            .map(
              (a) => `
              <div class="news-item">
                <div>
                  <a class="news-title" href="${escHtml(a.url)}" target="_blank" rel="noopener">${escHtml(a.title)}</a>
                  <div class="news-meta">${escHtml(a.source_name)} · 赛前相关报道</div>
                </div>
                <span class="tier-badge">${escHtml(sourceTierLabel(a.source_tier))}</span>
              </div>`
            )
            .join("")}</div>`
        : `<div class="panel-sub">本次暂无关联的实时赛前报道。</div>`;

      container.innerHTML = `
        <section class="panel">
          <div class="panel-head">
            <h2 class="panel-title">赛前热点新闻与更衣室动态</h2>
            <span class="panel-sub">共浏览 ${(d5.detail_metrics && d5.detail_metrics.articles_scanned_count) || scanned.length} 篇赛前报道</span>
          </div>
          ${evHtml}
          ${artHtml}
        </section>
      `;
    }
  }

  // -------------------------------------------------------------------------
  // Interactive Tactical Lineup Pitch + 4 Key Matchups + Core Player Radar
  // -------------------------------------------------------------------------
  window.pickTacticalMatchup = function pickTacticalMatchup(matchupId) {
    const tp = state.lastMeta && state.lastMeta.tactical_preview;
    if (!tp || !tp.available) return;
    const m = (tp.matchups || []).find((item) => item.id === matchupId);
    if (!m) return;
    state.tacticalMatchupId = m.id;
    state.tacticalHomeId = m.home_player_id;
    state.tacticalAwayId = m.away_player_id;
    renderTacticalPreviewSection();
  };

  window.selectTacticalPlayer = function selectTacticalPlayer(side, playerId) {
    const tp = state.lastMeta && state.lastMeta.tactical_preview;
    if (!tp || !tp.available) return;
    if (side === "home") state.tacticalHomeId = playerId;
    else state.tacticalAwayId = playerId;
    const matched = (tp.matchups || []).find(
      (m) => m.home_player_id === state.tacticalHomeId && m.away_player_id === state.tacticalAwayId
    );
    state.tacticalMatchupId = matched ? matched.id : null;
    renderTacticalPreviewSection();
  };

  window.resetTacticalStars = function resetTacticalStars() {
    const tp = state.lastMeta && state.lastMeta.tactical_preview;
    if (!tp || !tp.available || !tp.default_radar_pair || tp.default_radar_pair.length < 2) return;
    state.tacticalHomeId = tp.default_radar_pair[0];
    state.tacticalAwayId = tp.default_radar_pair[1];
    state.tacticalMatchupId = null;
    renderTacticalPreviewSection();
  };

  function buildPitchSvg(tp, report, hColor, aColor, selHome, selAway, isMobile) {
    const W = isMobile ? 460 : 920;
    const H = isMobile ? 760 : 450;
    const padX = isMobile ? 22 : 28;
    const padY = isMobile ? 24 : 22;
    const pw = W - padX * 2;
    const ph = H - padY * 2;

    const toCoord = (p) => {
      if (!isMobile) {
        return [padX + (p.x / 100) * pw, padY + (p.y / 100) * ph];
      }
      // Mobile vertical pitch: Home top half (x 0..50 -> y 0..50%), Away bottom half (x 50..100 -> y 50..100%)
      return [padX + (p.y / 100) * pw, padY + (p.x / 100) * ph];
    };

    // Mowed grass stripes
    let stripes = "";
    const nStripes = 10;
    if (!isMobile) {
      const sw = pw / nStripes;
      for (let i = 0; i < nStripes; i++) {
        stripes += `<rect x="${(padX + i * sw).toFixed(1)}" y="${padY}" width="${(sw + 0.5).toFixed(1)}" height="${ph}" fill="${i % 2 === 0 ? "#1a5738" : "#1f6140"}"/>`;
      }
    } else {
      const sh = ph / nStripes;
      for (let i = 0; i < nStripes; i++) {
        stripes += `<rect x="${padX}" y="${(padY + i * sh).toFixed(1)}" width="${pw}" height="${(sh + 0.5).toFixed(1)}" fill="${i % 2 === 0 ? "#1a5738" : "#1f6140"}"/>`;
      }
    }

    // Pitch chalk lines
    const linesSvg = !isMobile
      ? `
        <rect x="${padX}" y="${padY}" width="${pw}" height="${ph}" rx="4" fill="none" stroke="rgba(255,255,255,0.42)" stroke-width="1.6"/>
        <line x1="${W / 2}" y1="${padY}" x2="${W / 2}" y2="${padY + ph}" stroke="rgba(255,255,255,0.42)" stroke-width="1.5"/>
        <circle cx="${W / 2}" cy="${H / 2}" r="56" fill="none" stroke="rgba(255,255,255,0.38)" stroke-width="1.5"/>
        <circle cx="${W / 2}" cy="${H / 2}" r="3.2" fill="rgba(255,255,255,0.65)"/>
        <rect x="${padX}" y="${H / 2 - 112}" width="118" height="224" fill="none" stroke="rgba(255,255,255,0.38)" stroke-width="1.5"/>
        <rect x="${padX}" y="${H / 2 - 52}" width="42" height="104" fill="none" stroke="rgba(255,255,255,0.34)" stroke-width="1.3"/>
        <rect x="${padX + pw - 118}" y="${H / 2 - 112}" width="118" height="224" fill="none" stroke="rgba(255,255,255,0.38)" stroke-width="1.5"/>
        <rect x="${padX + pw - 42}" y="${H / 2 - 52}" width="42" height="104" fill="none" stroke="rgba(255,255,255,0.34)" stroke-width="1.3"/>
        <text x="${padX + 16}" y="${padY + 20}" fill="rgba(255,255,255,0.55)" font-size="11.5" font-weight="700">${escHtml(report.home_team)} · ${escHtml(tp.home.formation)} →</text>
        <text x="${padX + pw - 16}" y="${padY + 20}" fill="rgba(255,255,255,0.55)" font-size="11.5" font-weight="700" text-anchor="end">← ${escHtml(tp.away.formation)} · ${escHtml(report.away_team)}</text>
      `
      : `
        <rect x="${padX}" y="${padY}" width="${pw}" height="${ph}" rx="4" fill="none" stroke="rgba(255,255,255,0.42)" stroke-width="1.6"/>
        <line x1="${padX}" y1="${H / 2}" x2="${padX + pw}" y2="${H / 2}" stroke="rgba(255,255,255,0.42)" stroke-width="1.5"/>
        <circle cx="${W / 2}" cy="${H / 2}" r="48" fill="none" stroke="rgba(255,255,255,0.38)" stroke-width="1.5"/>
        <circle cx="${W / 2}" cy="${H / 2}" r="3" fill="rgba(255,255,255,0.65)"/>
        <rect x="${W / 2 - 102}" y="${padY}" width="204" height="92" fill="none" stroke="rgba(255,255,255,0.38)" stroke-width="1.5"/>
        <rect x="${W / 2 - 102}" y="${padY + ph - 92}" width="204" height="92" fill="none" stroke="rgba(255,255,255,0.38)" stroke-width="1.5"/>
        <text x="${padX + 12}" y="${padY + 18}" fill="rgba(255,255,255,0.6)" font-size="11" font-weight="700">${escHtml(report.home_team)} (${escHtml(tp.home.formation)})</text>
        <text x="${padX + 12}" y="${padY + ph - 8}" fill="rgba(255,255,255,0.6)" font-size="11" font-weight="700">${escHtml(report.away_team)} (${escHtml(tp.away.formation)})</text>
      `;

    // Tactical connector line between selected Home & Away players
    let linkSvg = "";
    if (selHome && selAway) {
      const [hx, hy] = toCoord(selHome);
      const [ax, ay] = toCoord(selAway);
      const mx = (hx + ax) / 2;
      const my = (hy + ay) / 2;
      linkSvg = `
        <line x1="${hx.toFixed(1)}" y1="${hy.toFixed(1)}" x2="${ax.toFixed(1)}" y2="${ay.toFixed(1)}"
              stroke="#f4c96b" stroke-width="3" stroke-dasharray="7 5" stroke-linecap="round" opacity="0.92"/>
        <rect x="${(mx - 16).toFixed(1)}" y="${(my - 10).toFixed(1)}" width="32" height="20" rx="10" fill="#101c16" stroke="#f4c96b" stroke-width="1.3"/>
        <text x="${mx.toFixed(1)}" y="${(my + 3.8).toFixed(1)}" fill="#f4c96b" font-size="10" font-weight="800" text-anchor="middle">VS</text>
      `;
    }

    const clipDefs = [];
    const renderNodes = (starters, side, color, selectedId) =>
      starters
        .map((p, idx) => {
          const [cx, cy] = toCoord(p);
          const isSel = p.id === selectedId;
          const labelTxt = p.short_name.length > 10 ? p.short_name.slice(0, 9) + "…" : p.short_name;
          const freqTxt = p.matches_30d > 0 ? `${p.starts_30d}/${p.matches_30d}` : "";
          const badgeR = isMobile ? 16 : 19;
          const tip = `${p.name} (#${p.jersey} · ${p.pos_zh})${p.matches_30d > 0 ? ` | 近月首发 ${p.starts_30d}/${p.matches_30d} 场` : ""}${p.replaced_for ? ` | 顶替伤缺 ${p.replaced_for}` : ""} — 点击加入下方雷达对比`;

          const pillW = Math.max(56, Math.min(98, labelTxt.length * 6.8 + 14));
          const subTag = p.replaced_for
            ? `<circle cx="${(cx + badgeR - 1).toFixed(1)}" cy="${(cy - badgeR + 2).toFixed(1)}" r="7.5" fill="#e9a825" stroke="#101c16" stroke-width="1.2"/><text x="${(cx + badgeR - 1).toFixed(1)}" y="${(cy - badgeR + 5.2).toFixed(1)}" fill="#101c16" font-size="8.5" font-weight="800" text-anchor="middle">替</text>`
            : p.availability === "DOUBTFUL"
            ? `<circle cx="${(cx + badgeR - 1).toFixed(1)}" cy="${(cy - badgeR + 2).toFixed(1)}" r="7.5" fill="#e9a825" stroke="#101c16" stroke-width="1.2"/><text x="${(cx + badgeR - 1).toFixed(1)}" y="${(cy - badgeR + 5.2).toFixed(1)}" fill="#101c16" font-size="9" font-weight="800" text-anchor="middle">?</text>`
            : "";

          let avatarCore = "";
          if (p.photo) {
            const clipId = `pclip_${side}_${idx}`;
            const imgR = badgeR - 1.5;
            clipDefs.push(`<clipPath id="${clipId}"><circle cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="${imgR.toFixed(1)}"/></clipPath>`);
            avatarCore = `
              <circle cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="${badgeR}" fill="#eaf3ee" stroke="${isSel ? "#f4c96b" : "rgba(255,255,255,0.92)"}" stroke-width="${isSel ? "2.8" : "2"}"/>
              <text x="${cx.toFixed(1)}" y="${(cy + 4.2).toFixed(1)}" fill="${escHtml(color)}" font-size="${isMobile ? "11" : "12"}" font-weight="800" text-anchor="middle" class="num">${escHtml(p.jersey)}</text>
              <image href="${escHtml(p.photo)}" x="${(cx - imgR).toFixed(1)}" y="${(cy - imgR).toFixed(1)}" width="${(imgR * 2).toFixed(1)}" height="${(imgR * 2).toFixed(1)}" preserveAspectRatio="xMidYMin slice" clip-path="url(#${clipId})"/>
              <circle cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="${badgeR}" fill="none" stroke="${isSel ? "#f4c96b" : escHtml(color)}" stroke-width="${isSel ? "2.8" : "2.2"}"/>
              <circle cx="${(cx + badgeR - 3).toFixed(1)}" cy="${(cy + badgeR - 4).toFixed(1)}" r="8" fill="${escHtml(color)}" stroke="#ffffff" stroke-width="1.3"/>
              <text x="${(cx + badgeR - 3).toFixed(1)}" y="${(cy + badgeR - 0.8).toFixed(1)}" fill="#ffffff" font-size="8.5" font-weight="800" text-anchor="middle" class="num">${escHtml(p.jersey)}</text>
            `;
          } else {
            avatarCore = `
              <circle cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="${badgeR}" fill="${escHtml(color)}" stroke="${isSel ? "#f4c96b" : "rgba(255,255,255,0.92)"}" stroke-width="${isSel ? "2.6" : "2"}"/>
              <text x="${cx.toFixed(1)}" y="${(cy + 4.2).toFixed(1)}" fill="#ffffff" font-size="${isMobile ? "11" : "12"}" font-weight="800" text-anchor="middle" class="num">${escHtml(p.jersey)}</text>
            `;
          }

          return `
            <g class="pitch-node ${isSel ? "selected" : ""}" onclick="selectTacticalPlayer('${side}', '${escHtml(p.id)}')" style="cursor:pointer;">
              <title>${escHtml(tip)}</title>
              ${isSel ? `<circle cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="${badgeR + 6}" fill="rgba(244,201,107,0.22)" stroke="#f4c96b" stroke-width="2"/>` : ""}
              ${avatarCore}
              ${subTag}
              <rect x="${(cx - pillW / 2).toFixed(1)}" y="${(cy + badgeR + 4).toFixed(1)}" width="${pillW.toFixed(1)}" height="${freqTxt ? "25" : "16"}" rx="6" fill="rgba(12,24,18,0.84)"/>
              <text x="${cx.toFixed(1)}" y="${(cy + badgeR + 15).toFixed(1)}" fill="#f6fbf8" font-size="10.2" font-weight="600" text-anchor="middle">${escHtml(labelTxt)}</text>
              ${freqTxt ? `<text x="${cx.toFixed(1)}" y="${(cy + badgeR + 25.5).toFixed(1)}" fill="#b6d0c1" font-size="8.8" text-anchor="middle" class="num">近月 ${escHtml(freqTxt)}</text>` : ""}
            </g>
          `;
        })
        .join("");

    const homeNodesSvg = renderNodes(tp.home.starters || [], "home", hColor, selHome ? selHome.id : null);
    const awayNodesSvg = renderNodes(tp.away.starters || [], "away", aColor, selAway ? selAway.id : null);

    return `
      <svg class="pitch-svg" viewBox="0 0 ${W} ${H}" role="img" aria-label="${escHtml(report.home_team)} 对阵 ${escHtml(report.away_team)} 预计首发阵型图">
        <defs>${clipDefs.join("")}</defs>
        <rect x="0" y="0" width="${W}" height="${H}" rx="14" fill="#14452c"/>
        ${stripes}
        ${linesSvg}
        ${linkSvg}
        ${homeNodesSvg}
        ${awayNodesSvg}
      </svg>
    `;
  }

  function buildPlayerRadarSvg(axes, hp, ap, hColor, aColor) {
    const cx = 175, cy = 148, r = 96;
    const n = axes.length || 6;
    const pt = (idx, score) => {
      const ang = -Math.PI / 2 + (2 * Math.PI * idx) / n;
      const dist = (Math.max(0, Math.min(100, Number(score || 0))) / 100) * r;
      return [cx + dist * Math.cos(ang), cy + dist * Math.sin(ang)];
    };

    let rings = "";
    [25, 50, 75, 100].forEach((lv) => {
      const pts = Array.from({ length: n }, (_, i) => pt(i, lv).map((v) => v.toFixed(1)).join(",")).join(" ");
      rings += `<polygon points="${pts}" fill="${lv === 100 ? "rgba(232,242,236,0.35)" : "none"}" stroke="#cde0d4" stroke-width="1"/>`;
    });

    let axisLines = "";
    axes.forEach((ax, i) => {
      const [x, y] = pt(i, 100);
      const [lx, ly] = pt(i, 124);
      axisLines += `<line x1="${cx}" y1="${cy}" x2="${x.toFixed(1)}" y2="${y.toFixed(1)}" stroke="#cde0d4" stroke-width="1"/>`;
      axisLines += `<text x="${lx.toFixed(1)}" y="${ly.toFixed(1)}" fill="#264334" font-size="11.8" font-weight="700" text-anchor="middle" dominant-baseline="middle">${escHtml(ax.label)}</text>`;
    });

    const hCoords = axes.map((ax, i) => pt(i, hp.radar[ax.key]));
    const aCoords = axes.map((ax, i) => pt(i, ap.radar[ax.key]));
    const hPoly = hCoords.map((c) => c.map((v) => v.toFixed(1)).join(",")).join(" ");
    const aPoly = aCoords.map((c) => c.map((v) => v.toFixed(1)).join(",")).join(" ");

    const dots =
      hCoords.map(([x, y]) => `<circle cx="${x.toFixed(1)}" cy="${y.toFixed(1)}" r="3.6" fill="${escHtml(hColor)}" stroke="#fff" stroke-width="1.2"/>`).join("") +
      aCoords.map(([x, y]) => `<circle cx="${x.toFixed(1)}" cy="${y.toFixed(1)}" r="3.6" fill="${escHtml(aColor)}" stroke="#fff" stroke-width="1.2"/>`).join("");

    return `
      <svg width="350" height="305" viewBox="0 0 350 305" role="img" aria-label="核心球员六维能力对比雷达图">
        ${rings}
        ${axisLines}
        <polygon points="${hPoly}" fill="${escHtml(hColor)}" fill-opacity="0.22" stroke="${escHtml(hColor)}" stroke-width="2.4"/>
        <polygon points="${aPoly}" fill="${escHtml(aColor)}" fill-opacity="0.18" stroke="${escHtml(aColor)}" stroke-width="2.4"/>
        ${dots}
        <circle cx="44" cy="290" r="5" fill="${escHtml(hColor)}"/>
        <text x="55" y="294" fill="#0f2318" font-size="12" font-weight="700">#${escHtml(hp.jersey)} ${escHtml(hp.short_name)}</text>
        <circle cx="192" cy="290" r="5" fill="${escHtml(aColor)}"/>
        <text x="203" y="294" fill="#0f2318" font-size="12" font-weight="700">#${escHtml(ap.jersey)} ${escHtml(ap.short_name)}</text>
      </svg>
    `;
  }

  function renderTacticalPreviewSection() {
    const root = document.getElementById("tactical-preview-root");
    const report = state.lastReport;
    const meta = state.lastMeta || {};
    if (!root || !report) return;

    const tp = meta.tactical_preview;
    if (!tp || !tp.available) {
      root.innerHTML = "";
      return;
    }

    const hColor = meta.home_color || "#1A5E3E";
    const aColor = meta.away_color || "#1F436E";
    const hStarters = tp.home.starters || [];
    const aStarters = tp.away.starters || [];
    const selHome = hStarters.find((p) => p.id === state.tacticalHomeId) || hStarters[0];
    const selAway = aStarters.find((p) => p.id === state.tacticalAwayId) || aStarters[0];
    if (selHome) state.tacticalHomeId = selHome.id;
    if (selAway) state.tacticalAwayId = selAway.id;

    const isMobile = typeof window !== "undefined" && window.innerWidth < 680;
    const pitchSvg = buildPitchSvg(tp, report, hColor, aColor, selHome, selAway, isMobile);

    // Absent / injured starters banner
    const absentChips = [
      ...(tp.home.absent_starters || []).map(
        (x) => `<span class="chip bad">${escHtml(shortTeamName(report.home_team))} · ${escHtml(x.name)}（${escHtml(x.pos_zh)}，${escHtml(x.reason)}）</span>`
      ),
      ...(tp.away.absent_starters || []).map(
        (x) => `<span class="chip bad">${escHtml(shortTeamName(report.away_team))} · ${escHtml(x.name)}（${escHtml(x.pos_zh)}，${escHtml(x.reason)}）</span>`
      ),
    ];
    const absentHtml = absentChips.length
      ? `<div class="absent-strip"><span class="absent-lbl">伤停/轮休剔除（阵型图已自动由近月替补顶位）：</span>${absentChips.join(" ")}</div>`
      : "";

    // 4 Tactical Matchup Cards
    const matchupsHtml = (tp.matchups || [])
      .map((m) => {
        const active = m.id === state.tacticalMatchupId;
        const verdictStyle =
          m.edge === "HOME"
            ? `background:${escHtml(hColor)};color:#fff;`
            : m.edge === "AWAY"
            ? `background:${escHtml(aColor)};color:#fff;`
            : `background:var(--surface-tint);color:var(--ink-2);`;
        return `
          <button type="button" class="matchup-card ${active ? "active" : ""}" onclick="pickTacticalMatchup('${escHtml(m.id)}')">
            <div class="matchup-head">
              <div>
                <div class="matchup-title">${escHtml(m.title)}</div>
                <div class="matchup-sub">${escHtml(m.subtitle)}</div>
              </div>
              <span class="matchup-verdict" style="${verdictStyle}">${escHtml(m.verdict)}</span>
            </div>
            <div class="matchup-versus">
              <div class="mv-side home">
                <div class="mv-side-inner">
                  ${playerAvatarHtml(m.home_photo, m.home_jersey, m.home_name, hColor, 42, true)}
                  <div class="mv-text">
                    <div class="mv-name"><span>${escHtml(m.home_name)}</span></div>
                    <div class="mv-pos">${escHtml(m.home_pos)}</div>
                    <div class="mv-stat num">${escHtml(m.home_stat)}</div>
                  </div>
                </div>
              </div>
              <div class="mv-vs">VS</div>
              <div class="mv-side away">
                <div class="mv-side-inner">
                  ${playerAvatarHtml(m.away_photo, m.away_jersey, m.away_name, aColor, 42, true)}
                  <div class="mv-text">
                    <div class="mv-name"><span>${escHtml(m.away_name)}</span></div>
                    <div class="mv-pos">${escHtml(m.away_pos)}</div>
                    <div class="mv-stat num">${escHtml(m.away_stat)}</div>
                  </div>
                </div>
              </div>
            </div>
          </button>
        `;
      })
      .join("");

    // Core Player 6-Axis Radar + Raw Stats Comparison
    const axes = tp.radar_axes || [];
    const radarSvg = selHome && selAway ? buildPlayerRadarSvg(axes, selHome, selAway, hColor, aColor) : "";

    const homeOpts = hStarters
      .map(
        (p) =>
          `<option value="${escHtml(p.id)}" ${selHome && p.id === selHome.id ? "selected" : ""}>#${escHtml(p.jersey)} ${escHtml(p.name)}（${escHtml(p.pos_zh)}）</option>`
      )
      .join("");
    const awayOpts = aStarters
      .map(
        (p) =>
          `<option value="${escHtml(p.id)}" ${selAway && p.id === selAway.id ? "selected" : ""}>#${escHtml(p.jersey)} ${escHtml(p.name)}（${escHtml(p.pos_zh)}）</option>`
      )
      .join("");

    const axisRowsHtml = axes
      .map((ax) => {
        const hv = selHome ? Number(selHome.radar[ax.key] || 0) : 0;
        const av = selAway ? Number(selAway.radar[ax.key] || 0) : 0;
        const hWin = hv > av + 2;
        const aWin = av > hv + 2;
        return `
          <div class="pr-bar-row">
            <span class="pr-val left num ${hWin ? "win" : ""}" style="color:${hWin ? escHtml(hColor) : "var(--ink-2)"};">${hv}</span>
            <div class="pr-mid">
              <div class="pr-lbl">${escHtml(ax.label)}</div>
              <div class="b2b-track sm">
                <div class="b2b-half left"><div class="b2b-fill left" style="width:${hv}%;background:${escHtml(hColor)};opacity:${aWin ? "0.48" : "0.95"};"></div></div>
                <div class="b2b-axis"></div>
                <div class="b2b-half right"><div class="b2b-fill right" style="width:${av}%;background:${escHtml(aColor)};opacity:${hWin ? "0.48" : "0.95"};"></div></div>
              </div>
            </div>
            <span class="pr-val right num ${aWin ? "win" : ""}" style="color:${aWin ? escHtml(aColor) : "var(--ink-2)"};">${av}</span>
          </div>
        `;
      })
      .join("");

    const fmtRawSummary = (p) => {
      const r = p.recent_30d || {};
      const s = p.season || {};
      const r30Txt =
        r.apps > 0
          ? `近月 ${r.starts}/${p.matches_30d || r.apps} 首发 · ${r.goals}球${r.assists}助 · ${r.shots}射(${r.sot}正) · 造犯规${r.fouls_suffered}`
          : `近月首发 ${p.starts_30d} 场`;
      const seaTxt =
        p.role === "GK"
          ? `本季 ${s.apps}场(${s.starts}首发) · ${s.saves}次扑救`
          : `本季 ${s.apps}场(${s.starts}首发) · ${s.goals}球${s.assists}助 · ${s.shots}射(${s.sot}正)`;
      return { r30Txt, seaTxt };
    };
    const hRaw = selHome ? fmtRawSummary(selHome) : { r30Txt: "-", seaTxt: "-" };
    const aRaw = selAway ? fmtRawSummary(selAway) : { r30Txt: "-", seaTxt: "-" };

    const titleTxt =
      tp.home.is_confirmed && tp.away.is_confirmed
        ? "官方首发阵容、关键对位与核心球员雷达"
        : "近 30 天预测首发阵容、战术对位与核心球员雷达";

    root.innerHTML = `
      <section class="panel tactical-panel">
        <div class="panel-head">
          <div>
            <h2 class="panel-title">${escHtml(titleTxt)}</h2>
            <div class="panel-sub">点击绿茵球场上的任意球员，或点击下方关键对位卡，可实时联动高亮连线并切换球星六维雷达对比</div>
          </div>
          <div class="formation-badges">
            <span class="form-badge"><span class="lean-dot" style="background:${escHtml(hColor)};"></span>${escHtml(shortTeamName(report.home_team))} <b>${escHtml(tp.home.formation)}</b> · ${escHtml(tp.home.basis_label)}</span>
            <span class="form-badge"><span class="lean-dot" style="background:${escHtml(aColor)};"></span>${escHtml(shortTeamName(report.away_team))} <b>${escHtml(tp.away.formation)}</b> · ${escHtml(tp.away.basis_label)}</span>
          </div>
        </div>

        ${absentHtml}

        <div class="pitch-wrap">${pitchSvg}</div>

        <div class="tactical-subhead">
          <h3>关键战术对位（点击卡片联动球场连线与雷达对比）</h3>
          <button type="button" class="link-btn" onclick="resetTacticalStars()">切回双方头牌核心对比</button>
        </div>
        <div class="matchups-grid">${matchupsHtml}</div>

        <div class="player-radar-box">
          <div class="pr-header">
            <div class="pr-title-group">
              <h3>核心球员六维数据雷达图 PK</h3>
              <span class="panel-sub">六项维度均基于真实赛季 + 近 30 天比赛统计换算（满分 100）</span>
            </div>
            <div class="pr-pickers">
              <div class="pr-select-wrap" style="--pick-col:${escHtml(hColor)};">
                <span class="lean-dot" style="background:${escHtml(hColor)};"></span>
                <select aria-label="选择主队球员" onchange="selectTacticalPlayer('home', this.value)">${homeOpts}</select>
              </div>
              <span class="pr-vs-txt">VS</span>
              <div class="pr-select-wrap" style="--pick-col:${escHtml(aColor)};">
                <span class="lean-dot" style="background:${escHtml(aColor)};"></span>
                <select aria-label="选择客队球员" onchange="selectTacticalPlayer('away', this.value)">${awayOpts}</select>
              </div>
            </div>
          </div>

          <div class="pr-faceoff">
            <div class="pr-fo-side">
              ${playerAvatarHtml(selHome.photo, selHome.jersey, selHome.name, hColor, 56, true)}
              <div style="min-width:0;">
                <div class="pr-fo-name">${escHtml(selHome.name)}</div>
                <div class="pr-fo-meta">${escHtml(report.home_team)} · ${escHtml(selHome.pos_zh)} · 近月首发 ${selHome.starts_30d}/${selHome.matches_30d || "-"}</div>
              </div>
            </div>
            <span class="mv-vs">PK</span>
            <div class="pr-fo-side away">
              ${playerAvatarHtml(selAway.photo, selAway.jersey, selAway.name, aColor, 56, true)}
              <div style="min-width:0;">
                <div class="pr-fo-name">${escHtml(selAway.name)}</div>
                <div class="pr-fo-meta">${escHtml(report.away_team)} · ${escHtml(selAway.pos_zh)} · 近月首发 ${selAway.starts_30d}/${selAway.matches_30d || "-"}</div>
              </div>
            </div>
          </div>

          <div class="pr-grid">
            <div class="radar-wrap">${radarSvg}</div>
            <div class="pr-metrics-col">
              ${axisRowsHtml}
              <div class="pr-raw-grid">
                <div class="pr-raw-card" style="border-left-color:${escHtml(hColor)};">
                  <div class="pr-raw-name">#${escHtml(selHome.jersey)} ${escHtml(selHome.name)} · ${escHtml(selHome.pos_zh)}</div>
                  <div class="pr-raw-line num">${escHtml(hRaw.r30Txt)}</div>
                  <div class="pr-raw-line num">${escHtml(hRaw.seaTxt)}</div>
                </div>
                <div class="pr-raw-card" style="border-left-color:${escHtml(aColor)};">
                  <div class="pr-raw-name">#${escHtml(selAway.jersey)} ${escHtml(selAway.name)} · ${escHtml(selAway.pos_zh)}</div>
                  <div class="pr-raw-line num">${escHtml(aRaw.r30Txt)}</div>
                  <div class="pr-raw-line num">${escHtml(aRaw.seaTxt)}</div>
                </div>
              </div>
            </div>
          </div>
        </div>
      </section>
    `;
  }

  // -------------------------------------------------------------------------
  // History, Performance & Pre-Match Timeline Drawer
  // -------------------------------------------------------------------------
  async function loadHistoryAndCalibration() {
    try {
      const [mRes, cRes] = await Promise.all([
        fetch("/api/v1/matches?limit=50"),
        fetch("/api/v1/analytics/calibration?last_n=100"),
      ]);
      const mData = await mRes.json();
      const cData = await cRes.json();

      const hasSamples = (cData.sample_count || 0) > 0;
      const accScore =
        hasSamples && cData.avg_brier_score !== null && cData.avg_brier_score !== undefined
          ? Math.max(0, Math.min(100, (1 - Number(cData.avg_brier_score) / 2) * 100)).toFixed(1) + " 分"
          : "-";

      const hasBss = cData.avg_brier_skill_score !== null && cData.avg_brier_skill_score !== undefined;
      const bssVal = hasBss ? Number(cData.avg_brier_skill_score) * 100 : 0;
      const bssDisplay = hasBss ? `${bssVal >= 0 ? "领先 +" : "落后 "}${bssVal.toFixed(1)}%` : "-";

      document.getElementById("cal-kpis").innerHTML = `
        <div class="kpi-tile"><div class="k-lbl">已完赛复盘</div><div class="k-val num">${cData.sample_count ?? 0} 场</div></div>
        <div class="kpi-tile"><div class="k-lbl">胜平负首选命中率</div><div class="k-val num">${cData.top1_accuracy !== null && cData.top1_accuracy !== undefined ? (cData.top1_accuracy * 100).toFixed(1) + "%" : "-"}</div></div>
        <div class="kpi-tile" title="衡量赛前胜平负把握度与实际赛果的贴合程度，满分 100 分，越高越准"><div class="k-lbl">概率准确度（越高越准）</div><div class="k-val num">${accScore}</div></div>
        <div class="kpi-tile" title="对比赛前机构盘口隐含胜率的整体准确度优势"><div class="k-lbl">对比机构盘口</div><div class="k-val num" style="color:${hasBss ? (bssVal >= 0 ? "var(--good)" : "var(--bad)") : "var(--ink)"};">${bssDisplay}</div></div>
      `;

      const sb = cData.factor_scoreboard || {};
      const entries = Object.entries(sb);
      const maxAbs = Math.max(0.005, ...entries.map(([, v]) => Math.abs(v)));
      document.getElementById("factor-scoreboard").innerHTML = hasSamples && entries.length
        ? `<div class="panel-sub" style="margin-bottom:10px;">五大看点复盘贡献榜（绿色向右 = 拉近真实赛果记功，红色向左 = 判断偏了记过）：</div>
          <div class="lofo-list">${entries
            .map(([k, v]) => {
              const pos = v >= 0;
              const pct = Math.min(100, (Math.abs(v) / maxAbs) * 100);
              const pts = (v * 100).toFixed(2);
              const tag = v > 0.0005 ? `加分 +${pts}` : v < -0.0005 ? `偏差 ${pts}` : "基本持平";
              const col = v > 0.0005 ? "var(--good)" : v < -0.0005 ? "var(--bad)" : "var(--muted)";
              return `<div class="lofo-row">
                <span class="lofo-label">${escHtml(dimName(k))}</span>
                <div class="div-track">
                  <div class="div-half left">${!pos && v < -0.0001 ? `<div class="div-fill-neg" style="width:${pct}%;"></div>` : ""}</div>
                  <div class="div-axis"></div>
                  <div class="div-half right">${pos && v > 0.0001 ? `<div class="div-fill-pos" style="width:${pct}%;"></div>` : ""}</div>
                </div>
                <span class="lofo-val num" style="color:${col};">${escHtml(tag)}</span>
              </div>`;
            })
            .join("")}</div>`
        : `<div class="panel-sub">完成首场完赛复盘后，这里会自动展示五大看点各自对预测准度的实际贡献。</div>`;

      const tbody = document.getElementById("history-tbody");
      const matches = mData.matches || [];
      if (!matches.length) {
        tbody.innerHTML = `<tr><td colspan="8" style="text-align:center;color:var(--muted);padding:24px;">还没有历史记录，先去「赛前前瞻」页点一场比赛试试吧。</td></tr>`;
        return;
      }

      tbody.innerHTML = matches
        .map((m) => {
          const uid = escHtml(m.match_uid);
          const resCell = m.outcome_90m
            ? `<span class="chip good">完赛</span> <strong class="num">${m.home_goals_90m} - ${m.away_goals_90m}</strong> · ${escHtml(outcomeLabel(m.outcome_90m))}`
            : `<span style="display:inline-flex;align-items:center;gap:4px;">
                <input id="hg_${uid}" class="score-input num" type="number" min="0" max="15" placeholder="主" aria-label="主队90分钟进球"/>
                <span>-</span>
                <input id="ag_${uid}" class="score-input num" type="number" min="0" max="15" placeholder="客" aria-label="客队90分钟进球"/>
                <button class="btn-secondary" style="padding:4px 10px;font-size:12px;" onclick="submitReview('${uid}')">录入</button>
              </span>`;

          let perfCell = "-";
          if (m.outcome_90m) {
            const pMap = { H: Number(m.prob_home || 0), D: Number(m.prob_draw || 0), A: Number(m.prob_away || 0) };
            const topPick = Object.keys(pMap).reduce((a, b) => (pMap[a] >= pMap[b] ? a : b));
            const hitChip = topPick === m.outcome_90m
              ? `<span class="chip good">猜中方向</span>`
              : `<span class="chip">未中首选</span>`;
            const vsMkt =
              m.brier_skill_score !== null && m.brier_skill_score !== undefined
                ? ` <span class="num" style="font-size:11.5px;color:${m.brier_skill_score >= 0 ? "var(--good)" : "var(--bad)"};">${m.brier_skill_score >= 0 ? "优盘 +" : "弱盘 "}${(m.brier_skill_score * 100).toFixed(1)}%</span>`
                : "";
            perfCell = `${hitChip}${vsMkt}`;
          }

          const uviNum = Number(m.uvi_score || 0);
          const uviStyle = uviNum >= 51 ? "color:var(--warn);font-weight:700;" : "color:var(--ink-2);";

          return `
            <tr>
              <td class="num">${escHtml(m.kickoff_date)}</td>
              <td>
                <div class="hist-match-cell">
                  ${crestHtml(m.home_logo, m.home_abbr, "#144A32", 18)}
                  <span>${escHtml(m.home_team_name)}</span>
                  <span style="color:var(--muted);font-weight:400;">vs</span>
                  ${crestHtml(m.away_logo, m.away_abbr, "#1F436E", 18)}
                  <span>${escHtml(m.away_team_name)}</span>
                </div>
              </td>
              <td>${escHtml(m.competition_name)}</td>
              <td class="num">${fmtPct(m.prob_home)} / ${fmtPct(m.prob_draw)} / ${fmtPct(m.prob_away)}</td>
              <td class="num" style="${uviStyle}">${uviNum} 分</td>
              <td>${resCell}</td>
              <td>${perfCell}</td>
              <td><button class="btn-secondary" style="padding:4px 10px;font-size:12px;" onclick="openSnapshots('${uid}', '${escHtml(m.home_team_name)} vs ${escHtml(m.away_team_name)}')">赛前变化 (${m.snapshot_count})</button></td>
            </tr>
          `;
        })
        .join("");
    } catch (e) {
      showToast("历史复盘加载失败：" + e.message, "error");
    }
  }

  window.openSnapshots = async function openSnapshots(matchUid, title) {
    const modal = document.getElementById("snapshot-modal");
    const body = document.getElementById("snapshot-modal-body");
    document.getElementById("snapshot-modal-title").textContent = `${title} · 赛前走势记录`;
    body.innerHTML = `<div class="panel-sub">正在读取赛前走势记录...</div>`;
    modal.classList.remove("hidden");
    try {
      const res = await fetch(`/api/v1/matches/${encodeURIComponent(matchUid)}/snapshots`);
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "未找到记录");
      const snaps = data.snapshots || [];
      body.innerHTML = snaps
        .map((s, idx) => {
          const fm = s.probabilities_90m.final_model;
          const gs = s.goals_and_scorelines;
          const uvi = s.volatility_alert;
          return `
            <div class="snap-card">
              <div class="snap-top">
                <span><strong>第 ${idx + 1} 次 · ${escHtml(stageLabel(s.stage))}</strong> <span class="chip">${escHtml(anchorLabel(s.anchor_source))}</span></span>
                <span class="num" style="color:var(--muted);">${escHtml(String(s.created_at_utc || "").slice(0, 19).replace("T", " "))}</span>
              </div>
              <div class="num" style="font-size:13px;margin-bottom:4px;">
                胜平负预测：<strong>${fmtPct(fm.home)} / ${fmtPct(fm.draw)} / ${fmtPct(fm.away)}</strong> ·
                预计进球 <strong>${gs.lambda_home.toFixed(2)} : ${gs.lambda_away.toFixed(2)}</strong> ·
                爆冷指数 <strong>${uvi.uvi_score}（${escHtml(uviLevelLabel(uvi.level))}）</strong>
              </div>
              <div style="font-size:12px;color:var(--ink-2);">${escHtml(humanizeText(s.narrative_summary))}</div>
            </div>
          `;
        })
        .join("");
    } catch (e) {
      body.innerHTML = `<div class="panel-sub" style="color:var(--bad);">读取失败：${escHtml(e.message)}</div>`;
    }
  };

  window.syncFinishedResults = async function syncFinishedResults(silent = false) {
    const btn = document.getElementById("sync-results-btn");
    const st = document.getElementById("sync-status");
    if (btn) btn.disabled = true;
    if (st) st.textContent = "正在同步已完赛场次比分...";
    try {
      const res = await fetch("/api/v1/matches/sync-results", { method: "POST" });
      const data = await res.json();
      if (st) {
        st.textContent =
          data.synced > 0
            ? `已自动同步 ${data.synced} 场完赛比分并完成复盘（共检查 ${data.checked} 场）`
            : `已检查 ${data.checked} 场未完赛记录，暂无新结束的比赛`;
      }
      if (data.synced > 0) showToast(`已自动同步 ${data.synced} 场完赛比分并入库复盘`);
      if (!silent || (data.synced > 0 && state.page === "history")) {
        await loadHistoryAndCalibration();
      }
    } catch {
      if (st) st.textContent = "同步失败（请稍后重试）";
      if (!silent) showToast("同步完赛比分失败", "error");
    } finally {
      if (btn) btn.disabled = false;
    }
  };

  window.submitReview = async function submitReview(matchUid) {
    const hgEl = document.getElementById("hg_" + matchUid);
    const agEl = document.getElementById("ag_" + matchUid);
    const hg = parseInt(hgEl ? hgEl.value : "", 10);
    const ag = parseInt(agEl ? agEl.value : "", 10);
    if (Number.isNaN(hg) || Number.isNaN(ag)) {
      showToast("请输入 90 分钟主客队进球数", "warn");
      return;
    }
    try {
      const res = await fetch(`/api/v1/matches/${encodeURIComponent(matchUid)}/review`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ home_goals_90m: hg, away_goals_90m: ag }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "比分录入失败");
      showToast(`已记录 ${hg}-${ag} 并更新历史准度统计`);
      await loadHistoryAndCalibration();
    } catch (e) {
      showToast("录入失败：" + e.message, "error");
    }
  };

  // -------------------------------------------------------------------------
  // Init
  // -------------------------------------------------------------------------
  let lastMobilePitch = typeof window !== "undefined" ? window.innerWidth < 680 : false;
  window.addEventListener("resize", () => {
    updateTickerScrollButtons();
    const nowMobile = window.innerWidth < 680;
    if (nowMobile !== lastMobilePitch) {
      lastMobilePitch = nowMobile;
      if (state.subTab === "overview" && state.lastReport) renderTacticalPreviewSection();
    }
  });

  const fixtureScrollerEl = document.getElementById("fixture-scroller");
  if (fixtureScrollerEl) {
    fixtureScrollerEl.addEventListener("scroll", updateTickerScrollButtons, { passive: true });
    fixtureScrollerEl.addEventListener(
      "wheel",
      (ev) => {
        if (Math.abs(ev.deltaY) > Math.abs(ev.deltaX) && fixtureScrollerEl.scrollWidth > fixtureScrollerEl.clientWidth) {
          ev.preventDefault();
          fixtureScrollerEl.scrollLeft += ev.deltaY;
        }
      },
      { passive: false }
    );
  }

  const dateInput = document.getElementById("kickoff_date");
  if (dateInput) dateInput.value = new Date().toISOString().slice(0, 10);
  window.loadUpcoming("EPL");
  // Quietly auto-sync any previously predicted past matches after initial fixtures load
  setTimeout(() => {
    if (!state.autoSyncedOnce) {
      state.autoSyncedOnce = true;
      window.syncFinishedResults(true);
    }
  }, 1800);
})();
