/* Football Match Prediction System — Interactive Frontend Controller */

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
  };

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
      return `<span class="team-sub" style="opacity:.7;">暂无近 5 场战绩缓存</span>`;
    }
    return (
      `<div class="form-dots" aria-label="近5场战绩">` +
      items
        .map((m) => {
          const tip = `${m.date} ${m.is_home ? "主" : "客"} ${m.score} vs ${m.opponent}`;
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
      scroller.innerHTML = `<div class="fixture-empty">该联赛未来 7 天暂无待开赛场次，可切换其他联赛、点击刷新或打开「自定义对阵」</div>`;
      return;
    }

    scroller.innerHTML = list
      .slice(0, 18)
      .map((fx, idx) => {
        const isActive = idx === state.selectedFixtureIdx;
        const accent = fx.home_color || "#144A32";
        const timeStr = formatKickoffShort(fx.kickoff_utc, fx.kickoff_date);
        const tag = fx.derby_tier > 0
          ? `<span class="fx-tag-derby">T${fx.derby_tier} 德比</span>`
          : fx.has_live_odds
          ? `<span class="fx-tag-odds">实时赔率</span>`
          : `<span>${escHtml(fx.league_code)}</span>`;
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
      if (hint) hint.textContent = `已加载 ${list.length} 场实时赛程${labelSuffix}，点击顶部任意场次即可出报告`;
    }
  }

  window.loadUpcoming = async function loadUpcoming(league, btnEl, forceRefresh = false) {
    state.league = league;
    state.selectedFixtureIdx = -1;
    if (btnEl) {
      document.querySelectorAll(".lg-btn").forEach((b) => b.classList.remove("active"));
      btnEl.classList.add("active");
    }

    const cached = !forceRefresh ? state.upcomingCache[league] : null;
    if (cached && Date.now() - cached.ts < 10 * 60 * 1000) {
      renderUpcomingList(cached.list, " · 内存秒开");
      return;
    }

    const scroller = document.getElementById("fixture-scroller");
    if (scroller) scroller.innerHTML = `<div class="fixture-empty">正在拉取未来 7 天真实赛程...</div>`;

    const t0 = performance.now();
    try {
      const res = await fetch(`/api/v1/upcoming?league=${encodeURIComponent(league)}&refresh=${forceRefresh ? "true" : "false"}`);
      const data = await res.json();
      const list = data.fixtures || [];
      if (list.length) {
        state.upcomingCache[league] = { list, ts: Date.now() };
      }
      const sec = ((performance.now() - t0) / 1000).toFixed(2);
      renderUpcomingList(list, ` · ${sec}s`);
    } catch {
      if (scroller) {
        scroller.innerHTML = `<div class="fixture-empty">赛程拉取暂时受限，可点击刷新重试或运行下方离线标杆演示</div>`;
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
    document.getElementById("competition_hint").value = fx.league_code;
    // Clear manual odds when picking a real upcoming fixture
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
      btn.textContent = flag ? "正在计算..." : "开始实时预测";
    }
    document.querySelectorAll(".fx-card").forEach((el) => {
      el.disabled = flag;
    });
    const skel = document.getElementById("loading-skeleton");
    const skelText = document.getElementById("loading-skeleton-text");
    if (skel) skel.classList.toggle("hidden", !flag);
    if (skelText && label) skelText.textContent = label;
    if (flag) {
      const welcome = document.getElementById("welcome-state");
      if (welcome) welcome.classList.add("hidden");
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
    setLoading(true, `正在并行拉取 ${home} vs ${away} 战力、盘口、伤停与实时舆情...`);
    try {
      const res = await fetch("/api/v1/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "预测请求失败");
      if (seq === state.seq) {
        state.lastReport = data.report;
        state.lastDiff = data.diff;
        state.lastMeta = data.match_meta || {};
        state.lastElapsedSec = ((performance.now() - t0) / 1000).toFixed(2);
        renderPredictionStage();
      }
    } catch (err) {
      if (seq === state.seq) showToast("预测出错：" + err.message, "error");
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
    setLoading(true, "正在加载离线标杆场景并运行 Dixon-Coles 混合引擎...");
    try {
      const res = await fetch("/api/v1/demo", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ scenario }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "演示加载失败");
      if (seq === state.seq) {
        state.lastReport = data.report;
        state.lastDiff = data.diff;
        state.lastMeta = data.match_meta || {};
        state.lastElapsedSec = ((performance.now() - t0) / 1000).toFixed(2);
        renderPredictionStage();
      }
    } catch (err) {
      if (seq === state.seq) showToast("演示加载出错：" + err.message, "error");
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

    // 1. Snapshot Diff Banner
    const diffBox = document.getElementById("diff-box");
    if (diff) {
      const ps = diff.probability_shift || {};
      const drivers = (diff.top_change_drivers || [])
        .map((d) => `<li><strong>[${escHtml(d.dimension)}]</strong> ${escHtml(d.summary)}</li>`)
        .join("");
      diffBox.innerHTML = `
        <div class="diff-head">
          <span class="diff-pill">临场快照 Diff</span>
          <strong>${escHtml(diff.from_snapshot.stage)} → ${escHtml(diff.to_snapshot.stage)}</strong>
          <span class="num">主胜 <b>${fmtDeltaPct(ps.home)}</b> · 平局 <b>${fmtDeltaPct(ps.draw)}</b> · 客胜 <b>${fmtDeltaPct(ps.away)}</b> · UVI <b>${diff.uvi_shift >= 0 ? "+" : ""}${diff.uvi_shift}</b></span>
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

    const topScore = (gs.top_scorelines && gs.top_scorelines[0]) ? gs.top_scorelines[0].score : "-";
    const odds = meta.odds || {};
    const oddsText = odds.available && odds.home_win && odds.draw && odds.away_win
      ? `${Number(odds.home_win).toFixed(2)} / ${Number(odds.draw).toFixed(2)} / ${Number(odds.away_win).toFixed(2)}`
      : "无盘口 · 纯基本面";

    const matchBadge = meta.derby_name
      ? `${meta.derby_name} (T${meta.derby_tier || 1})`
      : report.stage === "LINEUP_CONFIRMED"
      ? "官宣首发"
      : "赛前初评";

    const kickoffShort = formatKickoffShort(meta.kickoff_utc, report.kickoff_date);
    const homeRestTxt = meta.home_rest_days != null ? ` · 休整 ${meta.home_rest_days} 天` : "";
    const awayRestTxt = meta.away_rest_days != null ? ` · 休整 ${meta.away_rest_days} 天` : "";

    // Perimeter LED Hoarding Items
    const hoardingParts = [
      { txt: matchBadge, accent: true },
      { txt: meta.venue || report.competition_name, accent: false },
      { txt: `期望进球 λ ${gs.lambda_home.toFixed(2)} : ${gs.lambda_away.toFixed(2)}`, accent: false },
      { txt: `市场欧赔 ${oddsText}`, accent: false },
      { txt: `大 2.5 球 ${fmtPct(gs.over_2_5_prob)} · 双方进球 ${fmtPct(gs.btts_prob)}`, accent: false },
      { txt: `数据完备度 ${comp.grade} 级 (${comp.score}分)`, accent: false },
      { txt: `UVI ${uvi.uvi_score}/100 (${uvi.level}) · ${uvi.headline}`, accent: true },
    ];
    const hoardingUnit = hoardingParts
      .map(
        (it) =>
          `<span class="hoarding-item led-font ${it.accent ? "accent" : ""}"><span>${escHtml(it.txt)}</span><span class="hoarding-sep">//</span></span>`
      )
      .join("");

    // Formula vs ML Dual-Mode Comparison HTML
    const mc = report.model_comparison;
    let mcHtml = "";
    if (mc) {
      const fp = mc.formula_probs;
      const mp = mc.ml_probs;
      const isMlPrimary = mc.active_mode === "ML_FUSION_PRIMARY";
      mcHtml = `
        <div class="mc-box">
          <div class="mc-head">
            <span class="mc-title">双引擎对比（Dixon-Coles 物理公式 vs 本地机器学习模型）</span>
            <span class="mc-badge ${isMlPrimary ? "" : "formula"}">${
              isMlPrimary ? "当前主引擎：ML 融合升级（无赔率自动启用）" : "当前主引擎：Dixon-Coles 公式（含赔率盲测第一）"
            }</span>
          </div>
          <div class="mc-grid">
            <div>
              <div class="mc-row-head">
                <span>Dixon-Coles 混合公式</span>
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
                <span>${escHtml(mc.ml_model_name || "ML 融合模型")}</span>
                <span class="num">${fmtPct(mp.home)} / ${fmtPct(mp.draw)} / ${fmtPct(mp.away)}</span>
              </div>
              <div class="mc-bar">
                <div style="width:${mp.home * 100}%;background:${escHtml(hColor)};"></div>
                <div style="width:${mp.draw * 100}%;background:#c5d5cb;"></div>
                <div style="width:${mp.away * 100}%;background:${escHtml(aColor)};"></div>
              </div>
            </div>
          </div>
          ${mc.consensus_note ? `<div class="mc-note">${escHtml(mc.consensus_note)}</div>` : ""}
        </div>
      `;
    }

    const warnsHtml = (comp.warnings && comp.warnings.length)
      ? `<ul class="warn-list">${comp.warnings.map((w) => `<li>${escHtml(w)}</li>`).join("")}</ul>`
      : "";

    const riskTagsInline = (uvi.risk_tags || []).slice(0, 4).map((t) => `<span class="chip warn">${escHtml(t)}</span>`).join(" ");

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
            <div class="stadium-uvi" title="${escHtml(uvi.headline)}">
              ${uviCardIcon(uvi.level)}
              <span class="num">UVI ${uvi.uvi_score} · ${escHtml(uvi.level)}</span>
            </div>
          </div>

          <div class="stadium-grid">
            <div class="team-side home">
              <div class="team-ident">
                <div class="team-text">
                  <div class="team-en led-font">${escHtml(meta.home_en || "")}</div>
                  <div class="team-name">${escHtml(report.home_team)}</div>
                  <div class="team-sub num">Elo ${meta.home_elo ?? "-"}${escHtml(homeRestTxt)}</div>
                </div>
                <div class="crest-medallion">${crestHtml(meta.home_logo, meta.home_abbr, hColor, 48)}</div>
              </div>
              ${formDotsHtml(meta.home_recent_form)}
            </div>

            <div class="led-window" aria-label="模型预期进球比分牌">
              <div class="led-caption led-font">预期进球 xG (λ)</div>
              <div class="led-score-row led-font">
                <span class="led-xg-val" style="border-bottom-color:${escHtml(hColor)};" title="${escHtml(report.home_team)} 期望进球">${gs.lambda_home.toFixed(2)}</span>
                <span class="colon">:</span>
                <span class="led-xg-val" style="border-bottom-color:${escHtml(aColor)};" title="${escHtml(report.away_team)} 期望进球">${gs.lambda_away.toFixed(2)}</span>
              </div>
              <div class="led-foot led-font">
                <span>${escHtml(kickoffShort)}</span>
                <span style="opacity:.45;margin:0 5px;">·</span>
                <span>最热 <b class="amber">${escHtml(topScore)}</b></span>
              </div>
            </div>

            <div class="team-side away">
              <div class="team-ident">
                <div class="crest-medallion">${crestHtml(meta.away_logo, meta.away_abbr, aColor, 48)}</div>
                <div class="team-text">
                  <div class="team-en led-font">${escHtml(meta.away_en || "")}</div>
                  <div class="team-name">${escHtml(report.away_team)}</div>
                  <div class="team-sub num">Elo ${meta.away_elo ?? "-"}${escHtml(awayRestTxt)}</div>
                </div>
              </div>
              ${formDotsHtml(meta.away_recent_form)}
            </div>
          </div>
        </div>

        <div class="led-hoarding" aria-label="赛场 LED 实时信息条">
          <div class="hoarding-track">${hoardingUnit}${hoardingUnit}</div>
        </div>
        <div class="mowed-turf" aria-hidden="true"></div>

        <div class="hero-verdict">
          <div class="prob-row">
            <div class="prob-col">
              <div class="prob-lbl">${escHtml(report.home_team)} 胜</div>
              <div class="prob-val num" style="color:${escHtml(hColor)};">${fmtPct(fm.home)}</div>
              <div class="prob-delta num ${(dlt.home || 0) >= 0 ? "pos" : "neg"}">较锚点 ${fmtDeltaPct(dlt.home)}</div>
            </div>
            <div class="prob-col center">
              <div class="prob-lbl">90 分钟平局</div>
              <div class="prob-val num" style="color:#4a6154;">${fmtPct(fm.draw)}</div>
              <div class="prob-delta num ${(dlt.draw || 0) >= 0 ? "pos" : "neg"}">较锚点 ${fmtDeltaPct(dlt.draw)}</div>
            </div>
            <div class="prob-col right">
              <div class="prob-lbl">${escHtml(report.away_team)} 胜</div>
              <div class="prob-val num" style="color:${escHtml(aColor)};">${fmtPct(fm.away)}</div>
              <div class="prob-delta num ${(dlt.away || 0) >= 0 ? "pos" : "neg"}">较锚点 ${fmtDeltaPct(dlt.away)}</div>
            </div>
          </div>

          <div class="bar-group">
            <div class="bar-main" aria-label="模型最终胜平负概率条">
              <div style="width:${fm.home * 100}%;background:${escHtml(hColor)};"></div>
              <div style="width:${fm.draw * 100}%;background:#c6d7cd;"></div>
              <div style="width:${fm.away * 100}%;background:${escHtml(aColor)};"></div>
            </div>
            ${
              mkt
                ? `<div class="bar-ref-wrap">
                    <div class="bar-ref" aria-label="市场先验概率条">
                      <div style="width:${mkt.home * 100}%;background:${escHtml(hColor)};"></div>
                      <div style="width:${mkt.draw * 100}%;background:#c6d7cd;"></div>
                      <div style="width:${mkt.away * 100}%;background:${escHtml(aColor)};"></div>
                    </div>
                    <span class="bar-ref-label num">去水市场先验 ${fmtPct(mkt.home)} / ${fmtPct(mkt.draw)} / ${fmtPct(mkt.away)}</span>
                  </div>`
                : ""
            }
          </div>

          ${mcHtml}

          <div class="narrative-box">
            <div style="margin-bottom:${riskTagsInline ? "8px" : "0"};">${escHtml(report.narrative_summary)}</div>
            ${riskTagsInline ? `<div style="display:flex;flex-wrap:wrap;gap:6px;">${riskTagsInline}</div>` : ""}
          </div>
          ${warnsHtml}
        </div>
      </section>
    `;

    // Update elapsed & completeness meta next to sub-tabs
    const elapsedEl = document.getElementById("predict-elapsed");
    if (elapsedEl) {
      elapsedEl.textContent = `耗时 ${state.lastElapsedSec || "-"}s · 锚点 ${report.anchor_source} · 数据 ${comp.grade}级 (${comp.score}分)`;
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
          const net = Number(d.delta_log_lambda_home || 0) - Number(d.delta_log_lambda_away || 0);
          const pct = Math.min(100, Math.abs(net) * 480);
          const cls = net > 0.002 ? "pos" : net < -0.002 ? "neg" : "zero";
          const deltaTxt =
            d.derby_compression_kappa && d.derby_compression_kappa < 1
              ? `κ=${Number(d.derby_compression_kappa).toFixed(2)}`
              : `${net >= 0 ? "+" : ""}${net.toFixed(3)}`;

          const extraChips = [];
          if (d.volatility_boost > 0) extraChips.push(`<span class="chip warn">波动 +${d.volatility_boost}</span>`);
          const dm = d.detail_metrics || {};
          if (dm.home_shock_type && dm.home_shock_type !== "NONE") {
            extraChips.push(`<span class="chip ${dm.home_shock_type === "BOUNCE_BACK_RALLY" ? "good" : "bad"}">主 ${escHtml(dm.home_shock_type)}</span>`);
          }
          if (dm.away_shock_type && dm.away_shock_type !== "NONE") {
            extraChips.push(`<span class="chip ${dm.away_shock_type === "BOUNCE_BACK_RALLY" ? "good" : "bad"}">客 ${escHtml(dm.away_shock_type)}</span>`);
          }

          const citedHtml =
            d.cited_events && d.cited_events.length
              ? `<ul class="cited-list">${d.cited_events
                  .map((ev) => {
                    const srcs = (ev.sources || [])
                      .map((s) => `<a href="${escHtml(s.url)}" target="_blank" rel="noopener">[Tier ${escHtml(s.source_tier)} · ${escHtml(s.source_name)}]</a>`)
                      .join(" ");
                    return `<li><strong>[${escHtml(ev.event_category)}]</strong> ${escHtml(ev.summary)} ${srcs}</li>`;
                  })
                  .join("")}</ul>`
              : "";

          return `
            <div class="dim-row">
              <div class="dim-top">
                <div class="dim-name-wrap">
                  <span class="dim-name">${escHtml(d.dimension)} · ${escHtml(d.label)}</span>
                  ${extraChips.join("")}
                </div>
                <span class="dim-delta led-font ${cls}">${escHtml(deltaTxt)}</span>
              </div>
              <div class="diverging-row">
                <div class="div-track" title="主客净残差 ΔlnλH - ΔlnλA = ${net.toFixed(3)}">
                  <div class="div-half left">${net < -0.002 ? `<div class="div-fill-neg" style="width:${pct}%;"></div>` : ""}</div>
                  <div class="div-axis"></div>
                  <div class="div-half right">${net > 0.002 ? `<div class="div-fill-pos" style="width:${pct}%;"></div>` : ""}</div>
                </div>
                <span class="dim-scores num">主 ${d.home_display_score} / 客 ${d.away_display_score}</span>
              </div>
              <p class="dim-exp">${escHtml(d.explanation)}</p>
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

      const renderPlayers = (arr) => {
        if (!arr || !arr.length) return `<div class="panel-sub">暂无核心球员伤停名单</div>`;
        return arr
          .map(
            (p) => `
            <div class="player-row">
              <span class="player-name" title="${escHtml(p.name)} (${escHtml(p.role_zh)})">${escHtml(p.name)}</span>
              ${availBadgeHtml(p.availability)}
            </div>`
          )
          .join("");
      };

      container.innerHTML = `
        <div class="split-grid">
          <section class="panel">
            <div class="panel-head">
              <h2 class="panel-title">五维边际残差归因（市场锚点 → 最终概率）</h2>
              <span class="panel-sub num">主客净推拉 Δlnλ</span>
            </div>
            ${dimsHtml}
          </section>

          <div>
            <section class="panel">
              <div class="panel-head">
                <h2 class="panel-title">高频比分与大小球倾向</h2>
                <button class="link-btn" onclick="setSubTab('matrix')">查看 0–5 矩阵</button>
              </div>
              <div class="scoreline-list">${topScoreHtml}</div>
              <div class="mini-kpis">
                <div class="mini-kpi"><div class="k-l">大 2.5 球概率</div><div class="k-v num">${fmtPct(gs.over_2_5_prob)}</div></div>
                <div class="mini-kpi"><div class="k-l">双方均进球 (BTTS)</div><div class="k-v num">${fmtPct(gs.btts_prob)}</div></div>
              </div>
            </section>

            <section class="panel">
              <div class="panel-head">
                <h2 class="panel-title">核心球员出勤与历史交锋</h2>
                <span class="panel-sub">${report.stage === "LINEUP_CONFIRMED" ? "官宣首发已同步" : "预计出勤"}</span>
              </div>
              <div class="players-grid">
                <div class="players-col">
                  <div class="players-col-head">${crestHtml(meta.home_logo, meta.home_abbr, hColor, 18)} <span>${escHtml(report.home_team)}</span></div>
                  ${renderPlayers(meta.home_players)}
                </div>
                <div class="players-col away">
                  <div class="players-col-head">${crestHtml(meta.away_logo, meta.away_abbr, aColor, 18)} <span>${escHtml(report.away_team)}</span></div>
                  ${renderPlayers(meta.away_players)}
                </div>
              </div>
              <div class="h2h-foot">${escHtml(meta.h2h_summary || "近 5 年暂无正式交锋缓存")}</div>
            </section>
          </div>
        </div>
      `;
    } else if (state.subTab === "matrix") {
      const mat = gs.matrix_0_to_5 || [];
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
          tbl += `<td class="${isPeak ? "peak" : ""}" style="background:rgba(20,107,69,${alpha.toFixed(2)});" title="${escHtml(report.home_team)} ${r} - ${c} ${escHtml(report.away_team)}: ${(p * 100).toFixed(2)}%">${(p * 100).toFixed(1)}%</td>`;
        }
        tbl += `</tr>`;
      }
      tbl += `</tbody></table>`;

      container.innerHTML = `
        <section class="panel">
          <div class="panel-head">
            <h2 class="panel-title">Dixon-Coles 90 分钟比分热力图（0–5 球）</h2>
            <span class="panel-sub num">λH = ${gs.lambda_home}（先验 ${gs.lambda_home_prior}）· λA = ${gs.lambda_away}（先验 ${gs.lambda_away_prior}）· ρ = ${gs.rho} · 熵平滑 τ = ${gs.temperature_tau}</span>
          </div>
          <div class="heatmap-wrap">${tbl}</div>
        </section>
      `;
    } else if (state.subTab === "radar") {
      const cx = 175, cy = 145, r = 95;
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
        const [lx, ly] = pt(i, 12.2);
        axes += `<line x1="${cx}" y1="${cy}" x2="${x}" y2="${y}" stroke="#d0e1d7" stroke-width="1"/>`;
        axes += `<text x="${lx}" y="${ly}" fill="#334f40" font-size="11.5" text-anchor="middle" dominant-baseline="middle">${escHtml(d.dimension)} ${escHtml(d.label.slice(0, 4))}</text>`;
      });
      const homePts = dims.map((d, i) => pt(i, d.home_display_score).join(",")).join(" ");
      const awayPts = dims.map((d, i) => pt(i, d.away_display_score).join(",")).join(" ");

      const svg = `
        <svg width="350" height="295" viewBox="0 0 350 295" role="img" aria-label="五维对比雷达图">
          ${rings}${axes}
          <polygon points="${homePts}" fill="${escHtml(hColor)}" fill-opacity="0.20" stroke="${escHtml(hColor)}" stroke-width="2.2"/>
          <polygon points="${awayPts}" fill="${escHtml(aColor)}" fill-opacity="0.18" stroke="${escHtml(aColor)}" stroke-width="2.2"/>
          <circle cx="70" cy="280" r="5" fill="${escHtml(hColor)}"/>
          <text x="82" y="284" fill="#0f2318" font-size="12" font-weight="600">${escHtml(report.home_team)}</text>
          <circle cx="195" cy="280" r="5" fill="${escHtml(aColor)}"/>
          <text x="207" y="284" fill="#0f2318" font-size="12" font-weight="600">${escHtml(report.away_team)}</text>
        </svg>
      `;

      const rows = dims
        .map(
          (d) => `
          <div class="radar-table-row">
            <span style="font-weight:600;color:var(--ink);">${escHtml(d.dimension)} · ${escHtml(d.label)}</span>
            <span class="num"><strong style="color:${escHtml(hColor)};">${escHtml(report.home_team)} ${d.home_display_score}</strong> <span style="color:var(--muted);margin:0 4px;">vs</span> <strong style="color:${escHtml(aColor)};">${d.away_display_score} ${escHtml(report.away_team)}</strong></span>
          </div>`
        )
        .join("");

      container.innerHTML = `
        <section class="panel">
          <div class="radar-grid">
            <div class="radar-wrap">${svg}</div>
            <div>
              <h2 class="panel-title" style="margin-bottom:10px;">五维综合能力对比（0–10 分制）</h2>
              ${rows}
            </div>
          </div>
        </section>
      `;
    } else {
      // Tab 4: News & Evidence Verification
      const d5 = dims.find((d) => d.dimension === "D5") || {};
      const events = d5.cited_events || [];
      const scanned = (d5.detail_metrics && d5.detail_metrics.scanned_articles) || [];

      const evHtml = events.length
        ? `<div class="news-list" style="margin-bottom:16px;">${events
            .map((ev) => {
              const srcs = (ev.sources || [])
                .map((s) => `<a href="${escHtml(s.url)}" target="_blank" rel="noopener">[Tier ${escHtml(s.source_tier)} · ${escHtml(s.source_name)}]</a>`)
                .join(" ");
              return `<div class="news-item" style="background:var(--warn-bg);border-color:#ebd6a7;">
                <div>
                  <div class="news-title">[${escHtml(ev.event_category)}] ${escHtml(ev.summary)}</div>
                  <div class="news-meta num">Δlnλ = ${ev.recommended_delta_log_lambda >= 0 ? "+" : ""}${ev.recommended_delta_log_lambda} · 波动 +${ev.volatility_boost} · ${srcs}</div>
                </div>
                <span class="tier-badge">有效催化</span>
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
                  <div class="news-meta">${escHtml(a.source_name)} · 已通过白名单与去重护栏扫描</div>
                </div>
                <span class="tier-badge">Tier ${escHtml(a.source_tier)}</span>
              </div>`
            )
            .join("")}</div>`
        : `<div class="panel-sub">本次未抓取到关联实时新闻原文（可能为离线标杆演示或当前暂无相关报道）。</div>`;

      container.innerHTML = `
        <section class="panel">
          <div class="panel-head">
            <h2 class="panel-title">赛前新闻核验与 D5 舆情溯源</h2>
            <span class="panel-sub">共扫描 ${(d5.detail_metrics && d5.detail_metrics.articles_scanned_count) || scanned.length} 篇报道</span>
          </div>
          ${evHtml}
          ${artHtml}
        </section>
      `;
    }
  }

  // -------------------------------------------------------------------------
  // History, Calibration & Snapshot Drawer
  // -------------------------------------------------------------------------
  async function loadHistoryAndCalibration() {
    try {
      const [mRes, cRes] = await Promise.all([
        fetch("/api/v1/matches?limit=50"),
        fetch("/api/v1/analytics/calibration?last_n=100"),
      ]);
      const mData = await mRes.json();
      const cData = await cRes.json();

      document.getElementById("cal-kpis").innerHTML = `
        <div class="kpi-tile"><div class="k-lbl">已复盘场次</div><div class="k-val num">${cData.sample_count ?? 0}</div></div>
        <div class="kpi-tile"><div class="k-lbl">平均 Brier Score（越低越好）</div><div class="k-val num">${cData.avg_brier_score ?? "-"}</div></div>
        <div class="kpi-tile"><div class="k-lbl">平均 Log-Loss（越低越好）</div><div class="k-val num">${cData.avg_log_loss ?? "-"}</div></div>
        <div class="kpi-tile"><div class="k-lbl">相对市场 BSS（>0 即跑赢）</div><div class="k-val num" style="color:${(cData.avg_brier_skill_score ?? 0) >= 0 ? "var(--good)" : "var(--bad)"};">${cData.avg_brier_skill_score !== null && cData.avg_brier_skill_score !== undefined ? (cData.avg_brier_skill_score * 100).toFixed(2) + "%" : "-"}</div></div>
        <div class="kpi-tile"><div class="k-lbl">首选命中率</div><div class="k-val num">${cData.top1_accuracy !== null && cData.top1_accuracy !== undefined ? (cData.top1_accuracy * 100).toFixed(1) + "%" : "-"}</div></div>
      `;

      const sb = cData.factor_scoreboard || {};
      const entries = Object.entries(sb);
      const maxAbs = Math.max(0.005, ...entries.map(([, v]) => Math.abs(v)));
      document.getElementById("factor-scoreboard").innerHTML = entries.length
        ? `<div class="panel-sub" style="margin-bottom:10px;">五维留一法平均净贡献（正数=拉近真实赛果记功，负数=误导记过）：</div>
          <div class="lofo-list">${entries
            .map(([k, v]) => {
              const pos = v >= 0;
              const pct = Math.min(100, (Math.abs(v) / maxAbs) * 100);
              return `<div class="lofo-row">
                <span class="lofo-label">${escHtml(k)}</span>
                <div class="div-track">
                  <div class="div-half left">${!pos ? `<div class="div-fill-neg" style="width:${pct}%;"></div>` : ""}</div>
                  <div class="div-axis"></div>
                  <div class="div-half right">${pos && v > 0 ? `<div class="div-fill-pos" style="width:${pct}%;"></div>` : ""}</div>
                </div>
                <span class="lofo-val led-font" style="color:${pos ? "var(--good)" : "var(--bad)"};">${pos ? "+" : ""}${v.toFixed(4)}</span>
              </div>`;
            })
            .join("")}</div>`
        : `<div class="panel-sub">完成首场赛后复盘后将自动生成五维留一法功过榜。</div>`;

      const tbody = document.getElementById("history-tbody");
      const matches = mData.matches || [];
      if (!matches.length) {
        tbody.innerHTML = `<tr><td colspan="8" style="text-align:center;color:var(--muted);padding:24px;">暂无历史预测记录，先在「赛前预测」页跑一场比赛或标杆演示吧。</td></tr>`;
        return;
      }

      tbody.innerHTML = matches
        .map((m) => {
          const uid = escHtml(m.match_uid);
          const resCell = m.outcome_90m
            ? `<span class="chip good">完赛</span> <strong class="num">${m.home_goals_90m} - ${m.away_goals_90m}</strong> (${escHtml(m.outcome_90m)})`
            : `<span style="display:inline-flex;align-items:center;gap:4px;">
                <input id="hg_${uid}" class="score-input num" type="number" min="0" max="15" placeholder="主" aria-label="主队90分钟进球"/>
                <span>-</span>
                <input id="ag_${uid}" class="score-input num" type="number" min="0" max="15" placeholder="客" aria-label="客队90分钟进球"/>
                <button class="btn-secondary" style="padding:4px 10px;font-size:12px;" onclick="submitReview('${uid}')">复盘</button>
              </span>`;
          const bssStr =
            m.brier_skill_score !== null && m.brier_skill_score !== undefined
              ? `<span class="num">${m.brier_score.toFixed(3)} / <strong style="color:${m.brier_skill_score >= 0 ? "var(--good)" : "var(--bad)"};">${(m.brier_skill_score * 100).toFixed(1)}%</strong></span>`
              : m.brier_score !== null && m.brier_score !== undefined
              ? `<span class="num">${m.brier_score.toFixed(3)}</span>`
              : "-";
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
              <td class="num">${m.uvi_score}</td>
              <td>${resCell}</td>
              <td>${bssStr}</td>
              <td><button class="btn-secondary" style="padding:4px 10px;font-size:12px;" onclick="openSnapshots('${uid}', '${escHtml(m.home_team_name)} vs ${escHtml(m.away_team_name)}')">快照 (${m.snapshot_count})</button></td>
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
    document.getElementById("snapshot-modal-title").textContent = `${title} · 历史预测快照`;
    body.innerHTML = `<div class="panel-sub">正在读取快照记录...</div>`;
    modal.classList.remove("hidden");
    try {
      const res = await fetch(`/api/v1/matches/${encodeURIComponent(matchUid)}/snapshots`);
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "未找到快照");
      const snaps = data.snapshots || [];
      body.innerHTML = snaps
        .map((s, idx) => {
          const fm = s.probabilities_90m.final_model;
          const gs = s.goals_and_scorelines;
          const uvi = s.volatility_alert;
          return `
            <div class="snap-card">
              <div class="snap-top">
                <span><strong>#${idx + 1} · ${escHtml(s.stage)}</strong> <span class="chip">${escHtml(s.anchor_source)}</span></span>
                <span class="num" style="color:var(--muted);">${escHtml(String(s.created_at_utc || "").slice(0, 19).replace("T", " "))}</span>
              </div>
              <div class="num" style="font-size:13px;margin-bottom:4px;">
                胜平负：<strong>${fmtPct(fm.home)} / ${fmtPct(fm.draw)} / ${fmtPct(fm.away)}</strong> ·
                期望进球 <strong>${gs.lambda_home.toFixed(2)} : ${gs.lambda_away.toFixed(2)}</strong> ·
                UVI <strong>${uvi.uvi_score} (${escHtml(uvi.level)})</strong>
              </div>
              <div style="font-size:12px;color:var(--ink-2);">${escHtml(s.narrative_summary)}</div>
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
    if (st) st.textContent = "正在联网检查已完赛场次并自动入库...";
    try {
      const res = await fetch("/api/v1/matches/sync-results", { method: "POST" });
      const data = await res.json();
      if (st) {
        st.textContent =
          data.synced > 0
            ? `已自动同步 ${data.synced} 场完赛比分并入库复盘（共检查 ${data.checked} 场）`
            : `已检查 ${data.checked} 场待完赛记录，暂无新增已结束场次`;
      }
      if (data.synced > 0) showToast(`已自动同步 ${data.synced} 场完赛复盘`);
      if (data.synced > 0 || !silent) {
        await loadHistoryAndCalibration();
      }
    } catch {
      if (st) st.textContent = "同步失败（请稍后重试）";
      if (!silent) showToast("自动同步完赛比分失败", "error");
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
      if (!res.ok) throw new Error(data.detail || "复盘提交失败");
      showToast(`已记录 ${hg}-${ag} 并更新模型校准分`);
      await loadHistoryAndCalibration();
    } catch (e) {
      showToast("复盘失败：" + e.message, "error");
    }
  };

  // -------------------------------------------------------------------------
  // Init
  // -------------------------------------------------------------------------
  const dateInput = document.getElementById("kickoff_date");
  if (dateInput) dateInput.value = new Date().toISOString().slice(0, 10);
  window.loadUpcoming("EPL");
})();
