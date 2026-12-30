"""D1: Strength-of-Schedule (Opponent-Weighted) Recent Form Factor.

Rewards strong performances against stronger opponents and applies log-diminishing
returns to heavy thrashings against weak opponents.
"""

from __future__ import annotations

import math
from datetime import date
from typing import Any

from football_predictor.domain.schemas import (
    AnchorSource,
    CanonicalMatchContext,
    DimensionBreakdown,
    TeamContext,
)


def opponent_strength_weight(
    self_elo: float,
    opp_elo: float,
    w_min: float = 0.55,
    w_span: float = 1.10,
    scale: float = 160.0,
) -> float:
    """Smooth Sigmoid weight in [w_min, w_min + w_span] increasing with opponent strength."""
    z = (opp_elo - self_elo) / max(scale, 1.0)
    z = max(-20.0, min(20.0, z))
    return w_min + w_span / (1.0 + math.exp(-z))


def _expected_match_goals(
    self_elo: float,
    opp_elo: float,
    is_home: bool,
    avg_goals: float,
    hfa_elo: float,
    gamma: float,
) -> tuple[float, float]:
    delta = (self_elo - opp_elo) + (hfa_elo if is_home else -hfa_elo)
    half = avg_goals / 2.0
    exp_for = max(0.25, min(4.5, half * math.exp(gamma * (delta / 400.0))))
    exp_ag = max(0.25, min(4.5, half * math.exp(-gamma * (delta / 400.0))))
    return exp_for, exp_ag


def classify_break_regime(
    days_since_last: int | None,
    break_cfg: dict[str, Any],
    anchor_source: AnchorSource,
) -> dict[str, Any]:
    """Classify calendar rest gap into NORMAL / INTL_BREAK / WINTER_BREAK / SUMMER_BREAK and decay factor."""
    if not break_cfg.get("enabled", True) or days_since_last is None:
        return {"regime": "NORMAL", "days_since_last": days_since_last, "decay_factor": 1.0, "uvi_boost": 0.0}

    is_mkt = anchor_source == AnchorSource.MARKET_ODDS
    n_max = int(break_cfg.get("normal_max_days", 10))
    i_max = int(break_cfg.get("intl_break_max_days", 18))
    w_max = int(break_cfg.get("winter_break_max_days", 45))

    if days_since_last <= n_max:
        return {"regime": "NORMAL", "days_since_last": days_since_last, "decay_factor": 1.0, "uvi_boost": 0.0}
    if days_since_last <= i_max:
        factor = float(break_cfg.get("intl_factor_market", 0.45) if is_mkt else break_cfg.get("intl_factor_fallback", 0.72))
        return {
            "regime": "INTL_BREAK",
            "days_since_last": days_since_last,
            "decay_factor": factor,
            "uvi_boost": float(break_cfg.get("intl_uvi_boost", 2.0)),
        }
    if days_since_last <= w_max:
        factor = float(break_cfg.get("winter_factor_market", 0.15) if is_mkt else break_cfg.get("winter_factor_fallback", 0.30))
        return {
            "regime": "WINTER_BREAK",
            "days_since_last": days_since_last,
            "decay_factor": factor,
            "uvi_boost": float(break_cfg.get("winter_uvi_boost", 4.0)),
        }
    factor = float(break_cfg.get("summer_factor_market", 0.15) if is_mkt else break_cfg.get("summer_factor_fallback", 0.27))
    return {
        "regime": "SUMMER_BREAK",
        "days_since_last": days_since_last,
        "decay_factor": factor,
        "uvi_boost": float(break_cfg.get("summer_uvi_boost", 7.0)),
    }


def _compute_team_form(
    team: TeamContext,
    cfg: dict[str, Any],
    anchor_cfg: dict[str, Any],
    avg_goals: float,
    kickoff_date: date,
    anchor_source: AnchorSource,
) -> tuple[float, float, dict[str, Any]]:
    max_n = int(cfg.get("recent_matches_n", 6))
    alpha_t = float(cfg.get("time_decay_alpha", 0.22))
    w_min = float(cfg.get("elo_sigmoid_min", 0.55))
    w_span = float(cfg.get("elo_sigmoid_span", 1.10))
    w_scale = float(cfg.get("elo_sigmoid_scale", 160.0))
    xg_weight_default = float(cfg.get("xg_blend_weight", 0.60))
    red_discount = float(cfg.get("early_red_card_discount", 0.65))
    comp_weights: dict[str, float] = cfg.get("competition_weights", {})
    break_cfg: dict[str, Any] = cfg.get("break_decay", {})
    break_enabled = bool(break_cfg.get("enabled", True))
    inter_winter_days = int(break_cfg.get("inter_match_winter_gap_days", 19))
    inter_summer_days = int(break_cfg.get("inter_match_summer_gap_days", 45))
    pre_winter_disc = float(break_cfg.get("pre_winter_match_discount", 0.35))
    pre_summer_disc = float(break_cfg.get("pre_summer_match_discount", 0.20))

    fb_cfg = anchor_cfg.get("clubelo_fallback", {})
    hfa_elo = float(fb_cfg.get("home_field_advantage_elo", 65.0))
    gamma = float(fb_cfg.get("elo_to_lambda_gamma", 0.55))

    # Sort most recent first and slice to N
    matches = sorted(team.recent_matches, key=lambda m: m.date, reverse=True)[:max_n]
    if not matches:
        brk = classify_break_regime(None, break_cfg, anchor_source)
        return 0.0, 0.0, {"matches_used": 0, "avg_opp_elo": None, "xg_used_count": 0, "break_info": brk}

    days_since_last = max(0, (kickoff_date - matches[0].date).days)
    brk = classify_break_regime(days_since_last, break_cfg, anchor_source)

    num_off = 0.0
    num_def = 0.0
    den = 0.0
    opp_elos: list[float] = []
    xg_used = 0
    pre_break_mult = 1.0

    for idx, m in enumerate(matches):
        # True inter-match break boundary detection: ONLY attenuates matches BEFORE an actual >=19d/45d break,
        # leaving normal weekly uninterrupted runs 100% untouched!
        if break_enabled and idx > 0:
            inter_gap = max(0, (matches[idx - 1].date - m.date).days)
            if inter_gap >= inter_summer_days:
                pre_break_mult *= pre_summer_disc
            elif inter_gap >= inter_winter_days:
                pre_break_mult *= pre_winter_disc
        w_time = math.exp(-alpha_t * idx) * pre_break_mult
        w_comp = float(comp_weights.get(m.competition_type.value, 0.90))
        if m.red_card_before_60m:
            w_comp *= red_discount

        self_elo = m.self_elo_before if m.self_elo_before is not None else team.club_elo
        w_opp = opponent_strength_weight(self_elo, m.opponent_elo, w_min, w_span, w_scale)
        opp_elos.append(m.opponent_elo)

        exp_for, exp_ag = _expected_match_goals(self_elo, m.opponent_elo, m.is_home, avg_goals, hfa_elo, gamma)

        if m.xg_for is not None and m.xg_against is not None:
            xg_used += 1
            g_for_eff = (1.0 - xg_weight_default) * m.goals_for + xg_weight_default * m.xg_for
            g_ag_eff = (1.0 - xg_weight_default) * m.goals_against + xg_weight_default * m.xg_against
        elif m.shots_on_target_for is not None and m.shots_on_target_against is not None:
            # Mild fallback proxy using shots on target (~0.30 conversion baseline) when xG unavailable
            g_for_eff = 0.75 * m.goals_for + 0.25 * (m.shots_on_target_for * 0.30)
            g_ag_eff = 0.75 * m.goals_against + 0.25 * (m.shots_on_target_against * 0.30)
        else:
            g_for_eff = float(m.goals_for)
            g_ag_eff = float(m.goals_against)

        off_poe = w_opp * (math.log1p(g_for_eff) - math.log1p(exp_for))
        def_poe = w_opp * (math.log1p(exp_ag) - math.log1p(g_ag_eff))

        weight = w_time * w_comp
        num_off += weight * off_poe
        num_def += weight * def_poe
        den += weight

    if den <= 1e-9:
        return 0.0, 0.0, {"matches_used": 0, "avg_opp_elo": None, "xg_used_count": 0, "break_info": brk}

    # Apply empirically calibrated team-level break attenuation (e.g. winter/summer break)
    decay_f = float(brk["decay_factor"])
    form_off = (num_off / den) * decay_f
    form_def = (num_def / den) * decay_f
    return form_off, form_def, {
        "matches_used": len(matches),
        "avg_opp_elo": round(sum(opp_elos) / len(opp_elos), 1),
        "form_off_poe": round(form_off, 4),
        "form_def_poe": round(form_def, 4),
        "xg_used_count": xg_used,
        "break_info": brk,
    }


def _to_display_score(form_off: float, form_def: float) -> float:
    combined = 0.55 * form_off + 0.45 * form_def
    return round(max(1.5, min(9.8, 6.0 + combined * 4.5)), 1)


def _evaluate_post_thrashing_shock(
    team: TeamContext,
    shock_cfg: dict[str, Any],
    anchor_source: AnchorSource,
    kickoff_date: date,
    break_cfg: dict[str, Any] | None = None,
    news_morale_hint: str | None = None,  # "RALLY" | "COLLAPSE" | None
) -> dict[str, Any]:
    """Detect post-thrashing (GD <= -3) bounce-back vs collapse shock & post-big-win cool-off."""
    matches = sorted(team.recent_matches, key=lambda m: m.date, reverse=True)
    if not matches:
        return {"regime": "NONE", "att_delta": 0.0, "def_delta": 0.0, "uvi_boost": 0.0, "note": ""}

    last = matches[0]
    last_gd = last.goals_for - last.goals_against
    thrash_th = int(shock_cfg.get("thrashing_gd_threshold", -3))
    demo_th = int(shock_cfg.get("demolition_gd_threshold", -4))
    big_win_th = int(shock_cfg.get("big_win_gd_threshold", 3))
    strong_elo = float(shock_cfg.get("strong_team_elo_threshold", 1730.0))
    unlucky_margin = float(shock_cfg.get("unlucky_xg_margin", 1.2))

    # Empirical Study A2: emotional bounce-back / cool-off from a match >=15d ago (across winter/summer break) vanishes
    b_cfg = break_cfg or {}
    gap_days = max(0, (kickoff_date - last.date).days)
    cancel_days = int(b_cfg.get("shock_cancel_days", 15))
    if b_cfg.get("enabled", True) and gap_days >= cancel_days and (last_gd <= thrash_th or last_gd >= big_win_th):
        return {
            "regime": "BREAK_CLEARED",
            "last_gd": last_gd,
            "att_delta": 0.0,
            "def_delta": 0.0,
            "uvi_boost": 0.0,
            "note": f"{team.display_name}距上场比赛已休战 {gap_days} 天，跨过间歇期后上场大比分情绪影响已基本消化",
        }

    mult = 1.0 if anchor_source == AnchorSource.MARKET_ODDS else float(shock_cfg.get("fallback_multiplier", 1.50))
    bounce_mag = float(shock_cfg.get("bounce_back_delta_market", 0.026)) * mult
    collapse_mag = float(shock_cfg.get("collapse_delta_market", -0.028)) * mult
    cooloff_mag = float(shock_cfg.get("big_win_cooloff_market", -0.016)) * mult

    # 1. Post-Thrashing Shock (GD <= -3)
    if last_gd <= thrash_th:
        in_3l_slump = len(matches) >= 3 and all(m.goals_for < m.goals_against for m in matches[:3])
        is_strong = team.club_elo >= strong_elo
        is_unlucky_xg = (
            last.xg_for is not None
            and last.xg_against is not None
            and (last.xg_for - last.xg_against) > (last_gd + unlucky_margin)
        )
        is_demolition = last_gd <= demo_th

        # News morale takes precedence when explicit dressing-room evidence exists
        if news_morale_hint == "COLLAPSE" or in_3l_slump or (is_demolition and not is_strong and not is_unlucky_xg):
            reasons = []
            if in_3l_slump:
                reasons.append("已陷入3连败低谷")
            if is_demolition:
                reasons.append(f"净负{abs(last_gd)}球血洗")
            if news_morale_hint == "COLLAPSE":
                reasons.append("赛前新闻印证更衣室动荡")
            return {
                "regime": "SLUMP_COLLAPSE",
                "last_gd": last_gd,
                "att_delta": round(0.45 * collapse_mag, 5),
                "def_delta": round(0.75 * collapse_mag, 5),  # Collapse hits defense harder
                "uvi_boost": float(shock_cfg.get("collapse_uvi_boost", 10.0)),
                "note": f"{team.display_name}上场 {last.goals_for}-{last.goals_against} 惨败（{'、'.join(reasons) or '士气受挫'}），防线与信心持续承压",
            }

        if news_morale_hint == "RALLY" or is_strong or is_unlucky_xg:
            reasons = []
            if is_strong:
                reasons.append("强队底蕴")
            if is_unlucky_xg:
                reasons.append("上场场面其实优于比分")
            if news_morale_hint == "RALLY":
                reasons.append("更衣室公开表态团结反弹")
            return {
                "regime": "BOUNCE_BACK_RALLY",
                "last_gd": last_gd,
                "att_delta": round(bounce_mag, 5),
                "def_delta": round(0.40 * bounce_mag, 5),
                "uvi_boost": float(shock_cfg.get("bounce_uvi_boost", 8.0)),
                "note": f"{team.display_name}上场 {last.goals_for}-{last.goals_against} 惨败，但具备{'与'.join(reasons)}，本场存在强烈反弹倾向",
            }

        return {
            "regime": "MIXED_SHOCK",
            "last_gd": last_gd,
            "att_delta": 0.0,
            "def_delta": 0.0,
            "uvi_boost": float(shock_cfg.get("mixed_shock_uvi_boost", 6.0)),
            "note": f"{team.display_name}上场 {last.goals_for}-{last.goals_against} 惨败，次战心态变数较大",
        }

    # 2. Post-Big-Win Overheating Cool-off (GD >= +3)
    if last_gd >= big_win_th:
        return {
            "regime": "BIG_WIN_COOLOFF",
            "last_gd": last_gd,
            "att_delta": round(cooloff_mag, 5),
            "def_delta": 0.0,
            "uvi_boost": 0.0,
            "note": f"{team.display_name}上场 {last.goals_for}-{last.goals_against} 大胜，留意大胜之后的轻敌回落",
        }

    return {"regime": "NONE", "att_delta": 0.0, "def_delta": 0.0, "uvi_boost": 0.0, "note": ""}


def compute_form_factor(
    ctx: CanonicalMatchContext,
    params: dict[str, Any],
    anchor_source: AnchorSource,
    home_news_morale: str | None = None,
    away_news_morale: str | None = None,
) -> DimensionBreakdown:
    """Compute D1 opponent-weighted recent form + post-thrashing bounce-back/collapse shock."""
    cfg = params.get("dimensions", {}).get("d1_opponent_weighted_form", {})
    shock_cfg = cfg.get("post_thrashing_shock", {})
    break_cfg = cfg.get("break_decay", {})
    anchor_cfg = params.get("anchor", {})
    avg_goals = float(ctx.competition.avg_goals_per_match or anchor_cfg.get("default_avg_goals", 2.65))

    beta = (
        float(cfg.get("beta_residual_mode", 0.025))
        if anchor_source == AnchorSource.MARKET_ODDS
        else float(cfg.get("beta_full_baseline_mode", 0.26))
    )
    cap = float(cfg.get("max_abs_residual", 0.14))

    h_off, h_def, h_meta = _compute_team_form(ctx.home, cfg, anchor_cfg, avg_goals, ctx.kickoff_date, anchor_source)
    a_off, a_def, a_meta = _compute_team_form(ctx.away, cfg, anchor_cfg, avg_goals, ctx.kickoff_date, anchor_source)

    h_shock = _evaluate_post_thrashing_shock(
        ctx.home, shock_cfg, anchor_source, ctx.kickoff_date, break_cfg=break_cfg, news_morale_hint=home_news_morale
    )
    a_shock = _evaluate_post_thrashing_shock(
        ctx.away, shock_cfg, anchor_source, ctx.kickoff_date, break_cfg=break_cfg, news_morale_hint=away_news_morale
    )

    h_brk = h_meta.get("break_info", {"regime": "NORMAL", "days_since_last": None, "decay_factor": 1.0, "uvi_boost": 0.0})
    a_brk = a_meta.get("break_info", {"regime": "NORMAL", "days_since_last": None, "decay_factor": 1.0, "uvi_boost": 0.0})
    # Match-level break UVI takes the shared break intensity (min of both teams' rest gap -> max only when both rested)
    break_uvi = min(float(h_brk.get("uvi_boost", 0.0)), float(a_brk.get("uvi_boost", 0.0)))
    break_regimes = [r for r in (h_brk.get("regime"), a_brk.get("regime")) if r and r != "NORMAL"]

    # Own attack shock affects own lambda; opponent defense shock (negative = collapse) raises own lambda!
    delta_h = max(
        -cap,
        min(cap, beta * (h_off - a_def) + h_shock["att_delta"] - a_shock["def_delta"]),
    )
    delta_a = max(
        -cap,
        min(cap, beta * (a_off - h_def) + a_shock["att_delta"] - h_shock["def_delta"]),
    )
    shock_uvi = min(14.0, float(h_shock["uvi_boost"]) + float(a_shock["uvi_boost"]))

    h_disp = _to_display_score(h_off + h_shock["att_delta"] * 3.0, h_def + h_shock["def_delta"] * 3.0)
    a_disp = _to_display_score(a_off + a_shock["att_delta"] * 3.0, a_def + a_shock["def_delta"] * 3.0)

    def _describe_form_edge(off_val: float, def_val: float) -> str:
        tot = 0.55 * off_val + 0.45 * def_val
        if tot >= 0.22:
            return "状态火热"
        if tot >= 0.08:
            return "表现稳中有升"
        if tot <= -0.22:
            return "近况低迷"
        if tot <= -0.08:
            return "略有起伏"
        return "发挥平稳"

    if h_meta["matches_used"] == 0 and a_meta["matches_used"] == 0:
        explanation = "双方暂缺近期比赛明细，状态对比按均势处理。"
    else:
        h_opp = f"{round(h_meta['avg_opp_elo'])}" if h_meta["avg_opp_elo"] else "-"
        a_opp = f"{round(a_meta['avg_opp_elo'])}" if a_meta["avg_opp_elo"] else "-"
        base_exp = (
            f"{ctx.home.display_name}近 {h_meta['matches_used']} 场{_describe_form_edge(h_off, h_def)}（对手平均实力 {h_opp}）；"
            f"{ctx.away.display_name}近 {a_meta['matches_used']} 场{_describe_form_edge(a_off, a_def)}（对手平均实力 {a_opp}）。"
        )
        extra_notes: list[str] = []
        if h_brk.get("regime") != "NORMAL" or a_brk.get("regime") != "NORMAL":
            hd = h_brk.get("days_since_last")
            ad = a_brk.get("days_since_last")
            extra_notes.append(
                f"双方刚结束长间歇复赛（主队休战 {hd if hd is not None else '-'} 天 / 客队休战 {ad if ad is not None else '-'} 天），休赛前状态已自动降低参考权重"
            )
        for n in (h_shock["note"], a_shock["note"]):
            if n:
                extra_notes.append(n)
        explanation = base_exp + (" " + "；".join(extra_notes) + "。" if extra_notes else "")

    return DimensionBreakdown(
        dimension="D1_OPPONENT_WEIGHTED_FORM",
        label="对手实力加权近期状态",
        home_display_score=h_disp,
        away_display_score=a_disp,
        delta_log_lambda_home=round(delta_h, 5),
        delta_log_lambda_away=round(delta_a, 5),
        volatility_boost=round(shock_uvi, 2),
        explanation=explanation,
        detail_metrics={
            "home": h_meta,
            "away": a_meta,
            "beta_used": beta,
            "home_shock": h_shock,
            "away_shock": a_shock,
            "home_break": h_brk,
            "away_break": a_brk,
            "break_uvi_boost": round(break_uvi, 2),
            "break_regimes": break_regimes,
        },
    )
