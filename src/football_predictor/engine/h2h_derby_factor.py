"""D4: Head-to-Head (Time-Decayed) & Rivalry/Derby Gap-Compression Factor."""

from __future__ import annotations

import math
from typing import Any

from football_predictor.domain.schemas import (
    AnchorSource,
    CanonicalMatchContext,
    DimensionBreakdown,
)


def compute_h2h_derby_factor(
    ctx: CanonicalMatchContext,
    params: dict[str, Any],
    fallback_derby_tier: int = 0,
    anchor_source: AnchorSource = AnchorSource.MARKET_ODDS,
    anchor_log_lambda_gap: float = 0.0,
) -> tuple[DimensionBreakdown, float, float, float]:
    """Compute D4 H2H residual plus anchor-aware & mismatch-aware derby compression (kappa, eta, delta_rho).

    Returns:
        (DimensionBreakdown, kappa_compression, total_goals_eta, delta_rho_total)
    """
    cfg = params.get("dimensions", {}).get("d4_h2h_and_derby", {})
    max_years = float(cfg.get("h2h_max_years", 5))
    max_matches = int(cfg.get("h2h_max_matches", 8))
    year_decay = float(cfg.get("h2h_year_decay", 0.45))
    shrink_k = float(cfg.get("bayesian_shrinkage_k", 4.0))
    beta_h2h = (
        float(cfg.get("beta_h2h_residual", 0.012))
        if anchor_source == AnchorSource.MARKET_ODDS
        else float(cfg.get("beta_h2h_full", cfg.get("beta_h2h_residual", 0.022)))
    )
    cap_h2h = float(cfg.get("max_abs_h2h_residual", 0.05))
    cup_extra_rho = float(cfg.get("cup_knockout_extra_rho", -0.02))
    derby_tiers: dict[Any, dict[str, Any]] = cfg.get("derby_tiers", {})

    # 1. Time-decayed competitive H2H meetings within last N years
    valid_meetings = []
    for m in ctx.h2h_and_rivalry.recent_5y_meetings:
        if m.is_friendly:
            continue
        age_years = max(0.0, (ctx.kickoff_date - m.date).days / 365.25)
        if age_years <= max_years:
            valid_meetings.append((age_years, m))

    valid_meetings.sort(key=lambda item: item[0])
    valid_meetings = valid_meetings[:max_matches]

    num = 0.0
    den = 0.0
    home_wins = 0
    draws = 0
    away_wins = 0

    for age_years, m in valid_meetings:
        u = math.exp(-year_decay * age_years)
        # Orient goal difference from current home team's perspective
        if m.home_team_id == ctx.home.team_id:
            gd_for_curr_home = m.home_goals - m.away_goals
            elo_diff = (m.home_elo_then - m.away_elo_then) if (m.home_elo_then and m.away_elo_then) else (
                ctx.home.club_elo - ctx.away.club_elo
            )
            exp_gd = (elo_diff + 65.0) / 260.0
        else:
            gd_for_curr_home = m.away_goals - m.home_goals
            elo_diff = (m.away_elo_then - m.home_elo_then) if (m.home_elo_then and m.away_elo_then) else (
                ctx.home.club_elo - ctx.away.club_elo
            )
            exp_gd = (elo_diff - 65.0) / 260.0

        if gd_for_curr_home > 0:
            home_wins += 1
        elif gd_for_curr_home == 0:
            draws += 1
        else:
            away_wins += 1

        # Cap single-match outlier GD distortion
        poe = max(-2.5, min(2.5, gd_for_curr_home - exp_gd))
        num += u * poe
        den += u

    n_valid = len(valid_meetings)
    if n_valid > 0 and den > 1e-9:
        avg_poe = num / den
        shrunk = (n_valid / (n_valid + shrink_k)) * avg_poe
        delta_h = max(-cap_h2h, min(cap_h2h, beta_h2h * shrunk))
        delta_a = -delta_h
    else:
        avg_poe = 0.0
        delta_h = 0.0
        delta_a = 0.0

    # 2. Rivalry / Derby effect (never decays with time; scaled to avoid double-counting priced-in league derbies)
    effective_tier = max(int(ctx.h2h_and_rivalry.derby_tier), int(fallback_derby_tier))
    tier_cfg = derby_tiers.get(effective_tier) or derby_tiers.get(str(effective_tier)) or {
        "kappa_compression": 1.0,
        "total_goals_eta": 1.0,
        "delta_rho": 0.0,
        "uvi_boost": 0,
    }
    raw_kappa = float(tier_cfg.get("kappa_compression", 1.0))
    raw_eta = float(tier_cfg.get("total_goals_eta", 1.0))
    raw_delta_rho = float(tier_cfg.get("delta_rho", 0.0))
    uvi_boost = float(tier_cfg.get("uvi_boost", 0.0))

    gap_lo = float(cfg.get("derby_mismatch_log_gap_low", 0.45))
    gap_hi = float(cfg.get("derby_mismatch_log_gap_high", 0.95))
    if effective_tier >= 3 and gap_hi > gap_lo:
        ramp = max(0.0, min(1.0, (abs(anchor_log_lambda_gap) - gap_lo) / (gap_hi - gap_lo)))
    else:
        ramp = 0.0

    if anchor_source == AnchorSource.MARKET_ODDS:
        base_s = float(cfg.get("derby_market_scale", 0.25))
        mis_s = float(cfg.get("derby_market_mismatch_scale", 0.72))
    else:
        base_s = float(cfg.get("derby_full_scale", 0.45))
        mis_s = float(cfg.get("derby_full_mismatch_scale", 0.85))
    scale = base_s + ramp * (mis_s - base_s)

    kappa = 1.0 - scale * (1.0 - raw_kappa)
    eta = 1.0 - scale * (1.0 - raw_eta)
    delta_rho = scale * raw_delta_rho

    if ctx.competition.is_knockout_90m_prediction:
        delta_rho += cup_extra_rho

    # Display scores: highlight underdog grit boost in high-tier derbies
    h_disp = 6.0 + delta_h * 35.0
    a_disp = 6.0 + delta_a * 35.0
    if effective_tier >= 2:
        # Visually show that the weaker side gains extra psychological resistance in a fierce derby
        if ctx.home.club_elo < ctx.away.club_elo - 80:
            h_disp += 0.9 * effective_tier / 2.0
        elif ctx.away.club_elo < ctx.home.club_elo - 80:
            a_disp += 0.9 * effective_tier / 2.0
    h_disp = round(max(2.0, min(9.5, h_disp)), 1)
    a_disp = round(max(2.0, min(9.5, a_disp)), 1)

    parts: list[str] = []
    if effective_tier > 0:
        tier_cn = {3: "顶级死敌德比", 2: "焦点宿敌德比", 1: "宿敌德比"}.get(effective_tier, "德比对阵")
        d_name = ctx.h2h_and_rivalry.derby_name or tier_cn
        comp_pct = int(round((1.0 - kappa) * 100))
        extra_draw = "，平局与胶着比分可能性抬升" if delta_rho < -0.005 else ""
        parts.append(
            f"本场为{d_name}（{tier_cn}），德比战意使双方强弱差距收窄约 {comp_pct}%{extra_draw}"
        )
    else:
        parts.append("常规对阵，无额外德比加成")

    if n_valid > 0:
        parts.append(
            f"近 5 年 {n_valid} 次正式交手：{ctx.home.display_name} {home_wins} 胜 {draws} 平 {away_wins} 负"
        )
    else:
        parts.append("近 5 年暂无正式交手记录")

    breakdown = DimensionBreakdown(
        dimension="D4_H2H_AND_DERBY",
        label="历史交锋与死敌德比",
        home_display_score=h_disp,
        away_display_score=a_disp,
        delta_log_lambda_home=round(delta_h, 5),
        delta_log_lambda_away=round(delta_a, 5),
        delta_rho=round(delta_rho, 5),
        derby_compression_kappa=round(kappa, 4),
        volatility_boost=round(uvi_boost, 2),
        explanation="；".join(parts) + "。",
        detail_metrics={
            "derby_tier": effective_tier,
            "derby_name": ctx.h2h_and_rivalry.derby_name,
            "kappa_compression": kappa,
            "total_goals_eta": eta,
            "delta_rho": round(delta_rho, 4),
            "h2h_valid_matches": n_valid,
            "h2h_record_home_w_d_l": [home_wins, draws, away_wins],
            "h2h_avg_poe": round(avg_poe, 4),
        },
    )
    return breakdown, kappa, eta, delta_rho
