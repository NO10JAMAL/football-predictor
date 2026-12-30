"""D3: Team Fitness Reserve & Fixture Congestion Factor."""

from __future__ import annotations

from typing import Any

from football_predictor.domain.schemas import (
    AnchorSource,
    CanonicalMatchContext,
    DimensionBreakdown,
    ScheduleFitness,
)


def compute_effective_fatigue(sched: ScheduleFitness, cfg: dict[str, Any]) -> tuple[float, dict[str, Any]]:
    """Compute effective fatigue score (0..~12, higher means more exhausted)."""
    if not sched.data_available:
        return 0.0, {"data_available": False, "raw_fatigue": 0.0, "effective_fatigue": 0.0}

    rest_cfg = cfg.get("rest_days_penalty", {})
    d = sched.rest_days
    if d <= 2:
        rest_pen = float(rest_cfg.get("le_2", 4.5))
    elif d == 3:
        rest_pen = float(rest_cfg.get("eq_3", 2.8))
    elif d == 4:
        rest_pen = float(rest_cfg.get("eq_4", 1.0))
    elif d >= 14:
        rest_pen = float(rest_cfg.get("ge_14_rust", 0.4))
    else:
        rest_pen = float(rest_cfg.get("between_5_10", 0.0))

    thresh_7 = int(cfg.get("matches_7d_extra_threshold", 2))
    pen_7_unit = float(cfg.get("matches_7d_per_extra_penalty", 2.5))
    pen_7 = pen_7_unit * max(0, sched.matches_last_7d - (thresh_7 - 1)) if sched.matches_last_7d >= thresh_7 else 0.0

    thresh_14 = int(cfg.get("matches_14d_extra_threshold", 4))
    pen_14_unit = float(cfg.get("matches_14d_per_extra_penalty", 1.2))
    pen_14 = (
        pen_14_unit * max(0, sched.matches_last_14d - (thresh_14 - 1)) if sched.matches_last_14d >= thresh_14 else 0.0
    )

    extra_strain = 0.0
    if sched.prev_match_extra_time:
        extra_strain += float(cfg.get("extra_time_penalty", 1.8))
    if sched.prev_match_long_haul_away:
        extra_strain += float(cfg.get("long_haul_away_penalty", 1.0))

    raw = rest_pen + pen_7 + pen_14 + extra_strain
    overlap = (
        sched.prev_match_starter_overlap
        if sched.prev_match_starter_overlap is not None
        else float(cfg.get("default_prev_starter_overlap", 0.85))
    )
    eff = raw * (0.45 + 0.55 * overlap)

    return round(eff, 4), {
        "data_available": True,
        "rest_days": d,
        "matches_last_7d": sched.matches_last_7d,
        "matches_last_14d": sched.matches_last_14d,
        "prev_extra_time": sched.prev_match_extra_time,
        "prev_long_haul_away": sched.prev_match_long_haul_away,
        "starter_overlap": round(overlap, 2),
        "raw_fatigue": round(raw, 3),
        "effective_fatigue": round(eff, 3),
    }


def compute_fitness_factor(
    ctx: CanonicalMatchContext,
    params: dict[str, Any],
    anchor_source: AnchorSource,
) -> DimensionBreakdown:
    """Compute D3 fixture congestion & relative fitness residual."""
    cfg = params.get("dimensions", {}).get("d3_fitness_congestion", {})
    uvi_cfg = params.get("volatility_alert_uvi", {})

    f_h, h_meta = compute_effective_fatigue(ctx.home.schedule_fitness, cfg)
    f_a, a_meta = compute_effective_fatigue(ctx.away.schedule_fitness, cfg)

    beta_att = float(cfg.get("beta_attack", 0.012))
    beta_def = float(cfg.get("beta_defense", 0.018))
    if anchor_source == AnchorSource.CLUBELO_FALLBACK:
        mult = float(cfg.get("beta_full_multiplier", 1.30))
        beta_att *= mult
        beta_def *= mult
    cap = float(cfg.get("max_abs_residual", 0.14))

    # delta_f > 0 means home is more exhausted than away
    delta_f = f_h - f_a
    delta_h = -beta_att * max(0.0, delta_f) + beta_def * max(0.0, -delta_f)
    delta_a = -beta_att * max(0.0, -delta_f) + beta_def * max(0.0, delta_f)
    delta_h = max(-cap, min(cap, delta_h))
    delta_a = max(-cap, min(cap, delta_a))

    # Fatigue cliff volatility boost (especially high when one side is heavily congested and the other rested)
    max_cliff = float(uvi_cfg.get("max_fatigue_cliff_points", 18.0))
    cliff_points = 0.0
    if abs(delta_f) >= 2.5 or max(f_h, f_a) >= 6.0:
        cliff_points = min(max_cliff, abs(delta_f) * 2.5 + max(0.0, max(f_h, f_a) - 5.0) * 1.5)

    # Display score: higher means fresher (10 = fully rested, lower = exhausted)
    h_disp = round(max(1.5, min(9.5, 8.8 - f_h * 0.65)), 1)
    a_disp = round(max(1.5, min(9.5, 8.8 - f_a * 0.65)), 1)

    def _fatigue_tag(val: float) -> str:
        if val >= 6.0:
            return "体能亮红灯"
        if val >= 3.2:
            return "赛程偏密"
        return "体能充沛"

    if not h_meta["data_available"] and not a_meta["data_available"]:
        explanation = "暂缺近两周赛程记录，体能储备暂按均势处理。"
    else:
        explanation = (
            f"{ctx.home.display_name}休整 {ctx.home.schedule_fitness.rest_days} 天"
            f"（近 7 天 {ctx.home.schedule_fitness.matches_last_7d} 战、14 天 {ctx.home.schedule_fitness.matches_last_14d} 战，{_fatigue_tag(f_h)}）；"
            f"{ctx.away.display_name}休整 {ctx.away.schedule_fitness.rest_days} 天"
            f"（近 7 天 {ctx.away.schedule_fitness.matches_last_7d} 战、14 天 {ctx.away.schedule_fitness.matches_last_14d} 战，{_fatigue_tag(f_a)}）。"
        )

    return DimensionBreakdown(
        dimension="D3_FITNESS_CONGESTION",
        label="体能储备与赛程密集度",
        home_display_score=h_disp,
        away_display_score=a_disp,
        delta_log_lambda_home=round(delta_h, 5),
        delta_log_lambda_away=round(delta_a, 5),
        volatility_boost=round(cliff_points, 2),
        explanation=explanation,
        detail_metrics={
            "home": h_meta,
            "away": a_meta,
            "relative_fatigue_diff_home_minus_away": round(delta_f, 3),
            "fatigue_cliff_points": round(cliff_points, 2),
        },
    )
