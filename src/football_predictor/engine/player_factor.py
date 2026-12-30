"""D2: Key Player Form, Availability, and Unexpected Rotation Impact Factor."""

from __future__ import annotations

import math
from typing import Any

from football_predictor.domain.schemas import (
    AnchorSource,
    CanonicalMatchContext,
    DimensionBreakdown,
    PlayerAvailability,
    RoleGroup,
    TeamContext,
)


def _evaluate_team_players(
    team: TeamContext,
    cfg: dict[str, Any],
    anchor_source: AnchorSource,
) -> tuple[float, float, int, dict[str, Any]]:
    top_k = int(cfg.get("top_k_players", 5))
    rating_w = float(cfg.get("rating_weight", 0.65))
    prod_w = float(cfg.get("production_weight", 0.35))
    avail_map: dict[str, float] = cfg.get("availability_penalty", {})
    long_thresh = int(cfg.get("long_term_absence_matches_threshold", 3))
    long_discount = float(cfg.get("long_term_absence_market_discount", 0.70))

    players = sorted(team.key_players, key=lambda p: p.importance_weight, reverse=True)[:top_k]
    if not players:
        return 0.0, 0.0, 0, {"players_evaluated": 0, "absent_core_count": 0, "highlights": []}

    weight_sum = sum(p.importance_weight for p in players) or 1.0
    att_score = 0.0
    def_score = 0.0
    absent_count = 0
    highlights: list[str] = []

    for p in players:
        w = p.importance_weight / weight_sum
        avail_pen = float(avail_map.get(p.availability.value, 0.0))

        if p.availability in (PlayerAvailability.OUT, PlayerAvailability.BENCHED):
            absent_count += 1
            impact = avail_pen * p.replacement_drop_factor
            # Avoid double counting long-term absences already priced into market odds
            if anchor_source == AnchorSource.MARKET_ODDS and p.missed_consecutive_matches >= long_thresh:
                impact *= 1.0 - long_discount
                highlights.append(f"{p.player_name}长期缺阵(第{p.missed_consecutive_matches}场,市场已消化大半)")
            else:
                tag = "临场轮休替补" if p.availability == PlayerAvailability.BENCHED else "伤停缺阵"
                highlights.append(f"{p.player_name}{tag}")
            contribution = impact * 1.4
        elif p.availability == PlayerAvailability.DOUBTFUL:
            impact = avail_pen * p.replacement_drop_factor
            highlights.append(f"{p.player_name}出战成疑")
            contribution = impact * 1.2
        else:
            # Active core player: measure recent form deviation relative to season baseline
            has_rating = p.recent5_avg_rating is not None and p.season_base_rating is not None
            delta_r = (p.recent5_avg_rating - p.season_base_rating) if has_rating else 0.0
            delta_p = 0.0
            if p.role_group in (RoleGroup.ATTACK, RoleGroup.MIDFIELD):
                recent_rate = (p.recent5_ga / 5.0) * 2.0
                season_rate = p.season_ga_per_app * 2.0
                delta_p = math.log1p(recent_rate) - math.log1p(season_rate)

            if has_rating:
                z_p = rating_w * delta_r + prod_w * delta_p
            else:
                z_p = 0.8 * delta_p

            contribution = max(-1.2, min(1.2, z_p))
            if contribution >= 0.25:
                highlights.append(f"{p.player_name}近况火热")
            elif contribution <= -0.25:
                highlights.append(f"{p.player_name}近期低迷")

        if p.role_group == RoleGroup.ATTACK:
            att_score += w * contribution
        elif p.role_group == RoleGroup.DEFENSE:
            def_score += w * contribution
        else:  # MIDFIELD splits impact across attack & defense
            att_score += 0.55 * w * contribution
            def_score += 0.45 * w * contribution

    return att_score, def_score, absent_count, {
        "players_evaluated": len(players),
        "absent_core_count": absent_count,
        "att_score": round(att_score, 4),
        "def_score": round(def_score, 4),
        "highlights": highlights[:4],
    }


def _to_display_score(att_score: float, def_score: float) -> float:
    return round(max(1.5, min(9.8, 6.2 + (att_score + def_score) * 3.8)), 1)


def compute_player_factor(
    ctx: CanonicalMatchContext,
    params: dict[str, Any],
    anchor_source: AnchorSource,
) -> DimensionBreakdown:
    """Compute D2 key player form, absence, and lineup rotation residual."""
    cfg = params.get("dimensions", {}).get("d2_key_players", {})
    beta_att = float(cfg.get("beta_attack_residual", 0.08))
    beta_def = float(cfg.get("beta_defense_residual", 0.08))
    if anchor_source == AnchorSource.CLUBELO_FALLBACK:
        mult = float(cfg.get("beta_full_multiplier", 1.60))
        beta_att *= mult
        beta_def *= mult

    h_att, h_def, h_abs, h_meta = _evaluate_team_players(ctx.home, cfg, anchor_source)
    a_att, a_def, a_abs, a_meta = _evaluate_team_players(ctx.away, cfg, anchor_source)

    cap_normal = float(cfg.get("max_abs_residual_normal", 0.14))
    cap_heavy = float(cfg.get("max_abs_residual_heavy_rotation", 0.22))
    cap_h = cap_heavy if (h_abs >= 5 or a_abs >= 5) else cap_normal
    cap_a = cap_heavy if (h_abs >= 5 or a_abs >= 5) else cap_normal

    # Own attacking core boosts own lambda; opponent defensive core absence boosts own lambda
    delta_h = max(-cap_h, min(cap_h, beta_att * h_att - beta_def * a_def))
    delta_a = max(-cap_a, min(cap_a, beta_att * a_att - beta_def * h_def))

    if h_meta["players_evaluated"] == 0 and a_meta["players_evaluated"] == 0:
        explanation = "未获取到核心球员明细，D2 维度已降级为中性（0 残差）。"
    else:
        h_hl = "、".join(h_meta["highlights"]) if h_meta["highlights"] else "核心基本齐整且状态平稳"
        a_hl = "、".join(a_meta["highlights"]) if a_meta["highlights"] else "核心基本齐整且状态平稳"
        explanation = f"{ctx.home.display_name}：{h_hl}；{ctx.away.display_name}：{a_hl}。"

    return DimensionBreakdown(
        dimension="D2_KEY_PLAYERS",
        label="核心球员状态与可用性",
        home_display_score=_to_display_score(h_att, h_def),
        away_display_score=_to_display_score(a_att, a_def),
        delta_log_lambda_home=round(delta_h, 5),
        delta_log_lambda_away=round(delta_a, 5),
        explanation=explanation,
        detail_metrics={"home": h_meta, "away": a_meta},
    )
