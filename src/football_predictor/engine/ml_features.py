"""Zero-skew feature extractor shared identically between offline ML training/backtest and live inference.

Every feature is derived strictly from pre-match fields in `CanonicalMatchContext` so there is
zero training-serving skew and zero lookahead leakage.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from football_predictor.domain.schemas import (
    AnchorSource,
    CanonicalMatchContext,
    CompetitionType,
    OutcomeProbabilities,
    RecentMatch,
)
from football_predictor.engine.anchor import compute_clubelo_lambdas, devig_power_method, solve_implied_lambdas
from football_predictor.engine.dixon_coles import dixon_coles_1x2_ou_fast
from football_predictor.engine.fitness_factor import compute_fitness_factor
from football_predictor.engine.form_factor import compute_form_factor
from football_predictor.engine.h2h_derby_factor import compute_h2h_derby_factor

FUNDAMENTAL_FEATURE_NAMES: tuple[str, ...] = (
    # Rating / venue / competition context (9)
    "home_elo",
    "away_elo",
    "elo_diff",
    "abs_elo_diff",
    "elo_sum",
    "is_neutral",
    "comp_avg_goals",
    "is_tier1",
    "elo_expected_home",
    # D1 opponent-weighted form & rolling recent stats (19)
    "d1_home_off",
    "d1_home_def",
    "d1_away_off",
    "d1_away_def",
    "d1_net_diff",
    "home_gf_avg",
    "home_ga_avg",
    "away_gf_avg",
    "away_ga_avg",
    "home_xgf_avg",
    "home_xga_avg",
    "away_xgf_avg",
    "away_xga_avg",
    "home_xg_luck",
    "away_xg_luck",
    "home_ppg_recent",
    "away_ppg_recent",
    "home_venue_gd_avg",
    "away_venue_gd_avg",
    # Post-thrashing psychological shock & streak (5)
    "home_last_gd",
    "away_last_gd",
    "home_losing_streak",
    "away_losing_streak",
    "shock_delta_diff",
    # D3 schedule fitness & congestion (6)
    "home_rest_days",
    "away_rest_days",
    "rest_days_diff",
    "home_m14d",
    "away_m14d",
    "d3_fatigue_diff",
    # D4 H2H & derby rivalry (3)
    "derby_tier",
    "d4_h2h_shrunk",
    "h2h_count",
)

MARKET_ONLY_FEATURE_NAMES: tuple[str, ...] = (
    "mkt_p_h",
    "mkt_p_d",
    "mkt_p_a",
    "mkt_logit_ha",
    "mkt_logit_d",
    "mkt_entropy",
    "mkt_overround",
    "mkt_over_2_5",
    "has_ou_2_5",
    "mkt_lam_h",
    "mkt_lam_a",
    "mkt_lam_sum",
    "elo_vs_mkt_h",
    "elo_vs_mkt_a",
)

MARKET_FEATURE_NAMES: tuple[str, ...] = FUNDAMENTAL_FEATURE_NAMES + MARKET_ONLY_FEATURE_NAMES


def _rolling_team_stats(
    matches: list[RecentMatch],
    venue_is_home: bool,
    gamma: float = 0.78,
) -> dict[str, float]:
    """Compute recency-weighted pre-match stats from recent matches (latest-first or chronological safe)."""
    if not matches:
        return {
            "gf": 1.30,
            "ga": 1.30,
            "xgf": 1.30,
            "xga": 1.30,
            "ppg": 1.35,
            "venue_gd": 0.0,
            "last_gd": 0.0,
            "losing_streak": 0.0,
        }

    ordered = sorted(matches, key=lambda m: m.date, reverse=True)[:8]
    w_sum = 0.0
    gf_s = ga_s = xgf_s = xga_s = pts_s = 0.0
    v_w_sum = 0.0
    v_gd_s = 0.0

    for i, m in enumerate(ordered):
        w = gamma**i
        w_sum += w
        gf = float(m.goals_for)
        ga = float(m.goals_against)
        xgf = float(m.xg_for) if m.xg_for is not None else gf
        xga = float(m.xg_against) if m.xg_against is not None else ga
        pts = 3.0 if m.goals_for > m.goals_against else (1.0 if m.goals_for == m.goals_against else 0.0)

        gf_s += w * gf
        ga_s += w * ga
        xgf_s += w * xgf
        xga_s += w * xga
        pts_s += w * pts

        if m.is_home == venue_is_home:
            v_w_sum += w
            v_gd_s += w * (gf - ga)

    gf_avg = gf_s / w_sum
    ga_avg = ga_s / w_sum
    xgf_avg = xgf_s / w_sum
    xga_avg = xga_s / w_sum
    ppg_avg = pts_s / w_sum
    venue_gd = (v_gd_s / v_w_sum) if v_w_sum > 0.0 else (gf_avg - ga_avg)

    last_gd = max(-5.0, min(5.0, float(ordered[0].goals_for - ordered[0].goals_against)))
    losing_streak = 0
    for m in ordered:
        if m.goals_for < m.goals_against:
            losing_streak += 1
        else:
            break

    return {
        "gf": gf_avg,
        "ga": ga_avg,
        "xgf": xgf_avg,
        "xga": xga_avg,
        "ppg": ppg_avg,
        "venue_gd": venue_gd,
        "last_gd": last_gd,
        "losing_streak": float(min(5, losing_streak)),
    }


def extract_feature_dict(
    ctx: CanonicalMatchContext,
    params: dict[str, Any],
    precomputed_market_probs: OutcomeProbabilities | None = None,
    precomputed_market_lambdas: tuple[float, float] | None = None,
    precomputed_market_over_2_5: float | None = None,
) -> dict[str, float]:
    """Extract full 56-feature dictionary (42 fundamental + 14 market) strictly from CanonicalMatchContext."""
    anchor_cfg = params.get("anchor", {})
    fb_cfg = anchor_cfg.get("clubelo_fallback", {})
    rho0 = float(anchor_cfg.get("default_rho", -0.11))
    ou_weight = float(anchor_cfg.get("over_under_fit_weight", 0.40))
    avg_goals = float(ctx.competition.avg_goals_per_match or anchor_cfg.get("default_avg_goals", 2.65))
    hfa = 0.0 if ctx.neutral_venue else float(fb_cfg.get("home_field_advantage_elo", 54.0))

    home_elo = float(ctx.home.club_elo)
    away_elo = float(ctx.away.club_elo)
    elo_diff = home_elo - away_elo
    elo_exp_h = 1.0 / (1.0 + 10.0 ** (-((home_elo + hfa) - away_elo) / 400.0))

    # Fundamental Dixon-Coles anchor probs (used ONLY for elo_vs_mkt discrepancy, not leaked as DC residual)
    fb_lh, fb_la = compute_clubelo_lambdas(
        home_elo=home_elo,
        away_elo=away_elo,
        avg_goals=avg_goals,
        is_derby=ctx.h2h_and_rivalry.derby_tier > 0,
        neutral_venue=ctx.neutral_venue,
        anchor_cfg=anchor_cfg,
    )
    elo_ph, _elo_pd, elo_pa, elo_o25 = dixon_coles_1x2_ou_fast(fb_lh, fb_la, rho=rho0)

    # D1 opponent-weighted form & shock (mode-independent raw signals)
    d1 = compute_form_factor(ctx, params, AnchorSource.MARKET_ODDS)
    d1_h = d1.detail_metrics.get("home", {})
    d1_a = d1.detail_metrics.get("away", {})
    d1_h_off = float(d1_h.get("form_off_poe", 0.0) or 0.0)
    d1_h_def = float(d1_h.get("form_def_poe", 0.0) or 0.0)
    d1_a_off = float(d1_a.get("form_off_poe", 0.0) or 0.0)
    d1_a_def = float(d1_a.get("form_def_poe", 0.0) or 0.0)
    shock_h = float((d1_h.get("shock") or {}).get("delta", 0.0) or 0.0)
    shock_a = float((d1_a.get("shock") or {}).get("delta", 0.0) or 0.0)

    # Rolling recent goals / xG / PPG / venue GD
    hs = _rolling_team_stats(ctx.home.recent_matches, venue_is_home=True)
    as_ = _rolling_team_stats(ctx.away.recent_matches, venue_is_home=False)

    # D3 schedule fitness
    d3 = compute_fitness_factor(ctx, params, AnchorSource.MARKET_ODDS)
    d3_h_fat = float(d3.detail_metrics.get("home", {}).get("effective_fatigue", 0.0) or 0.0)
    d3_a_fat = float(d3.detail_metrics.get("away", {}).get("effective_fatigue", 0.0) or 0.0)
    sf_h = ctx.home.schedule_fitness
    sf_a = ctx.away.schedule_fitness
    h_rest = float(max(2, min(14, sf_h.rest_days))) if (sf_h.data_available and sf_h.rest_days is not None) else 7.0
    a_rest = float(max(2, min(14, sf_a.rest_days))) if (sf_a.data_available and sf_a.rest_days is not None) else 7.0
    h_m14 = float(sf_h.matches_last_14d) if (sf_h.data_available and sf_h.matches_last_14d is not None) else 2.0
    a_m14 = float(sf_a.matches_last_14d) if (sf_a.data_available and sf_a.matches_last_14d is not None) else 2.0

    # D4 H2H & derby
    d4, _, _, _ = compute_h2h_derby_factor(ctx, params)
    n_h2h = int(d4.detail_metrics.get("h2h_valid_matches", 0) or 0)
    avg_poe = float(d4.detail_metrics.get("h2h_avg_poe", 0.0) or 0.0)
    shrink_k = float(params.get("dimensions", {}).get("d4_h2h_and_derby", {}).get("bayesian_shrinkage_k", 4.0))
    d4_shrunk = (n_h2h / (n_h2h + shrink_k)) * avg_poe if n_h2h > 0 else 0.0

    is_tier1 = 1.0 if ctx.competition.type in (CompetitionType.LEAGUE_TIER1, CompetitionType.UCL) else 0.0

    feats: dict[str, float] = {
        "home_elo": home_elo,
        "away_elo": away_elo,
        "elo_diff": elo_diff,
        "abs_elo_diff": abs(elo_diff),
        "elo_sum": home_elo + away_elo,
        "is_neutral": 1.0 if ctx.neutral_venue else 0.0,
        "comp_avg_goals": avg_goals,
        "is_tier1": is_tier1,
        "elo_expected_home": elo_exp_h,
        "d1_home_off": d1_h_off,
        "d1_home_def": d1_h_def,
        "d1_away_off": d1_a_off,
        "d1_away_def": d1_a_def,
        "d1_net_diff": (d1_h_off + d1_h_def) - (d1_a_off + d1_a_def),
        "home_gf_avg": hs["gf"],
        "home_ga_avg": hs["ga"],
        "away_gf_avg": as_["gf"],
        "away_ga_avg": as_["ga"],
        "home_xgf_avg": hs["xgf"],
        "home_xga_avg": hs["xga"],
        "away_xgf_avg": as_["xgf"],
        "away_xga_avg": as_["xga"],
        "home_xg_luck": hs["gf"] - hs["xgf"],
        "away_xg_luck": as_["gf"] - as_["xgf"],
        "home_ppg_recent": hs["ppg"],
        "away_ppg_recent": as_["ppg"],
        "home_venue_gd_avg": hs["venue_gd"],
        "away_venue_gd_avg": as_["venue_gd"],
        "home_last_gd": hs["last_gd"],
        "away_last_gd": as_["last_gd"],
        "home_losing_streak": hs["losing_streak"],
        "away_losing_streak": as_["losing_streak"],
        "shock_delta_diff": shock_h - shock_a,
        "home_rest_days": h_rest,
        "away_rest_days": a_rest,
        "rest_days_diff": h_rest - a_rest,
        "home_m14d": h_m14,
        "away_m14d": a_m14,
        "d3_fatigue_diff": d3_h_fat - d3_a_fat,
        "derby_tier": float(ctx.h2h_and_rivalry.derby_tier),
        "d4_h2h_shrunk": d4_shrunk,
        "h2h_count": float(min(8, n_h2h)),
    }

    # Market features (populated cleanly whenever market odds are available)
    odds = ctx.market_odds
    if odds.available and odds.home_win and odds.draw and odds.away_win:
        if precomputed_market_probs is not None:
            ph, pd, pa = precomputed_market_probs.home, precomputed_market_probs.draw, precomputed_market_probs.away
        else:
            ph, pd, pa = devig_power_method([odds.home_win, odds.draw, odds.away_win])
        ph = max(1e-4, min(1.0 - 1e-4, float(ph)))
        pd = max(1e-4, min(1.0 - 1e-4, float(pd)))
        pa = max(1e-4, min(1.0 - 1e-4, float(pa)))
        s = ph + pd + pa
        ph, pd, pa = ph / s, pd / s, pa / s

        overround = max(0.0, (1.0 / odds.home_win) + (1.0 / odds.draw) + (1.0 / odds.away_win) - 1.0)
        if precomputed_market_over_2_5 is not None:
            p_o25 = float(precomputed_market_over_2_5)
            has_ou = 1.0
        elif odds.over_2_5 and odds.under_2_5:
            p_o25, _ = devig_power_method([odds.over_2_5, odds.under_2_5])
            has_ou = 1.0
        else:
            p_o25 = float(elo_o25)
            has_ou = 0.0

        if precomputed_market_lambdas is not None:
            mlh, mla = precomputed_market_lambdas
        else:
            mlh, mla = solve_implied_lambdas(
                OutcomeProbabilities(home=ph, draw=pd, away=pa),
                over_2_5_prob=p_o25 if has_ou > 0.5 else None,
                avg_goals=avg_goals,
                rho0=rho0,
                ou_weight=ou_weight,
            )

        entropy = -(ph * math.log(ph) + pd * math.log(pd) + pa * math.log(pa))
        feats.update(
            {
                "mkt_p_h": ph,
                "mkt_p_d": pd,
                "mkt_p_a": pa,
                "mkt_logit_ha": math.log(ph / pa),
                "mkt_logit_d": math.log(pd / max(1e-4, 1.0 - pd)),
                "mkt_entropy": entropy,
                "mkt_overround": overround,
                "mkt_over_2_5": p_o25,
                "has_ou_2_5": has_ou,
                "mkt_lam_h": float(mlh),
                "mkt_lam_a": float(mla),
                "mkt_lam_sum": float(mlh + mla),
                "elo_vs_mkt_h": float(elo_ph) - ph,
                "elo_vs_mkt_a": float(elo_pa) - pa,
            }
        )
    else:
        feats.update({k: 0.0 for k in MARKET_ONLY_FEATURE_NAMES})

    return feats


def feature_dict_to_vector(feat_dict: dict[str, float], include_market: bool) -> np.ndarray:
    """Convert feature dict to ordered float64 vector matching training columns exactly."""
    names = MARKET_FEATURE_NAMES if include_market else FUNDAMENTAL_FEATURE_NAMES
    return np.array([float(feat_dict.get(k, 0.0)) for k in names], dtype=np.float64)
