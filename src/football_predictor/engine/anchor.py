"""Prior anchor computation: Power-method de-vigged market odds lambda solver & ClubElo fallback."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.optimize import brentq, minimize

from football_predictor.domain.schemas import (
    AnchorSource,
    CanonicalMatchContext,
    OutcomeProbabilities,
)
from football_predictor.engine.dixon_coles import compute_dixon_coles, dixon_coles_1x2_ou_fast


@dataclass(frozen=True)
class AnchorResult:
    source: AnchorSource
    lambda_home: float
    lambda_away: float
    rho_base: float
    market_probs: OutcomeProbabilities | None
    anchor_probs: OutcomeProbabilities


def devig_power_method(odds: list[float]) -> list[float]:
    """Remove bookmaker overround using Power Method: sum((1 / O_i)^k) = 1."""
    inv = [1.0 / o for o in odds]
    raw_sum = sum(inv)
    if raw_sum <= 1.0 + 1e-9:
        return [x / raw_sum for x in inv]

    def objective(k: float) -> float:
        return sum(x**k for x in inv) - 1.0

    try:
        k_star = float(brentq(objective, 1.0, 20.0, xtol=1e-9))
        probs = [x**k_star for x in inv]
    except ValueError:
        probs = [x / raw_sum for x in inv]

    total = sum(probs)
    return [p / total for p in probs]


def solve_implied_lambdas(
    p_mkt: OutcomeProbabilities,
    over_2_5_prob: float | None,
    avg_goals: float,
    rho0: float = -0.06,
    ou_weight: float = 0.40,
    max_goals: int = 8,
    rho_bounds: tuple[float, float] = (-0.25, 0.05),
) -> tuple[float, float]:
    """Invert market 1X2 (+ optional Over/Under 2.5) probabilities into Dixon-Coles (lambda_H, lambda_A)."""
    target_vec = np.array([p_mkt.home, p_mkt.draw, p_mkt.away], dtype=np.float64)
    target_vec = np.clip(target_vec, 1e-6, 1.0)
    target_vec /= target_vec.sum()

    def loss(log_lambdas: np.ndarray) -> float:
        lh = float(math.exp(log_lambdas[0]))
        la = float(math.exp(log_lambdas[1]))
        ph, pd, pa, p_o25 = dixon_coles_1x2_ou_fast(lh, la, rho=rho0, max_goals=max_goals, rho_bounds=rho_bounds)
        pred_vec = np.array([ph, pd, pa], dtype=np.float64)
        pred_vec = np.clip(pred_vec, 1e-9, 1.0)
        kl = float(np.sum(target_vec * np.log(target_vec / pred_vec)))

        if over_2_5_prob is not None:
            goal_penalty = ou_weight * ((p_o25 - over_2_5_prob) ** 2)
        else:
            # Soft total-goal regularization toward competition average when O/U 2.5 odds are unavailable
            goal_penalty = 0.03 * (((lh + la) - avg_goals) ** 2)
        return kl + goal_penalty

    # Smart initial guess proportional to win odds balance
    ratio = max(0.25, min(4.0, (p_mkt.home + 0.5 * p_mkt.draw) / max(p_mkt.away + 0.5 * p_mkt.draw, 0.05)))
    init_lh = avg_goals * ratio / (1.0 + ratio)
    init_la = avg_goals / (1.0 + ratio)
    x0 = np.array([math.log(max(init_lh, 0.2)), math.log(max(init_la, 0.2))], dtype=np.float64)

    res = minimize(
        loss,
        x0=x0,
        method="L-BFGS-B",
        bounds=[(math.log(0.15), math.log(5.0)), (math.log(0.15), math.log(5.0))],
        options={"ftol": 1e-10, "maxiter": 200},
    )
    lh_opt = float(math.exp(res.x[0]))
    la_opt = float(math.exp(res.x[1]))
    return round(lh_opt, 5), round(la_opt, 5)


def compute_clubelo_lambdas(
    home_elo: float,
    away_elo: float,
    avg_goals: float,
    is_derby: bool,
    neutral_venue: bool,
    anchor_cfg: dict[str, Any],
) -> tuple[float, float]:
    """Compute cross-tier baseline lambdas from ClubElo differential and venue advantage."""
    fb_cfg = anchor_cfg.get("clubelo_fallback", {})
    if neutral_venue:
        hfa = 0.0
    elif is_derby:
        hfa = float(fb_cfg.get("derby_home_advantage_elo", 55.0))
    else:
        hfa = float(fb_cfg.get("home_field_advantage_elo", 65.0))

    gamma = float(fb_cfg.get("elo_to_lambda_gamma", 0.55))
    delta_elo = (home_elo + hfa) - away_elo
    half_goals = avg_goals / 2.0
    lh = half_goals * math.exp(gamma * (delta_elo / 400.0))
    la = half_goals * math.exp(-gamma * (delta_elo / 400.0))
    lh = max(0.20, min(4.80, lh))
    la = max(0.20, min(4.80, la))
    return round(lh, 5), round(la, 5)


def compute_anchor(
    ctx: CanonicalMatchContext,
    params: dict[str, Any],
    effective_derby_tier: int | None = None,
) -> AnchorResult:
    """Compute prior anchor from de-vigged market odds if available, otherwise fall back to ClubElo."""
    anchor_cfg = params.get("anchor", {})
    guard_cfg = params.get("global_guardrails", {})
    rho0 = float(anchor_cfg.get("default_rho", -0.06))
    rho_bounds_raw = anchor_cfg.get("rho_bounds", [-0.25, 0.05])
    rho_bounds = (float(rho_bounds_raw[0]), float(rho_bounds_raw[1]))
    max_goals = int(guard_cfg.get("max_goals_matrix", 8))
    avg_goals = float(ctx.competition.avg_goals_per_match or anchor_cfg.get("default_avg_goals", 2.65))
    ou_weight = float(anchor_cfg.get("over_under_fit_weight", 0.40))

    odds = ctx.market_odds
    if odds.available and odds.home_win and odds.draw and odds.away_win:
        p_h, p_d, p_a = devig_power_method([odds.home_win, odds.draw, odds.away_win])
        market_probs = OutcomeProbabilities(home=round(p_h, 5), draw=round(p_d, 5), away=round(p_a, 5))

        over_2_5_prob: float | None = None
        if odds.over_2_5 and odds.under_2_5:
            p_over, _ = devig_power_method([odds.over_2_5, odds.under_2_5])
            over_2_5_prob = p_over

        lh, la = solve_implied_lambdas(
            p_mkt=market_probs,
            over_2_5_prob=over_2_5_prob,
            avg_goals=avg_goals,
            rho0=rho0,
            ou_weight=ou_weight,
            max_goals=max_goals,
            rho_bounds=rho_bounds,
        )
        dc = compute_dixon_coles(lh, la, rho=rho0, max_goals=max_goals, rho_bounds=rho_bounds)
        return AnchorResult(
            source=AnchorSource.MARKET_ODDS,
            lambda_home=lh,
            lambda_away=la,
            rho_base=rho0,
            market_probs=market_probs,
            anchor_probs=dc.probs,
        )

    derby_tier = effective_derby_tier if effective_derby_tier is not None else ctx.h2h_and_rivalry.derby_tier
    lh, la = compute_clubelo_lambdas(
        home_elo=ctx.home.club_elo,
        away_elo=ctx.away.club_elo,
        avg_goals=avg_goals,
        is_derby=derby_tier > 0,
        neutral_venue=ctx.neutral_venue,
        anchor_cfg=anchor_cfg,
    )
    dc = compute_dixon_coles(lh, la, rho=rho0, max_goals=max_goals, rho_bounds=rho_bounds)
    return AnchorResult(
        source=AnchorSource.CLUBELO_FALLBACK,
        lambda_home=lh,
        lambda_away=la,
        rho_base=rho0,
        market_probs=None,
        anchor_probs=dc.probs,
    )
