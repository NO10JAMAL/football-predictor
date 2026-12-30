"""Dixon-Coles bivariate Poisson scoreline matrix, rho feasibility guard, and temperature scaling."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from football_predictor.domain.schemas import OutcomeProbabilities, ScorelineProb


@dataclass(frozen=True)
class DixonColesResult:
    probs: OutcomeProbabilities
    rho_effective: float
    over_2_5_prob: float
    btts_prob: float
    top_scorelines: list[ScorelineProb]
    matrix_0_to_5: list[list[float]]
    full_matrix: np.ndarray


def clamp_rho(
    rho: float,
    lambda_home: float,
    lambda_away: float,
    bounds: tuple[float, float] = (-0.25, 0.05),
) -> float:
    """Clamp Dixon-Coles rho within strict non-negativity feasibility bounds for tau(x, y) > 0."""
    lam_h = max(lambda_home, 1e-4)
    lam_a = max(lambda_away, 1e-4)
    rho_min = -min(abs(bounds[0]), 0.90 / max(lam_h, lam_a, 1.0))
    rho_max = min(bounds[1], 0.90 / max(lam_h * lam_a, 1.0))
    if rho_min > rho_max:
        return 0.0
    return float(max(rho_min, min(rho_max, rho)))


def _tau(x: int, y: int, lam_h: float, lam_a: float, rho: float) -> float:
    if x == 0 and y == 0:
        return 1.0 - lam_h * lam_a * rho
    if x == 0 and y == 1:
        return 1.0 + lam_h * rho
    if x == 1 and y == 0:
        return 1.0 + lam_a * rho
    if x == 1 and y == 1:
        return 1.0 - rho
    return 1.0


_FACT_CACHE: dict[int, np.ndarray] = {}


def _factorials(max_goals: int) -> np.ndarray:
    arr = _FACT_CACHE.get(max_goals)
    if arr is None:
        arr = np.array([math.factorial(g) for g in range(max_goals + 1)], dtype=np.float64)
        _FACT_CACHE[max_goals] = arr
    return arr


def dixon_coles_1x2_ou_fast(
    lambda_home: float,
    lambda_away: float,
    rho: float = -0.06,
    max_goals: int = 8,
    rho_bounds: tuple[float, float] = (-0.25, 0.05),
) -> tuple[float, float, float, float]:
    """Pure-NumPy fast path returning (p_home, p_draw, p_away, p_over_2_5) without Pydantic overhead."""
    lam_h = max(float(lambda_home), 0.05)
    lam_a = max(float(lambda_away), 0.05)
    rho_eff = clamp_rho(rho, lam_h, lam_a, rho_bounds)

    goals = np.arange(max_goals + 1)
    fact = _factorials(max_goals)
    p_h = np.exp(-lam_h) * (lam_h**goals) / fact
    p_a = np.exp(-lam_a) * (lam_a**goals) / fact
    mat = np.outer(p_h, p_a)

    mat[0, 0] *= max(0.0, 1.0 - lam_h * lam_a * rho_eff)
    mat[0, 1] *= max(0.0, 1.0 + lam_h * rho_eff)
    mat[1, 0] *= max(0.0, 1.0 + lam_a * rho_eff)
    mat[1, 1] *= max(0.0, 1.0 - rho_eff)

    total = float(mat.sum())
    if total > 0.0:
        mat /= total

    home_p = float(np.tril(mat, k=-1).sum())
    draw_p = float(np.trace(mat))
    away_p = float(np.triu(mat, k=1).sum())
    # P(X + Y <= 2) = (0,0)+(0,1)+(1,0)+(0,2)+(1,1)+(2,0)
    under_2_5 = float(mat[0, 0] + mat[0, 1] + mat[1, 0] + mat[0, 2] + mat[1, 1] + mat[2, 0])
    return home_p, draw_p, away_p, max(0.0, min(1.0, 1.0 - under_2_5))


def compute_dixon_coles(
    lambda_home: float,
    lambda_away: float,
    rho: float = -0.06,
    max_goals: int = 8,
    rho_bounds: tuple[float, float] = (-0.25, 0.05),
) -> DixonColesResult:
    """Compute normalized Dixon-Coles scoreline matrix and derived market probabilities."""
    lam_h = max(float(lambda_home), 0.05)
    lam_a = max(float(lambda_away), 0.05)
    rho_eff = clamp_rho(rho, lam_h, lam_a, rho_bounds)

    goals = np.arange(max_goals + 1)
    fact = np.array([math.factorial(int(g)) for g in goals], dtype=np.float64)
    p_h_vec = np.exp(-lam_h) * (lam_h**goals) / fact
    p_a_vec = np.exp(-lam_a) * (lam_a**goals) / fact

    mat = np.outer(p_h_vec, p_a_vec)
    for x in (0, 1):
        for y in (0, 1):
            mat[x, y] *= max(0.0, _tau(x, y, lam_h, lam_a, rho_eff))

    total = float(mat.sum())
    if total <= 0.0:
        mat = np.outer(p_h_vec, p_a_vec)
        mat /= float(mat.sum())
    else:
        mat /= total

    home_prob = float(np.tril(mat, k=-1).sum())  # x > y (row index > col index)
    draw_prob = float(np.trace(mat))
    away_prob = float(np.triu(mat, k=1).sum())  # x < y

    # Renormalize defensively for floating point precision
    s = home_prob + draw_prob + away_prob
    home_prob /= s
    draw_prob /= s
    away_prob /= s

    over_2_5 = 0.0
    btts = 0.0
    scorelines: list[ScorelineProb] = []
    for x in range(max_goals + 1):
        for y in range(max_goals + 1):
            p = float(mat[x, y])
            if x + y >= 3:
                over_2_5 += p
            if x >= 1 and y >= 1:
                btts += p
            scorelines.append(ScorelineProb(score=f"{x}-{y}", home_goals=x, away_goals=y, prob=round(p, 5)))

    scorelines.sort(key=lambda item: item.prob, reverse=True)
    sub_size = min(6, max_goals + 1)
    matrix_0_to_5 = [[round(float(mat[x, y]), 5) for y in range(sub_size)] for x in range(sub_size)]

    return DixonColesResult(
        probs=OutcomeProbabilities(
            home=home_prob,
            draw=draw_prob,
            away=away_prob,
        ),
        rho_effective=rho_eff,
        over_2_5_prob=over_2_5,
        btts_prob=btts,
        top_scorelines=scorelines[:5],
        matrix_0_to_5=matrix_0_to_5,
        full_matrix=mat,
    )


def apply_temperature_scaling(probs: OutcomeProbabilities, tau: float) -> OutcomeProbabilities:
    """Apply entropy temperature scaling (tau > 1 flattens extreme confidence under high-pressure catalysts)."""
    if tau <= 1.0 + 1e-6:
        return probs
    eps = 1e-9
    vals = [
        max(probs.home, eps) ** (1.0 / tau),
        max(probs.draw, eps) ** (1.0 / tau),
        max(probs.away, eps) ** (1.0 / tau),
    ]
    total = sum(vals)
    return OutcomeProbabilities(
        home=round(vals[0] / total, 5),
        draw=round(vals[1] / total, 5),
        away=round(vals[2] / total, 5),
    )
