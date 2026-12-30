"""Unit tests for Dixon-Coles matrix, rho feasibility guard, Power de-vigging, and prior anchors."""

from __future__ import annotations

from datetime import date

import pytest

from football_predictor.domain.config_loader import load_model_params
from football_predictor.domain.schemas import (
    AnchorSource,
    CanonicalMatchContext,
    MarketOdds,
    OutcomeProbabilities,
    TeamContext,
)
from football_predictor.engine.anchor import compute_anchor, devig_power_method, solve_implied_lambdas
from football_predictor.engine.dixon_coles import apply_temperature_scaling, clamp_rho, compute_dixon_coles


def test_power_devig_sums_to_one_and_preserves_order() -> None:
    probs = devig_power_method([1.85, 3.70, 4.40])
    assert pytest.approx(sum(probs), abs=1e-6) == 1.0
    assert probs[0] > probs[1] > probs[2] > 0.0


def test_implied_lambda_inversion_matches_market_odds() -> None:
    p_h, p_d, p_a = devig_power_method([2.10, 3.40, 3.60])
    mkt = OutcomeProbabilities(home=p_h, draw=p_d, away=p_a)

    # 1. Pure 1X2 inversion (2 unknowns for 2 independent 1X2 degrees of freedom)
    lh_1x2, la_1x2 = solve_implied_lambdas(mkt, over_2_5_prob=None, avg_goals=2.65, rho0=-0.06)
    dc_1x2 = compute_dixon_coles(lh_1x2, la_1x2, rho=-0.06)
    assert abs(dc_1x2.probs.home - mkt.home) < 0.005
    assert abs(dc_1x2.probs.draw - mkt.draw) < 0.008
    assert abs(dc_1x2.probs.away - mkt.away) < 0.005

    # 2. Joint 1X2 + Over/Under 2.5 inversion (compromise fit across 3 market constraints)
    lh, la = solve_implied_lambdas(mkt, over_2_5_prob=0.50, avg_goals=2.65, rho0=-0.06)
    dc = compute_dixon_coles(lh, la, rho=-0.06)
    assert abs(dc.probs.home - mkt.home) < 0.012
    assert abs(dc.probs.draw - mkt.draw) < 0.015
    assert abs(dc.probs.away - mkt.away) < 0.012
    assert abs(dc.over_2_5_prob - 0.50) < 0.025


def test_dixon_coles_extreme_lambda_rho_guard_non_negative() -> None:
    # Extreme mismatch (e.g. Bayern vs 4th-tier cup side): lambda_home = 5.0 with negative rho = -0.25
    rho_clamped = clamp_rho(-0.25, 5.0, 0.35, bounds=(-0.25, 0.05))
    assert rho_clamped >= -0.90 / 5.0 - 1e-9
    dc = compute_dixon_coles(5.0, 0.35, rho=-0.25)
    assert float(dc.full_matrix.min()) >= 0.0
    assert pytest.approx(dc.probs.home + dc.probs.draw + dc.probs.away, abs=1e-4) == 1.0
    assert dc.probs.home > 0.90


def test_anchor_falls_back_to_clubelo_when_odds_missing() -> None:
    params = load_model_params()
    ctx = CanonicalMatchContext(
        match_uid="test_fallback",
        kickoff_date=date(2026, 11, 21),
        market_odds=MarketOdds(available=False),
        home=TeamContext(team_id="schalke_04", display_name="沙尔克04", club_elo=1525.0),
        away=TeamContext(team_id="borussia_dortmund", display_name="多特蒙德", club_elo=1830.0),
    )
    anchor = compute_anchor(ctx, params)
    assert anchor.source == AnchorSource.CLUBELO_FALLBACK
    assert anchor.market_probs is None
    assert anchor.lambda_away > anchor.lambda_home


def test_temperature_scaling_flattens_extreme_probabilities() -> None:
    sharp = OutcomeProbabilities(home=0.80, draw=0.14, away=0.06)
    flat = apply_temperature_scaling(sharp, tau=1.15)
    assert pytest.approx(flat.home + flat.draw + flat.away, abs=1e-4) == 1.0
    assert flat.home < sharp.home
    assert flat.away > sharp.away
