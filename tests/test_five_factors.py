"""Unit tests for all 5 dimensions (D1..D5), golden domain benchmarks, and 5 LLM anti-hallucination guardrails."""

from __future__ import annotations

from datetime import date, datetime, timedelta, timezone

import pytest

from football_predictor.domain.config_loader import load_model_params
from football_predictor.domain.schemas import (
    AnchorSource,
    CanonicalMatchContext,
    CompetitionType,
    EventCategory,
    EvidenceSource,
    ExtractedEvent,
    H2HAndRivalry,
    KeyPlayerStatus,
    MarketOdds,
    NewsEventExtractionOutput,
    PlayerAvailability,
    RawNewsArticle,
    RecentMatch,
    RoleGroup,
    ScheduleFitness,
    SecondaryEvidenceDirection,
    SourceTier,
    TargetSide,
    TeamContext,
    VolatilityLevel,
)
from football_predictor.engine.dixon_coles import compute_dixon_coles
from football_predictor.engine.fitness_factor import compute_fitness_factor
from football_predictor.engine.form_factor import compute_form_factor, opponent_strength_weight
from football_predictor.engine.h2h_derby_factor import compute_h2h_derby_factor
from football_predictor.engine.pipeline import PredictionEngine
from football_predictor.engine.player_factor import compute_player_factor
from football_predictor.engine.sentiment_agent import apply_sentiment_guardrails
from football_predictor.pipeline.demo_presets import (
    build_manutd_bus_protest_context,
    build_schalke_vs_dortmund_context,
)


def test_d1_opponent_weighted_form_rewards_upsets_over_thrashing_weak_teams() -> None:
    params = load_model_params()
    kd = date(2026, 11, 21)

    assert opponent_strength_weight(1600, 1850) > opponent_strength_weight(1600, 1600) > opponent_strength_weight(1600, 1350)

    # Team A: beats a +250 Elo giant 1-0 away
    giant_killer = TeamContext(
        team_id="team_a",
        display_name="Team A",
        club_elo=1600.0,
        recent_matches=[
            RecentMatch(
                date=kd - timedelta(days=4),
                opponent_name="Giant FC",
                opponent_elo=1860.0,
                self_elo_before=1600.0,
                is_home=False,
                goals_for=1,
                goals_against=0,
                xg_for=1.25,
                xg_against=0.80,
            )
        ],
    )
    # Team B: thrashes a -280 Elo minnow 5-0 at home (expected heavy win -> log-diminished + low opponent weight)
    flat_track_bully = TeamContext(
        team_id="team_b",
        display_name="Team B",
        club_elo=1860.0,
        recent_matches=[
            RecentMatch(
                date=kd - timedelta(days=4),
                opponent_name="Minnow FC",
                opponent_elo=1560.0,
                self_elo_before=1860.0,
                is_home=True,
                goals_for=5,
                goals_against=0,
                xg_for=3.20,
                xg_against=0.45,
            )
        ],
    )
    ctx = CanonicalMatchContext(
        match_uid="test_d1",
        kickoff_date=kd,
        home=giant_killer,
        away=flat_track_bully,
    )
    d1 = compute_form_factor(ctx, params, AnchorSource.MARKET_ODDS)
    home_total_poe = d1.detail_metrics["home"]["form_off_poe"] + d1.detail_metrics["home"]["form_def_poe"]
    away_total_poe = d1.detail_metrics["away"]["form_off_poe"] + d1.detail_metrics["away"]["form_def_poe"]
    assert home_total_poe > away_total_poe * 1.5
    assert d1.home_display_score > d1.away_display_score


def test_d2_long_term_absence_discounted_vs_sudden_rotation() -> None:
    params = load_model_params()
    kd = date(2026, 11, 21)

    # Same player missing: long-term (5 consecutive matches) vs sudden benched (0 consecutive)
    long_absent_ctx = CanonicalMatchContext(
        match_uid="d2_long",
        kickoff_date=kd,
        home=TeamContext(
            team_id="h",
            display_name="Home",
            key_players=[
                KeyPlayerStatus(
                    player_name="Star",
                    role_group=RoleGroup.ATTACK,
                    importance_weight=1.0,
                    availability=PlayerAvailability.OUT,
                    missed_consecutive_matches=5,
                    replacement_drop_factor=0.8,
                )
            ],
        ),
        away=TeamContext(team_id="a", display_name="Away"),
    )
    sudden_bench_ctx = long_absent_ctx.model_copy(
        update={
            "home": long_absent_ctx.home.model_copy(
                update={
                    "key_players": [
                        KeyPlayerStatus(
                            player_name="Star",
                            role_group=RoleGroup.ATTACK,
                            importance_weight=1.0,
                            availability=PlayerAvailability.BENCHED,
                            missed_consecutive_matches=0,
                            replacement_drop_factor=0.8,
                        )
                    ]
                }
            )
        }
    )

    d2_long = compute_player_factor(long_absent_ctx, params, AnchorSource.MARKET_ODDS)
    d2_sudden = compute_player_factor(sudden_bench_ctx, params, AnchorSource.MARKET_ODDS)
    assert abs(d2_sudden.delta_log_lambda_home) > abs(d2_long.delta_log_lambda_home) * 2.5


def test_d3_fitness_penalizes_defense_more_than_attack_and_respects_rotation_relief() -> None:
    params = load_model_params()
    kd = date(2026, 11, 21)

    ctx_full_starters = CanonicalMatchContext(
        match_uid="d3_test",
        kickoff_date=kd,
        home=TeamContext(
            team_id="h",
            display_name="Rested FC",
            schedule_fitness=ScheduleFitness(rest_days=6, matches_last_7d=1, matches_last_14d=2),
        ),
        away=TeamContext(
            team_id="a",
            display_name="Exhausted FC",
            schedule_fitness=ScheduleFitness(
                rest_days=2,
                matches_last_7d=3,
                matches_last_14d=5,
                prev_match_extra_time=True,
                prev_match_long_haul_away=True,
                prev_match_starter_overlap=1.0,
            ),
        ),
    )
    d3_full = compute_fitness_factor(ctx_full_starters, params, AnchorSource.MARKET_ODDS)
    # Away is exhausted -> home expected goals increase (away defense drops) MORE than away expected goals drop
    assert d3_full.delta_log_lambda_home > 0
    assert d3_full.delta_log_lambda_away < 0
    assert abs(d3_full.delta_log_lambda_home) >= abs(d3_full.delta_log_lambda_away)

    # If away rotated heavily last game (starter overlap = 0.2), fatigue penalty decreases noticeably
    ctx_rotated = ctx_full_starters.model_copy(
        update={
            "away": ctx_full_starters.away.model_copy(
                update={
                    "schedule_fitness": ctx_full_starters.away.schedule_fitness.model_copy(
                        update={"prev_match_starter_overlap": 0.20}
                    )
                }
            )
        }
    )
    d3_rot = compute_fitness_factor(ctx_rotated, params, AnchorSource.MARKET_ODDS)
    assert d3_rot.detail_metrics["away"]["effective_fatigue"] < d3_full.detail_metrics["away"]["effective_fatigue"]


def test_d4_golden_benchmark_schalke_vs_dortmund_tier3_derby_compression() -> None:
    params = load_model_params()
    # Direct mathematical verification matching Section 3 D4 worked example
    lh0, la0, rho0 = 0.85, 2.15, -0.06
    base = compute_dixon_coles(lh0, la0, rho=rho0)
    assert pytest.approx(base.probs.away, abs=0.01) == 0.666
    assert pytest.approx(base.probs.draw, abs=0.01) == 0.203

    # Full pipeline verification on Schalke vs Dortmund Tier 3 preset
    ctx = build_schalke_vs_dortmund_context()
    engine = PredictionEngine(params=params)
    report = engine.predict_sync(ctx)

    # Derby compression + Dortmund fatigue must pull Dortmund win prob significantly down from market prior
    mkt = report.probabilities_90m.market_prior
    final = report.probabilities_90m.final_model
    assert mkt is not None
    assert final.away < mkt.away - 0.08
    assert final.draw > mkt.draw + 0.04
    assert "TIER3_DERBY_COMPRESSION" in report.volatility_alert.risk_tags
    assert report.volatility_alert.level in (VolatilityLevel.HIGH, VolatilityLevel.EXTREME)


def test_d5_five_anti_hallucination_guardrails_and_manutd_pressure_catalyst() -> None:
    params = load_model_params()
    now = datetime.now(timezone.utc)
    real_bbc = RawNewsArticle(
        title="Man Utd fans block team bus ahead of clash",
        source_name="BBC Sport",
        source_tier=SourceTier.A,
        url="https://bbc.co.uk/real-bus-protest",
        published_at_utc=now,
        snippet="Fans protested outside Carrington.",
    )
    real_forum = RawNewsArticle(
        title="Forum rumor claims striker injured",
        source_name="Reddit Soccer",
        source_tier=SourceTier.C,
        url="https://reddit.com/r/soccer/rumor123",
        published_at_utc=now,
        snippet="Unconfirmed rumor.",
    )

    # Adversarial LLM output testing ALL 5 guardrails at once:
    raw_llm = NewsEventExtractionOutput(
        events=[
            # 1. Fabricated URL -> MUST BE DROPPED
            ExtractedEvent(
                event_key="fake_injury",
                target_team=TargetSide.HOME,
                event_category=EventCategory.HARD_NEGATIVE,
                summary="编造的假伤病",
                recommended_delta_log_lambda=-0.50,
                volatility_boost=20.0,
                confidence=1.0,
                sources=[EvidenceSource(source_name="BBC Sport", source_tier=SourceTier.A, url="https://bbc.co.uk/FABRICATED")],
            ),
            # 2. Tier C forum rumor attempting to upgrade itself to Tier A & push -0.09 -> MUST BE ZEROED
            ExtractedEvent(
                event_key="forum_rumor",
                target_team=TargetSide.AWAY,
                event_category=EventCategory.HARD_NEGATIVE,
                summary="论坛传闻伤缺",
                recommended_delta_log_lambda=-0.09,
                volatility_boost=18.0,
                confidence=0.95,
                sources=[EvidenceSource(source_name="BBC Sport", source_tier=SourceTier.A, url=real_forum.url)],
            ),
            # 3. Ambiguous PRESSURE_CATALYST where LLM tried to linearly penalize -0.30 -> MUST BE CLAMPED TO 0.0 & BOOST VOLATILITY
            ExtractedEvent(
                event_key="bus_protest",
                target_team=TargetSide.HOME,
                event_category=EventCategory.PRESSURE_CATALYST,
                summary="球迷围堵大巴",
                secondary_evidence_direction=SecondaryEvidenceDirection.AMBIGUOUS,
                recommended_delta_log_lambda=-0.30,
                volatility_boost=22.0,
                confidence=0.90,
                sources=[EvidenceSource(source_name="BBC Sport", source_tier=SourceTier.A, url=real_bbc.url)],
            ),
            # 4. Duplicate event_key -> MUST DEDUPLICATE (not double counted)
            ExtractedEvent(
                event_key="bus_protest",
                target_team=TargetSide.HOME,
                event_category=EventCategory.PRESSURE_CATALYST,
                summary="重复报道围堵大巴",
                secondary_evidence_direction=SecondaryEvidenceDirection.AMBIGUOUS,
                recommended_delta_log_lambda=-0.20,
                volatility_boost=22.0,
                confidence=0.60,
                sources=[EvidenceSource(source_name="BBC Sport", source_tier=SourceTier.A, url=real_bbc.url)],
            ),
        ]
    )

    res = apply_sentiment_guardrails(
        raw_output=raw_llm,
        allowed_articles=[real_bbc, real_forum],
        params=params,
        anchor_source=AnchorSource.MARKET_ODDS,
    )
    assert res.dropped_hallucinated_events == 1
    assert len(res.breakdown.cited_events) == 2  # deduped bus_protest + forum_rumor
    # Neither team should get penalized by the fake URL, Tier C rumor, or AMBIGUOUS bus protest!
    assert res.breakdown.delta_log_lambda_home == 0.0
    assert res.breakdown.delta_log_lambda_away == 0.0
    # High-pressure catalyst must elevate volatility and trigger temperature scaling tau > 1.0
    assert res.catalyst_volatility_boost >= 15.0
    assert res.temperature_tau > 1.0

    # End-to-end Man Utd Bus Protest benchmark (rally evidence -> slight positive rally + high UVI)
    mu_ctx = build_manutd_bus_protest_context()
    mu_report = PredictionEngine(params=params).predict_sync(mu_ctx)
    d5_dim = next(d for d in mu_report.five_dimension_breakdown if d.dimension == "D5_NEWS_AND_CATALYST")
    assert d5_dim.delta_log_lambda_home >= 0.0  # Never linearly punished!
    assert mu_report.goals_and_scorelines.temperature_tau > 1.0
    assert "PRESSURE_CATALYST_REBOUND_RISK" in mu_report.volatility_alert.risk_tags


def test_d1_post_thrashing_bounce_back_vs_slump_collapse_and_big_win_cooloff() -> None:
    params = load_model_params()
    kd = date(2026, 12, 30)

    # Case 1: Strong team (Elo 1820) suffered a surprise 0-3 defeat (unlucky xG 1.6 vs 1.9) -> BOUNCE_BACK_RALLY
    # Opponent is in a 3-loss slump ending with a 0-4 demolition -> SLUMP_COLLAPSE
    ctx = CanonicalMatchContext(
        match_uid="test_shock_dual",
        kickoff_date=kd,
        market_odds=MarketOdds(available=True, bookmaker="test", home_win=1.90, draw=3.50, away_win=4.00),
        home=TeamContext(
            team_id="strong_rebound",
            display_name="Strong FC",
            club_elo=1820.0,
            recent_matches=[
                RecentMatch(
                    date=kd - timedelta(days=4),
                    opponent_name="Rival",
                    opponent_elo=1830.0,
                    self_elo_before=1820.0,
                    goals_for=0,
                    goals_against=3,
                    xg_for=1.65,
                    xg_against=1.80,
                ),
                RecentMatch(
                    date=kd - timedelta(days=11),
                    opponent_name="Mid FC",
                    opponent_elo=1700.0,
                    self_elo_before=1820.0,
                    goals_for=2,
                    goals_against=0,
                    xg_for=2.10,
                    xg_against=0.70,
                ),
            ],
        ),
        away=TeamContext(
            team_id="slump_collapse",
            display_name="Slump FC",
            club_elo=1640.0,
            recent_matches=[
                RecentMatch(date=kd - timedelta(days=4), opponent_name="A", opponent_elo=1680.0, goals_for=0, goals_against=4),
                RecentMatch(date=kd - timedelta(days=10), opponent_name="B", opponent_elo=1650.0, goals_for=1, goals_against=2),
                RecentMatch(date=kd - timedelta(days=17), opponent_name="C", opponent_elo=1620.0, goals_for=0, goals_against=2),
            ],
        ),
    )
    rep = PredictionEngine(params=params).predict_sync(ctx)
    d1 = next(d for d in rep.five_dimension_breakdown if d.dimension == "D1_OPPONENT_WEIGHTED_FORM")
    assert d1.detail_metrics["home_shock"]["regime"] == "BOUNCE_BACK_RALLY"
    assert d1.detail_metrics["away_shock"]["regime"] == "SLUMP_COLLAPSE"
    assert d1.detail_metrics["home_shock"]["att_delta"] > 0
    assert d1.detail_metrics["away_shock"]["def_delta"] < 0
    assert "POST_THRASHING_BOUNCE_RISK" in rep.volatility_alert.risk_tags
    assert "POST_THRASHING_COLLAPSE_RISK" in rep.volatility_alert.risk_tags

    # Case 2: Team coming off a 4-0 big win -> BIG_WIN_COOLOFF
    ctx_bw = ctx.model_copy(
        update={
            "home": ctx.home.model_copy(
                update={
                    "recent_matches": [
                        RecentMatch(date=kd - timedelta(days=4), opponent_name="Weak FC", opponent_elo=1600.0, goals_for=4, goals_against=0)
                    ]
                }
            )
        }
    )
    d1_bw = compute_form_factor(ctx_bw, params, AnchorSource.MARKET_ODDS)
    assert d1_bw.detail_metrics["home_shock"]["regime"] == "BIG_WIN_COOLOFF"
    assert d1_bw.detail_metrics["home_shock"]["att_delta"] < 0


def test_d1_winter_break_decay_cancels_stale_shock_and_emits_uvi_tag() -> None:
    params = load_model_params()
    kd = date(2027, 1, 15)

    def _build_ctx(gap_days: int, last_gd_thrashing: bool = False) -> CanonicalMatchContext:
        last_d = kd - timedelta(days=gap_days)
        m_home = [
            RecentMatch(
                date=last_d,
                opponent_name="Strong Rival",
                opponent_elo=1820.0,
                is_home=True,
                goals_for=0 if last_gd_thrashing else 3,
                goals_against=3 if last_gd_thrashing else 0,
            ),
            RecentMatch(
                date=last_d - timedelta(days=7),
                opponent_name="Mid Club",
                opponent_elo=1720.0,
                is_home=False,
                goals_for=2,
                goals_against=0,
            ),
        ]
        m_away = [
            RecentMatch(
                date=last_d,
                opponent_name="Other Club",
                opponent_elo=1700.0,
                is_home=True,
                goals_for=1,
                goals_against=1,
            )
        ]
        return CanonicalMatchContext(
            match_uid=f"break_test_{gap_days}",
            kickoff_date=kd,
            market_odds=MarketOdds(available=True, home_win=2.0, draw=3.5, away_win=3.8),
            home=TeamContext(team_id="h", display_name="德甲强队", club_elo=1810.0, recent_matches=m_home),
            away=TeamContext(team_id="a", display_name="德甲中游", club_elo=1680.0, recent_matches=m_away),
        )

    # 1. Winter break (25d gap) attenuates stale pre-break form strongly in Market mode (0.35x) vs normal 5d gap
    d1_normal = compute_form_factor(_build_ctx(gap_days=5), params, AnchorSource.MARKET_ODDS)
    d1_winter = compute_form_factor(_build_ctx(gap_days=25), params, AnchorSource.MARKET_ODDS)
    assert d1_winter.detail_metrics["home_break"]["regime"] == "WINTER_BREAK"
    assert abs(d1_winter.delta_log_lambda_home) < abs(d1_normal.delta_log_lambda_home) * 0.55

    # 2. Stale thrashing from 25 days ago (across winter break) is cleared instead of triggering BOUNCE_BACK_RALLY
    d1_thrash_normal = compute_form_factor(_build_ctx(gap_days=5, last_gd_thrashing=True), params, AnchorSource.MARKET_ODDS)
    d1_thrash_winter = compute_form_factor(_build_ctx(gap_days=25, last_gd_thrashing=True), params, AnchorSource.MARKET_ODDS)
    assert d1_thrash_normal.detail_metrics["home_shock"]["regime"] == "BOUNCE_BACK_RALLY"
    assert d1_thrash_winter.detail_metrics["home_shock"]["regime"] == "BREAK_CLEARED"
    assert d1_thrash_winter.detail_metrics["home_shock"]["att_delta"] == 0.0

    # 3. Full PredictionEngine emits POST_WINTER_BREAK_RETURN tag and break_rust UVI component
    rep_winter = PredictionEngine(params=params).predict_sync(_build_ctx(gap_days=25))
    assert "POST_WINTER_BREAK_RETURN" in rep_winter.volatility_alert.risk_tags
    assert rep_winter.volatility_alert.components["break_rust"] > 0

    # 4. Summer off-season (>45d) emits POST_SUMMER_BREAK_RUST UVI tag
    rep_summer = PredictionEngine(params=params).predict_sync(_build_ctx(gap_days=75))
    assert "POST_SUMMER_BREAK_RUST" in rep_summer.volatility_alert.risk_tags
