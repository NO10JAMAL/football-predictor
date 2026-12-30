"""Integration tests for SQLite persistence, dual-stage SnapshotDiff, post-match review, and offline tuning."""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

import pytest
import yaml

from football_predictor.domain.config_loader import load_model_params
from football_predictor.domain.schemas import (
    CanonicalMatchContext,
    MarketOdds,
    PredictionStage,
    RecentMatch,
    ScheduleFitness,
    TeamContext,
)
from football_predictor.engine.pipeline import PredictionEngine
from football_predictor.pipeline.demo_presets import build_schalke_vs_dortmund_context
from football_predictor.pipeline.reviewer import get_calibration_summary, review_match, tune_model_params
from football_predictor.pipeline.snapshot_diff import compute_snapshot_diff
from football_predictor.storage.sqlite_repo import SQLiteRepository


def test_sqlite_snapshot_diff_captures_late_cup_rotation_and_review_ablation(tmp_path: Path) -> None:
    db_path = tmp_path / "test.db"
    repo = SQLiteRepository(db_path)
    params = load_model_params()
    engine = PredictionEngine(params=params)

    # Snapshot 1: Early pre-match
    ctx_early = build_schalke_vs_dortmund_context(PredictionStage.EARLY_PRE_MATCH)
    rep_early = engine.predict_sync(ctx_early)
    repo.save_prediction(ctx_early, rep_early)

    # Snapshot 2: Lineup confirmed (Dortmund benches Guirassy & Schlotterbeck + odds drift)
    ctx_final = build_schalke_vs_dortmund_context(PredictionStage.LINEUP_CONFIRMED)
    rep_final = engine.predict_sync(ctx_final)

    prev_ctx, prev_rep = repo.get_latest_snapshot(ctx_early.match_uid)  # type: ignore[misc]
    diff = compute_snapshot_diff(prev_ctx, prev_rep, ctx_final, rep_final)
    repo.save_prediction(ctx_final, rep_final)

    # Away win probability must decrease noticeably after resting two core players + odds drift
    assert diff.probability_shift["away"] < -0.04
    driver_dims = {d.dimension for d in diff.top_change_drivers}
    assert "D2_KEY_PLAYERS" in driver_dims
    assert "MARKET_ODDS" in driver_dims

    snaps = repo.list_snapshots_for_match(ctx_early.match_uid)
    assert len(snaps) == 2

    # Post-match review: actual 90m score 0-0 draw!
    review = review_match(repo, match_uid=ctx_early.match_uid, home_goals_90m=0, away_goals_90m=0, params=params)
    assert review.outcome_90m == "D"
    assert review.market_brier_score is not None
    # Because our model boosted draw prob via Tier 3 derby compression + fatigue, it beats raw market odds on 0-0!
    assert review.brier_score < review.market_brier_score
    assert review.brier_skill_score is not None and review.brier_skill_score > 0.0
    assert review.factor_ablation["D4_H2H_AND_DERBY"] > 0.0

    summary = get_calibration_summary(repo, last_n=50)
    assert summary["sample_count"] == 1
    assert summary["avg_brier_skill_score"] > 0.0


def test_offline_no_lookahead_tuning_converges_and_exports_yaml(tmp_path: Path) -> None:
    db_path = tmp_path / "tune.db"
    repo = SQLiteRepository(db_path)
    params = load_model_params()
    engine = PredictionEngine(params=params)

    # Generate 24 chronological synthetic reviewed matches to test Expanding-Window TimeSeriesSplit tuning fast
    base_date = date(2026, 1, 1)
    for i in range(24):
        kd = base_date + timedelta(days=i * 3)
        home_stronger_form = i % 2 == 0
        ctx = CanonicalMatchContext(
            match_uid=f"syn_match_{i:03d}",
            kickoff_date=kd,
            market_odds=MarketOdds(available=True, bookmaker="syn", home_win=2.45, draw=3.30, away_win=2.95),
            home=TeamContext(
                team_id="home_syn",
                display_name="Home Syn",
                club_elo=1700.0,
                recent_matches=[
                    RecentMatch(
                        date=kd - timedelta(days=5),
                        opponent_name="Opp",
                        opponent_elo=1820.0 if home_stronger_form else 1550.0,
                        self_elo_before=1700.0,
                        goals_for=2 if home_stronger_form else 0,
                        goals_against=0 if home_stronger_form else 2,
                    )
                ],
                schedule_fitness=ScheduleFitness(rest_days=6 if home_stronger_form else 3, matches_last_7d=1 if home_stronger_form else 2),
            ),
            away=TeamContext(
                team_id="away_syn",
                display_name="Away Syn",
                club_elo=1690.0,
                schedule_fitness=ScheduleFitness(rest_days=3 if home_stronger_form else 6, matches_last_7d=2 if home_stronger_form else 1),
            ),
        )
        rep = engine.predict_sync(ctx)
        repo.save_prediction(ctx, rep)
        hg, ag = (2, 0) if home_stronger_form else (0, 2)
        review_match(repo, match_uid=ctx.match_uid, home_goals_90m=hg, away_goals_90m=ag, params=params)

    # Enforces min_samples guard properly
    with pytest.raises(ValueError, match="未达到最低调参门槛"):
        tune_model_params(repo, base_params=params, min_samples=100)

    out_yaml = tmp_path / "candidate.yaml"
    res = tune_model_params(repo, base_params=params, min_samples=20, output_path=out_yaml)
    assert res["total_samples"] == 24
    assert res["train_samples"] + res["holdout_samples"] == 24
    assert out_yaml.exists()
    loaded = yaml.safe_load(out_yaml.read_text(encoding="utf-8"))
    assert loaded["version"].endswith("-tuned")
