"""Local SQLite persistence for matches, snapshots, factor breakdowns, evidence, reviews, and API TTL cache."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from football_predictor.domain.schemas import (
    CanonicalMatchContext,
    PostMatchReviewRecord,
    PredictionReport,
)

SCHEMA_SQL = """
PRAGMA foreign_keys = ON;
PRAGMA journal_mode = WAL;

CREATE TABLE IF NOT EXISTS matches (
    match_uid TEXT PRIMARY KEY,
    home_team_id TEXT NOT NULL,
    home_team_name TEXT NOT NULL,
    away_team_id TEXT NOT NULL,
    away_team_name TEXT NOT NULL,
    competition_code TEXT NOT NULL,
    competition_name TEXT NOT NULL,
    competition_type TEXT NOT NULL,
    kickoff_date TEXT NOT NULL,
    derby_tier INTEGER NOT NULL DEFAULT 0,
    updated_at_utc TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS prediction_snapshots (
    snapshot_id TEXT PRIMARY KEY,
    match_uid TEXT NOT NULL,
    stage TEXT NOT NULL,
    created_at_utc TEXT NOT NULL,
    anchor_source TEXT NOT NULL,
    prob_home REAL NOT NULL,
    prob_draw REAL NOT NULL,
    prob_away REAL NOT NULL,
    market_prob_home REAL,
    market_prob_draw REAL,
    market_prob_away REAL,
    lambda_home REAL NOT NULL,
    lambda_away REAL NOT NULL,
    dixon_coles_rho REAL NOT NULL,
    uvi_score INTEGER NOT NULL,
    data_completeness_grade TEXT NOT NULL,
    params_version TEXT NOT NULL,
    raw_context_json TEXT NOT NULL,
    report_json TEXT NOT NULL,
    FOREIGN KEY (match_uid) REFERENCES matches(match_uid)
);

CREATE INDEX IF NOT EXISTS idx_snapshots_match_time
    ON prediction_snapshots(match_uid, created_at_utc DESC);

CREATE TABLE IF NOT EXISTS factor_breakdowns (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    snapshot_id TEXT NOT NULL,
    dimension_code TEXT NOT NULL,
    home_score REAL NOT NULL,
    away_score REAL NOT NULL,
    delta_log_lambda_home REAL NOT NULL,
    delta_log_lambda_away REAL NOT NULL,
    delta_rho REAL NOT NULL,
    volatility_add REAL NOT NULL,
    detail_metrics_json TEXT NOT NULL,
    FOREIGN KEY (snapshot_id) REFERENCES prediction_snapshots(snapshot_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS evidence_items (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    snapshot_id TEXT NOT NULL,
    dimension_code TEXT NOT NULL,
    event_category TEXT NOT NULL,
    source_name TEXT NOT NULL,
    source_tier TEXT NOT NULL,
    source_url TEXT NOT NULL,
    published_at_utc TEXT,
    excerpt TEXT NOT NULL,
    FOREIGN KEY (snapshot_id) REFERENCES prediction_snapshots(snapshot_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS match_results (
    match_uid TEXT PRIMARY KEY,
    home_goals_90m INTEGER NOT NULL,
    away_goals_90m INTEGER NOT NULL,
    outcome_90m TEXT NOT NULL,
    recorded_at_utc TEXT NOT NULL,
    FOREIGN KEY (match_uid) REFERENCES matches(match_uid)
);

CREATE TABLE IF NOT EXISTS post_match_reviews (
    snapshot_id TEXT PRIMARY KEY,
    match_uid TEXT NOT NULL,
    brier_score REAL NOT NULL,
    log_loss REAL NOT NULL,
    market_brier_score REAL,
    brier_skill_score REAL,
    factor_ablation_json TEXT NOT NULL,
    notes TEXT NOT NULL,
    recorded_at_utc TEXT NOT NULL,
    FOREIGN KEY (snapshot_id) REFERENCES prediction_snapshots(snapshot_id) ON DELETE CASCADE,
    FOREIGN KEY (match_uid) REFERENCES matches(match_uid)
);

CREATE TABLE IF NOT EXISTS api_cache (
    cache_key TEXT PRIMARY KEY,
    payload_json TEXT NOT NULL,
    expires_at_utc TEXT NOT NULL,
    updated_at_utc TEXT NOT NULL
);
"""


class SQLiteRepository:
    """Thread-safe local SQLite repository for all prediction snapshots, reviews, and API cache entries."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=15.0, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(SCHEMA_SQL)

    # ------------------------------------------------------------------
    # Predictions & Snapshots
    # ------------------------------------------------------------------

    def save_prediction(self, ctx: CanonicalMatchContext, report: PredictionReport) -> None:
        now_iso = datetime.now(timezone.utc).isoformat()
        mkt = report.probabilities_90m.market_prior
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO matches (
                    match_uid, home_team_id, home_team_name, away_team_id, away_team_name,
                    competition_code, competition_name, competition_type, kickoff_date, derby_tier, updated_at_utc
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(match_uid) DO UPDATE SET
                    competition_name = excluded.competition_name,
                    derby_tier = MAX(matches.derby_tier, excluded.derby_tier),
                    updated_at_utc = excluded.updated_at_utc
                """,
                (
                    ctx.match_uid,
                    ctx.home.team_id,
                    ctx.home.display_name,
                    ctx.away.team_id,
                    ctx.away.display_name,
                    ctx.competition.code,
                    ctx.competition.name,
                    ctx.competition.type.value,
                    str(ctx.kickoff_date),
                    ctx.h2h_and_rivalry.derby_tier,
                    now_iso,
                ),
            )

            conn.execute(
                """
                INSERT INTO prediction_snapshots (
                    snapshot_id, match_uid, stage, created_at_utc, anchor_source,
                    prob_home, prob_draw, prob_away,
                    market_prob_home, market_prob_draw, market_prob_away,
                    lambda_home, lambda_away, dixon_coles_rho,
                    uvi_score, data_completeness_grade, params_version,
                    raw_context_json, report_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    report.snapshot_id,
                    report.match_uid,
                    report.stage.value,
                    report.created_at_utc.isoformat(),
                    report.anchor_source.value,
                    report.probabilities_90m.final_model.home,
                    report.probabilities_90m.final_model.draw,
                    report.probabilities_90m.final_model.away,
                    mkt.home if mkt else None,
                    mkt.draw if mkt else None,
                    mkt.away if mkt else None,
                    report.goals_and_scorelines.lambda_home,
                    report.goals_and_scorelines.lambda_away,
                    report.goals_and_scorelines.rho,
                    report.volatility_alert.uvi_score,
                    report.data_completeness.grade.value,
                    report.params_version,
                    ctx.model_dump_json(),
                    report.model_dump_json(),
                ),
            )

            for dim in report.five_dimension_breakdown:
                conn.execute(
                    """
                    INSERT INTO factor_breakdowns (
                        snapshot_id, dimension_code, home_score, away_score,
                        delta_log_lambda_home, delta_log_lambda_away, delta_rho,
                        volatility_add, detail_metrics_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        report.snapshot_id,
                        dim.dimension,
                        dim.home_display_score,
                        dim.away_display_score,
                        dim.delta_log_lambda_home,
                        dim.delta_log_lambda_away,
                        dim.delta_rho,
                        dim.volatility_boost,
                        json.dumps(dim.detail_metrics, ensure_ascii=False),
                    ),
                )
                for ev in dim.cited_events:
                    for src in ev.sources:
                        conn.execute(
                            """
                            INSERT INTO evidence_items (
                                snapshot_id, dimension_code, event_category, source_name,
                                source_tier, source_url, published_at_utc, excerpt
                            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                            """,
                            (
                                report.snapshot_id,
                                dim.dimension,
                                ev.event_category.value,
                                src.source_name,
                                src.source_tier.value,
                                src.url,
                                src.published_at_utc.isoformat() if src.published_at_utc else None,
                                src.quote or ev.summary,
                            ),
                        )

    def get_latest_snapshot(
        self, match_uid: str
    ) -> tuple[CanonicalMatchContext, PredictionReport] | None:
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT raw_context_json, report_json
                FROM prediction_snapshots
                WHERE match_uid = ?
                ORDER BY created_at_utc DESC
                LIMIT 1
                """,
                (match_uid,),
            ).fetchone()
        if not row:
            return None
        return (
            CanonicalMatchContext.model_validate_json(row["raw_context_json"]),
            PredictionReport.model_validate_json(row["report_json"]),
        )

    def get_snapshot_by_id(
        self, snapshot_id: str
    ) -> tuple[CanonicalMatchContext, PredictionReport] | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT raw_context_json, report_json FROM prediction_snapshots WHERE snapshot_id = ?",
                (snapshot_id,),
            ).fetchone()
        if not row:
            return None
        return (
            CanonicalMatchContext.model_validate_json(row["raw_context_json"]),
            PredictionReport.model_validate_json(row["report_json"]),
        )

    def list_snapshots_for_match(self, match_uid: str) -> list[PredictionReport]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT report_json
                FROM prediction_snapshots
                WHERE match_uid = ?
                ORDER BY created_at_utc ASC
                """,
                (match_uid,),
            ).fetchall()
        return [PredictionReport.model_validate_json(r["report_json"]) for r in rows]

    def list_recent_matches(self, limit: int = 30) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT
                    m.match_uid, m.home_team_name, m.away_team_name,
                    m.competition_name, m.kickoff_date, m.derby_tier,
                    s.snapshot_id, s.stage, s.prob_home, s.prob_draw, s.prob_away,
                    s.uvi_score, s.data_completeness_grade, s.created_at_utc,
                    (SELECT COUNT(*) FROM prediction_snapshots ps WHERE ps.match_uid = m.match_uid) AS snapshot_count,
                    r.home_goals_90m, r.away_goals_90m, r.outcome_90m,
                    rv.brier_score, rv.brier_skill_score
                FROM matches m
                JOIN prediction_snapshots s ON s.snapshot_id = (
                    SELECT ps2.snapshot_id FROM prediction_snapshots ps2
                    WHERE ps2.match_uid = m.match_uid
                    ORDER BY ps2.created_at_utc DESC LIMIT 1
                )
                LEFT JOIN match_results r ON r.match_uid = m.match_uid
                LEFT JOIN post_match_reviews rv ON rv.snapshot_id = s.snapshot_id
                ORDER BY s.created_at_utc DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return [dict(row) for row in rows]

    def list_unreviewed_past_matches(self, up_to_date: str) -> list[dict[str, Any]]:
        """Return predicted matches on or before up_to_date that do not yet have a recorded final result."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT m.match_uid, m.home_team_id, m.home_team_name,
                       m.away_team_id, m.away_team_name,
                       m.competition_code, m.competition_name, m.kickoff_date
                FROM matches m
                LEFT JOIN match_results r ON r.match_uid = m.match_uid
                WHERE r.match_uid IS NULL AND m.kickoff_date <= ?
                ORDER BY m.kickoff_date DESC
                """,
                (up_to_date,),
            ).fetchall()
        return [dict(row) for row in rows]

    def get_completed_match_uids(self) -> set[str]:
        with self._connect() as conn:
            rows = conn.execute("SELECT match_uid FROM match_results").fetchall()
        return {str(r["match_uid"]) for r in rows}

    # ------------------------------------------------------------------
    # Results & Reviews
    # ------------------------------------------------------------------

    def save_review(self, review: PostMatchReviewRecord) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO match_results (match_uid, home_goals_90m, away_goals_90m, outcome_90m, recorded_at_utc)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(match_uid) DO UPDATE SET
                    home_goals_90m = excluded.home_goals_90m,
                    away_goals_90m = excluded.away_goals_90m,
                    outcome_90m = excluded.outcome_90m,
                    recorded_at_utc = excluded.recorded_at_utc
                """,
                (
                    review.match_uid,
                    review.home_goals_90m,
                    review.away_goals_90m,
                    review.outcome_90m,
                    review.recorded_at_utc.isoformat(),
                ),
            )
            conn.execute(
                """
                INSERT INTO post_match_reviews (
                    snapshot_id, match_uid, brier_score, log_loss,
                    market_brier_score, brier_skill_score, factor_ablation_json,
                    notes, recorded_at_utc
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(snapshot_id) DO UPDATE SET
                    brier_score = excluded.brier_score,
                    log_loss = excluded.log_loss,
                    market_brier_score = excluded.market_brier_score,
                    brier_skill_score = excluded.brier_skill_score,
                    factor_ablation_json = excluded.factor_ablation_json,
                    notes = excluded.notes,
                    recorded_at_utc = excluded.recorded_at_utc
                """,
                (
                    review.snapshot_id,
                    review.match_uid,
                    review.brier_score,
                    review.log_loss,
                    review.market_brier_score,
                    review.brier_skill_score,
                    json.dumps(review.factor_ablation, ensure_ascii=False),
                    review.notes,
                    review.recorded_at_utc.isoformat(),
                ),
            )

    def list_reviewed_records(self, limit: int = 100) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT
                    rv.snapshot_id, rv.match_uid, rv.brier_score, rv.log_loss,
                    rv.market_brier_score, rv.brier_skill_score, rv.factor_ablation_json,
                    rv.notes, rv.recorded_at_utc,
                    r.home_goals_90m, r.away_goals_90m, r.outcome_90m,
                    m.home_team_name, m.away_team_name, m.kickoff_date, m.competition_name,
                    s.prob_home, s.prob_draw, s.prob_away
                FROM post_match_reviews rv
                JOIN match_results r ON r.match_uid = rv.match_uid
                JOIN matches m ON m.match_uid = rv.match_uid
                JOIN prediction_snapshots s ON s.snapshot_id = rv.snapshot_id
                ORDER BY m.kickoff_date DESC, rv.recorded_at_utc DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        results = []
        for row in rows:
            item = dict(row)
            item["factor_ablation"] = json.loads(item.pop("factor_ablation_json"))
            results.append(item)
        return results

    def load_chronological_training_samples(
        self,
    ) -> list[tuple[CanonicalMatchContext, PredictionReport, str]]:
        """Load reviewed snapshots strictly ordered ascending by kickoff_date for no-lookahead tuning."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT s.raw_context_json, s.report_json, r.outcome_90m
                FROM post_match_reviews rv
                JOIN prediction_snapshots s ON s.snapshot_id = rv.snapshot_id
                JOIN match_results r ON r.match_uid = rv.match_uid
                JOIN matches m ON m.match_uid = rv.match_uid
                ORDER BY m.kickoff_date ASC, s.created_at_utc ASC
                """
            ).fetchall()
        return [
            (
                CanonicalMatchContext.model_validate_json(r["raw_context_json"]),
                PredictionReport.model_validate_json(r["report_json"]),
                str(r["outcome_90m"]),
            )
            for r in rows
        ]

    # ------------------------------------------------------------------
    # Generic TTL Cache for External Data Adapters
    # ------------------------------------------------------------------

    def cache_get(self, key: str, allow_stale: bool = False) -> Any | None:
        now_iso = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            row = conn.execute(
                "SELECT payload_json, expires_at_utc FROM api_cache WHERE cache_key = ?",
                (key,),
            ).fetchone()
        if not row:
            return None
        if (not allow_stale) and row["expires_at_utc"] <= now_iso:
            return None
        return json.loads(row["payload_json"])

    def cache_set(self, key: str, payload: Any, ttl_seconds: int) -> None:
        now = datetime.now(timezone.utc)
        expires = now + timedelta(seconds=max(1, ttl_seconds))
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO api_cache (cache_key, payload_json, expires_at_utc, updated_at_utc)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(cache_key) DO UPDATE SET
                    payload_json = excluded.payload_json,
                    expires_at_utc = excluded.expires_at_utc,
                    updated_at_utc = excluded.updated_at_utc
                """,
                (key, json.dumps(payload, ensure_ascii=False), expires.isoformat(), now.isoformat()),
            )
