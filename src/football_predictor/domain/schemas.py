"""Canonical Pydantic v2 data contracts for the football match prediction system.

Strictly adheres to docs/03-data-and-interface-protocol.md.
"""

from __future__ import annotations

from datetime import date, datetime, timezone
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field, field_validator


class PredictionStage(str, Enum):
    EARLY_PRE_MATCH = "EARLY_PRE_MATCH"
    LINEUP_CONFIRMED = "LINEUP_CONFIRMED"


class AnchorSource(str, Enum):
    MARKET_ODDS = "MARKET_ODDS"
    CLUBELO_FALLBACK = "CLUBELO_FALLBACK"


class CompetitionType(str, Enum):
    LEAGUE_TIER1 = "LEAGUE_TIER1"
    LEAGUE_TIER2 = "LEAGUE_TIER2"
    UCL = "UCL"
    UEL_UECL = "UEL_UECL"
    DOMESTIC_CUP_LATE = "DOMESTIC_CUP_LATE"
    DOMESTIC_CUP_EARLY = "DOMESTIC_CUP_EARLY"


class RoleGroup(str, Enum):
    ATTACK = "ATTACK"
    MIDFIELD = "MIDFIELD"
    DEFENSE = "DEFENSE"


class PlayerAvailability(str, Enum):
    CONFIRMED_XI = "CONFIRMED_XI"
    PROBABLE = "PROBABLE"
    DOUBTFUL = "DOUBTFUL"
    OUT = "OUT"
    BENCHED = "BENCHED"


class SourceTier(str, Enum):
    A = "A"
    B = "B"
    C = "C"


class EventCategory(str, Enum):
    HARD_NEGATIVE = "HARD_NEGATIVE"
    HARD_POSITIVE = "HARD_POSITIVE"
    PRESSURE_CATALYST = "PRESSURE_CATALYST"
    ROTATION_SIGNAL = "ROTATION_SIGNAL"


class SecondaryEvidenceDirection(str, Enum):
    SLIGHT_POSITIVE_RALLY = "SLIGHT_POSITIVE_RALLY"
    SLIGHT_NEGATIVE_COLLAPSE = "SLIGHT_NEGATIVE_COLLAPSE"
    AMBIGUOUS = "AMBIGUOUS"


class VolatilityLevel(str, Enum):
    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"
    EXTREME = "EXTREME"


class CompletenessGrade(str, Enum):
    A = "A"
    B = "B"
    C = "C"


class TargetSide(str, Enum):
    HOME = "HOME"
    AWAY = "AWAY"
    BOTH = "BOTH"


# ---------------------------------------------------------------------------
# Input / Context Contracts
# ---------------------------------------------------------------------------


class ManualOddsOverride(BaseModel):
    home_win: float = Field(..., gt=1.01)
    draw: float = Field(..., gt=1.01)
    away_win: float = Field(..., gt=1.01)
    over_2_5: float | None = Field(default=None, gt=1.01)
    under_2_5: float | None = Field(default=None, gt=1.01)
    bookmaker: str = "manual_input"


class MatchQueryRequest(BaseModel):
    home_team: str = Field(..., min_length=1)
    away_team: str = Field(..., min_length=1)
    kickoff_date: date | None = None
    competition_hint: str | None = None
    neutral_venue: bool = False
    force_refresh: bool = False
    manual_odds_override: ManualOddsOverride | None = None


class CompetitionInfo(BaseModel):
    code: str = "UNKNOWN"
    name: str = "未知赛事"
    type: CompetitionType = CompetitionType.LEAGUE_TIER1
    avg_goals_per_match: float = 2.65
    is_knockout_90m_prediction: bool = False


class MarketOdds(BaseModel):
    available: bool = False
    bookmaker: str = "unavailable"
    home_win: float | None = Field(default=None, gt=1.01)
    draw: float | None = Field(default=None, gt=1.01)
    away_win: float | None = Field(default=None, gt=1.01)
    over_2_5: float | None = Field(default=None, gt=1.01)
    under_2_5: float | None = Field(default=None, gt=1.01)
    devig_method: str = "power"


class RecentMatch(BaseModel):
    date: date
    opponent_name: str
    opponent_elo: float = 1600.0
    self_elo_before: float | None = None
    is_home: bool = True
    competition_type: CompetitionType = CompetitionType.LEAGUE_TIER1
    goals_for: int = Field(..., ge=0)
    goals_against: int = Field(..., ge=0)
    xg_for: float | None = Field(default=None, ge=0.0)
    xg_against: float | None = Field(default=None, ge=0.0)
    shots_on_target_for: int | None = Field(default=None, ge=0)
    shots_on_target_against: int | None = Field(default=None, ge=0)
    red_card_before_60m: bool = False


class KeyPlayerStatus(BaseModel):
    player_name: str
    role_group: RoleGroup
    importance_weight: float = Field(default=0.2, ge=0.0, le=1.0)
    season_base_rating: float | None = Field(default=None, ge=4.0, le=10.0)
    recent5_avg_rating: float | None = Field(default=None, ge=4.0, le=10.0)
    recent5_ga: int = Field(default=0, ge=0)
    season_ga_per_app: float = Field(default=0.0, ge=0.0)
    availability: PlayerAvailability = PlayerAvailability.PROBABLE
    missed_consecutive_matches: int = Field(default=0, ge=0)
    replacement_drop_factor: float = Field(default=0.65, ge=0.2, le=1.0)


class ScheduleFitness(BaseModel):
    rest_days: int = Field(default=6, ge=0)
    matches_last_7d: int = Field(default=1, ge=0)
    matches_last_14d: int = Field(default=2, ge=0)
    prev_match_extra_time: bool = False
    prev_match_long_haul_away: bool = False
    prev_match_starter_overlap: float | None = Field(default=None, ge=0.0, le=1.0)
    data_available: bool = True


class TeamContext(BaseModel):
    team_id: str
    display_name: str
    club_elo: float = 1600.0
    elo_source: str = "default"
    recent_matches: list[RecentMatch] = Field(default_factory=list)
    key_players: list[KeyPlayerStatus] = Field(default_factory=list)
    schedule_fitness: ScheduleFitness = Field(default_factory=ScheduleFitness)
    confirmed_lineup_available: bool = False


class H2HMeeting(BaseModel):
    date: date
    home_team_id: str
    away_team_id: str
    home_goals: int = Field(..., ge=0)
    away_goals: int = Field(..., ge=0)
    home_elo_then: float | None = None
    away_elo_then: float | None = None
    is_friendly: bool = False


class H2HAndRivalry(BaseModel):
    derby_id: str | None = None
    derby_name: str | None = None
    derby_tier: int = Field(default=0, ge=0, le=3)
    derby_notes: str | None = None
    recent_5y_meetings: list[H2HMeeting] = Field(default_factory=list)


class RawNewsArticle(BaseModel):
    title: str
    source_name: str
    source_tier: SourceTier = SourceTier.B
    url: str
    published_at_utc: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    snippet: str = ""
    target_hint: TargetSide = TargetSide.BOTH


class CompletenessReport(BaseModel):
    score: int = Field(default=100, ge=0, le=100)
    grade: CompletenessGrade = CompletenessGrade.A
    missing_fields: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    uncertainty_penalty: float = Field(default=0.0, ge=0.0)


class CanonicalMatchContext(BaseModel):
    match_uid: str
    stage: PredictionStage = PredictionStage.EARLY_PRE_MATCH
    captured_at_utc: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    kickoff_date: date
    neutral_venue: bool = False
    competition: CompetitionInfo = Field(default_factory=CompetitionInfo)
    market_odds: MarketOdds = Field(default_factory=MarketOdds)
    home: TeamContext
    away: TeamContext
    h2h_and_rivalry: H2HAndRivalry = Field(default_factory=H2HAndRivalry)
    raw_news_articles: list[RawNewsArticle] = Field(default_factory=list)
    completeness: CompletenessReport = Field(default_factory=CompletenessReport)


# ---------------------------------------------------------------------------
# D5 LLM Event Extraction Contracts
# ---------------------------------------------------------------------------


class EvidenceSource(BaseModel):
    source_name: str
    source_tier: SourceTier = SourceTier.B
    url: str
    published_at_utc: datetime | None = None
    quote: str = ""


class ExtractedEvent(BaseModel):
    event_key: str
    target_team: TargetSide
    event_category: EventCategory
    summary: str
    secondary_evidence_direction: SecondaryEvidenceDirection = SecondaryEvidenceDirection.AMBIGUOUS
    recommended_delta_log_lambda: float = 0.0
    volatility_boost: float = Field(default=0.0, ge=0.0, le=30.0)
    confidence: float = Field(default=0.7, ge=0.0, le=1.0)
    already_priced_in_market: bool = False
    sources: list[EvidenceSource] = Field(default_factory=list)


class RivalryFallbackDetection(BaseModel):
    is_derby: bool = False
    suggested_tier: int = Field(default=0, ge=0, le=3)
    reason: str | None = None


class NewsEventExtractionOutput(BaseModel):
    events: list[ExtractedEvent] = Field(default_factory=list)
    rivalry_fallback_detected: RivalryFallbackDetection = Field(default_factory=RivalryFallbackDetection)
    overall_narrative_note: str = ""


# ---------------------------------------------------------------------------
# Output / Report Contracts
# ---------------------------------------------------------------------------


class OutcomeProbabilities(BaseModel):
    home: float = Field(..., ge=0.0, le=1.0)
    draw: float = Field(..., ge=0.0, le=1.0)
    away: float = Field(..., ge=0.0, le=1.0)

    @field_validator("away")
    @classmethod
    def check_sum_close_to_one(cls, v: float, info: Any) -> float:
        data = info.data
        if "home" in data and "draw" in data:
            total = data["home"] + data["draw"] + v
            if not (0.98 <= total <= 1.02):
                raise ValueError(f"Outcome probabilities must sum close to 1.0, got {total:.4f}")
        return v


class ProbabilitySummary(BaseModel):
    market_prior: OutcomeProbabilities | None = None
    anchor_prior: OutcomeProbabilities
    final_model: OutcomeProbabilities
    delta_vs_anchor: dict[str, float]


class ScorelineProb(BaseModel):
    score: str
    home_goals: int
    away_goals: int
    prob: float


class GoalsAndScorelines(BaseModel):
    lambda_home_prior: float
    lambda_away_prior: float
    lambda_home: float
    lambda_away: float
    rho: float
    temperature_tau: float = 1.0
    over_2_5_prob: float
    btts_prob: float
    top_scorelines: list[ScorelineProb] = Field(default_factory=list)
    matrix_0_to_5: list[list[float]] = Field(default_factory=list)


class VolatilityAlert(BaseModel):
    uvi_score: int = Field(..., ge=0, le=100)
    level: VolatilityLevel
    headline: str
    risk_tags: list[str] = Field(default_factory=list)
    components: dict[str, float] = Field(default_factory=dict)


class DimensionBreakdown(BaseModel):
    dimension: str
    label: str
    home_display_score: float = Field(..., ge=0.0, le=10.0)
    away_display_score: float = Field(..., ge=0.0, le=10.0)
    delta_log_lambda_home: float = 0.0
    delta_log_lambda_away: float = 0.0
    delta_rho: float = 0.0
    derby_compression_kappa: float | None = None
    volatility_boost: float = 0.0
    explanation: str = ""
    detail_metrics: dict[str, Any] = Field(default_factory=dict)
    cited_events: list[ExtractedEvent] = Field(default_factory=list)


class ModelComparisonInfo(BaseModel):
    """Side-by-side Formula vs locally trained ML model comparison metadata."""

    formula_probs: OutcomeProbabilities
    ml_probs: OutcomeProbabilities
    ml_model_name: str
    active_mode: str  # "FORMULA_PRIMARY" | "ML_FUSION_PRIMARY"
    formula_weight: float = 1.0
    ml_weight: float = 0.0
    trained_matches: int = 0
    consensus_note: str = ""


class PredictionReport(BaseModel):
    snapshot_id: str
    match_uid: str
    home_team: str
    away_team: str
    home_team_id: str
    away_team_id: str
    kickoff_date: date
    competition_name: str
    stage: PredictionStage
    anchor_source: AnchorSource
    created_at_utc: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    params_version: str = "1.0.0"
    data_completeness: CompletenessReport
    probabilities_90m: ProbabilitySummary
    goals_and_scorelines: GoalsAndScorelines
    volatility_alert: VolatilityAlert
    five_dimension_breakdown: list[DimensionBreakdown]
    model_comparison: ModelComparisonInfo | None = None
    narrative_summary: str = ""


# ---------------------------------------------------------------------------
# Snapshot Diff & Post-Match Review Contracts
# ---------------------------------------------------------------------------


class SnapshotRef(BaseModel):
    snapshot_id: str
    stage: PredictionStage
    at_utc: datetime


class ChangeDriver(BaseModel):
    dimension: str
    summary: str
    magnitude: float = 0.0


class SnapshotDiffReport(BaseModel):
    match_uid: str
    from_snapshot: SnapshotRef
    to_snapshot: SnapshotRef
    probability_shift: dict[str, float]
    uvi_shift: int
    top_change_drivers: list[ChangeDriver] = Field(default_factory=list)


class PostMatchReviewRecord(BaseModel):
    snapshot_id: str
    match_uid: str
    home_goals_90m: int
    away_goals_90m: int
    outcome_90m: str  # "H" | "D" | "A"
    brier_score: float
    log_loss: float
    market_brier_score: float | None = None
    brier_skill_score: float | None = None
    factor_ablation: dict[str, float] = Field(default_factory=dict)
    notes: str = ""
    recorded_at_utc: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
