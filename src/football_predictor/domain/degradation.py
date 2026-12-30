"""Data completeness auditing and graceful degradation rules (DegradationGuard)."""

from __future__ import annotations

from football_predictor.domain.schemas import (
    CanonicalMatchContext,
    CompletenessGrade,
    CompletenessReport,
    CompetitionType,
    PlayerAvailability,
    PredictionStage,
)


def evaluate_completeness(ctx: CanonicalMatchContext) -> CompletenessReport:
    """Inspect all 5 dimensions + anchor odds and produce A/B/C completeness grade & UVI uncertainty penalty."""
    score = 100
    missing: list[str] = []
    warnings: list[str] = []
    uncertainty_penalty = 0.0

    # 1. Market odds check
    odds_ok = (
        ctx.market_odds.available
        and ctx.market_odds.home_win is not None
        and ctx.market_odds.draw is not None
        and ctx.market_odds.away_win is not None
    )
    if not odds_ok:
        score -= 18
        missing.append("market_odds")
        warnings.append("未获取到市场赔率，先验锚点已自动降级为 ClubElo 跨级别纯基本面基线（全量基本面权重模式）。")
        uncertainty_penalty += 4.0

    # 2. Recent matches & xG coverage
    total_recent = len(ctx.home.recent_matches) + len(ctx.away.recent_matches)
    if total_recent == 0:
        score -= 20
        missing.append("recent_matches")
        warnings.append("缺少双方近期战绩数据，D1 状态维度已降级为中性（0 残差）。")
        uncertainty_penalty += 4.0
    else:
        xg_present = any(
            m.xg_for is not None and m.xg_against is not None
            for m in (ctx.home.recent_matches + ctx.away.recent_matches)
        )
        if not xg_present:
            score -= 10
            missing.append("xg_metrics")
            warnings.append("部分或全部近期比赛缺少 xG 数据，D1 已自动降级为真实进球对数折损模式。")
            uncertainty_penalty += 1.5

    # 3. Key players & confirmed lineups
    has_players = bool(ctx.home.key_players or ctx.away.key_players)
    if not has_players:
        score -= 15
        missing.append("key_players")
        warnings.append("未获取到核心球员数据，D2 核心球员状态已降级为中性。")
        uncertainty_penalty += 3.0
    else:
        has_ratings = any(
            p.recent5_avg_rating is not None and p.season_base_rating is not None
            for p in (ctx.home.key_players + ctx.away.key_players)
        )
        if not has_ratings:
            score -= 6
            missing.append("player_ratings")
            warnings.append("缺少球员场均评分，D2 已降级为“进球助攻产出 + 伤停可用性”模式。")

        doubtful_count = sum(
            1
            for p in (ctx.home.key_players + ctx.away.key_players)
            if p.availability == PlayerAvailability.DOUBTFUL
        )
        if doubtful_count > 0:
            uncertainty_penalty += min(6.0, doubtful_count * 2.5)

    if ctx.stage == PredictionStage.EARLY_PRE_MATCH and not (
        ctx.home.confirmed_lineup_available and ctx.away.confirmed_lineup_available
    ):
        score -= 8
        missing.append("confirmed_lineups")
        warnings.append("官方首发 11 人尚未公布（早盘初评阶段），建议赛前 45~60 分钟强制刷新终评。")
        uncertainty_penalty += 3.0
        if ctx.competition.type in (CompetitionType.DOMESTIC_CUP_EARLY, CompetitionType.DOMESTIC_CUP_LATE):
            uncertainty_penalty += 3.0

    # 4. Schedule fitness availability
    if not (ctx.home.schedule_fitness.data_available and ctx.away.schedule_fitness.data_available):
        score -= 8
        missing.append("schedule_fitness")
        warnings.append("赛程体能数据不完整，D3 体能维度可能低估周中密集赛程损耗。")
        uncertainty_penalty += 2.0

    # 5. Real-time news / sentiment availability
    if not ctx.raw_news_articles:
        score -= 10
        missing.append("real_time_news")
        warnings.append("未检索到有效赛前新闻摘要，D5 舆情催化通道置为中性，本次仅含前四维定量分析。")
        uncertainty_penalty += 2.0

    score = max(0, min(100, score))
    if score >= 85:
        grade = CompletenessGrade.A
    elif score >= 60:
        grade = CompletenessGrade.B
    else:
        grade = CompletenessGrade.C

    return CompletenessReport(
        score=score,
        grade=grade,
        missing_fields=missing,
        warnings=warnings,
        uncertainty_penalty=min(15.0, round(uncertainty_penalty, 2)),
    )
