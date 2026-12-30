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
        warnings.append("暂未获取到赛前机构赔率，已自动切换为球队长期实力与 AI 大数据综合推演。")
        uncertainty_penalty += 4.0

    # 2. Recent matches & xG coverage
    total_recent = len(ctx.home.recent_matches) + len(ctx.away.recent_matches)
    if total_recent == 0:
        score -= 20
        missing.append("recent_matches")
        warnings.append("暂缺双方近期战绩明细，近期状态对比按均势处理。")
        uncertainty_penalty += 4.0
    else:
        xg_present = any(
            m.xg_for is not None and m.xg_against is not None
            for m in (ctx.home.recent_matches + ctx.away.recent_matches)
        )
        if not xg_present:
            score -= 10
            missing.append("xg_metrics")
            warnings.append("部分近期比赛缺少射门质量明细，已依据真实比分与对手强弱评估近期状态。")
            uncertainty_penalty += 1.5

    # 3. Key players & confirmed lineups
    has_players = bool(ctx.home.key_players or ctx.away.key_players)
    if not has_players:
        score -= 15
        missing.append("key_players")
        warnings.append("暂未获取到双方核心球员名单，球员伤停项按均势处理。")
        uncertainty_penalty += 3.0
    else:
        has_ratings = any(
            p.recent5_avg_rating is not None and p.season_base_rating is not None
            for p in (ctx.home.key_players + ctx.away.key_players)
        )
        if not has_ratings:
            score -= 6
            missing.append("player_ratings")
            warnings.append("暂缺球员近场赛后评分，已主要结合进球助攻与伤停情况评估核心战力。")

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
        warnings.append("官方首发 11 人尚未公布，建议赛前 1 小时左右再刷新一次查看临场变化。")
        uncertainty_penalty += 3.0
        if ctx.competition.type in (CompetitionType.DOMESTIC_CUP_EARLY, CompetitionType.DOMESTIC_CUP_LATE):
            uncertainty_penalty += 3.0

    # 4. Schedule fitness availability
    if not (ctx.home.schedule_fitness.data_available and ctx.away.schedule_fitness.data_available):
        score -= 8
        missing.append("schedule_fitness")
        warnings.append("近期赛程密度信息不完整，可能未能充分反映周中多线作战的体能消耗。")
        uncertainty_penalty += 2.0

    # 5. Real-time news / sentiment availability
    if not ctx.raw_news_articles:
        score -= 10
        missing.append("real_time_news")
        warnings.append("暂未检索到最新赛前新闻，本次预测主要基于战绩、阵容、体能与交锋数据。")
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
