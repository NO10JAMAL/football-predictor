"""Built-in realistic showcase scenarios (offline instant verification & UI demo presets).

Scenarios:
  1. `schalke_vs_dortmund` (EARLY_PRE_MATCH + LINEUP_CONFIRMED): Tier 3 Revierderby gap compression,
     away UCL fatigue, opponent-weighted form, and late cup rotation diff.
  2. `manutd_bus_protest`: Non-linear PRESSURE_CATALYST (fans block team bus after poor run,
     squad rallies publicly -> anti-linear protection + high UVI rebound alert).
"""

from __future__ import annotations

from datetime import date, datetime, timedelta, timezone

from football_predictor.domain.schemas import (
    CanonicalMatchContext,
    CompetitionInfo,
    CompetitionType,
    H2HAndRivalry,
    H2HMeeting,
    KeyPlayerStatus,
    MarketOdds,
    PlayerAvailability,
    PredictionStage,
    RawNewsArticle,
    RecentMatch,
    RoleGroup,
    ScheduleFitness,
    SourceTier,
    TargetSide,
    TeamContext,
)


def build_schalke_vs_dortmund_context(
    stage: PredictionStage = PredictionStage.EARLY_PRE_MATCH,
    kickoff: date | None = None,
) -> CanonicalMatchContext:
    """Tier 3 Revierderby preset: cross-tier cup clash with Dortmund fatigue & optional late rotation."""
    kd = kickoff or date(2026, 11, 21)
    now = datetime.now(timezone.utc)
    is_final = stage == PredictionStage.LINEUP_CONFIRMED

    # Market odds slightly drift when Dortmund rests 2 stars in final lineup
    odds = MarketOdds(
        available=True,
        bookmaker="pinnacle_demo",
        home_win=4.60 if is_final else 5.40,
        draw=3.95 if is_final else 4.10,
        away_win=1.76 if is_final else 1.60,
        over_2_5=1.75 if is_final else 1.68,
        under_2_5=2.08 if is_final else 2.18,
    )

    schalke_recent = [
        RecentMatch(
            date=kd - timedelta(days=6),
            opponent_name="Hamburger SV",
            opponent_elo=1640.0,
            self_elo_before=1520.0,
            is_home=False,
            competition_type=CompetitionType.LEAGUE_TIER2,
            goals_for=1,
            goals_against=1,
            xg_for=1.35,
            xg_against=1.05,
        ),
        RecentMatch(
            date=kd - timedelta(days=13),
            opponent_name="1. FC Koln",
            opponent_elo=1630.0,
            self_elo_before=1515.0,
            is_home=True,
            competition_type=CompetitionType.LEAGUE_TIER2,
            goals_for=1,
            goals_against=0,
            xg_for=1.42,
            xg_against=0.80,
        ),
        RecentMatch(
            date=kd - timedelta(days=20),
            opponent_name="RB Leipzig",
            opponent_elo=1810.0,
            self_elo_before=1510.0,
            is_home=True,
            competition_type=CompetitionType.DOMESTIC_CUP_LATE,
            goals_for=1,
            goals_against=1,
            xg_for=1.18,
            xg_against=1.30,
        ),
        RecentMatch(
            date=kd - timedelta(days=27),
            opponent_name="Hertha BSC",
            opponent_elo=1585.0,
            self_elo_before=1505.0,
            is_home=False,
            competition_type=CompetitionType.LEAGUE_TIER2,
            goals_for=2,
            goals_against=1,
            xg_for=1.55,
            xg_against=1.10,
        ),
    ]

    dortmund_recent = [
        RecentMatch(
            date=kd - timedelta(days=3),
            opponent_name="Inter Milan",
            opponent_elo=1920.0,
            self_elo_before=1835.0,
            is_home=False,
            competition_type=CompetitionType.UCL,
            goals_for=0,
            goals_against=2,
            xg_for=0.65,
            xg_against=1.85,
        ),
        RecentMatch(
            date=kd - timedelta(days=6),
            opponent_name="VfL Bochum",
            opponent_elo=1575.0,
            self_elo_before=1830.0,
            is_home=True,
            competition_type=CompetitionType.LEAGUE_TIER1,
            goals_for=5,
            goals_against=0,
            xg_for=3.10,
            xg_against=0.55,
        ),
        RecentMatch(
            date=kd - timedelta(days=10),
            opponent_name="FC Augsburg",
            opponent_elo=1620.0,
            self_elo_before=1828.0,
            is_home=True,
            competition_type=CompetitionType.LEAGUE_TIER1,
            goals_for=3,
            goals_against=1,
            xg_for=2.20,
            xg_against=1.15,
        ),
        RecentMatch(
            date=kd - timedelta(days=13),
            opponent_name="Bayer Leverkusen",
            opponent_elo=1905.0,
            self_elo_before=1832.0,
            is_home=False,
            competition_type=CompetitionType.LEAGUE_TIER1,
            goals_for=1,
            goals_against=2,
            xg_for=0.95,
            xg_against=1.90,
        ),
    ]

    schalke_players = [
        KeyPlayerStatus(
            player_name="Kenan Karaman",
            role_group=RoleGroup.ATTACK,
            importance_weight=0.28,
            season_base_rating=7.10,
            recent5_avg_rating=7.55,
            recent5_ga=4,
            season_ga_per_app=0.52,
            availability=PlayerAvailability.CONFIRMED_XI if is_final else PlayerAvailability.PROBABLE,
            replacement_drop_factor=0.80,
        ),
        KeyPlayerStatus(
            player_name="Moussa Sylla",
            role_group=RoleGroup.ATTACK,
            importance_weight=0.24,
            season_base_rating=6.95,
            recent5_avg_rating=7.30,
            recent5_ga=3,
            season_ga_per_app=0.45,
            availability=PlayerAvailability.CONFIRMED_XI if is_final else PlayerAvailability.PROBABLE,
            replacement_drop_factor=0.75,
        ),
        KeyPlayerStatus(
            player_name="Paul Seguin",
            role_group=RoleGroup.MIDFIELD,
            importance_weight=0.22,
            season_base_rating=7.00,
            recent5_avg_rating=7.20,
            availability=PlayerAvailability.CONFIRMED_XI if is_final else PlayerAvailability.PROBABLE,
        ),
        KeyPlayerStatus(
            player_name="Marcin Kaminski",
            role_group=RoleGroup.DEFENSE,
            importance_weight=0.26,
            season_base_rating=6.88,
            recent5_avg_rating=7.15,
            availability=PlayerAvailability.CONFIRMED_XI if is_final else PlayerAvailability.PROBABLE,
        ),
    ]

    dortmund_players = [
        KeyPlayerStatus(
            player_name="Serhou Guirassy",
            role_group=RoleGroup.ATTACK,
            importance_weight=0.30,
            season_base_rating=7.45,
            recent5_avg_rating=7.35,
            recent5_ga=3,
            season_ga_per_app=0.75,
            availability=PlayerAvailability.BENCHED if is_final else PlayerAvailability.PROBABLE,
            replacement_drop_factor=0.78,
        ),
        KeyPlayerStatus(
            player_name="Julian Brandt",
            role_group=RoleGroup.MIDFIELD,
            importance_weight=0.24,
            season_base_rating=7.30,
            recent5_avg_rating=7.05,
            recent5_ga=1,
            season_ga_per_app=0.50,
            availability=PlayerAvailability.CONFIRMED_XI if is_final else PlayerAvailability.PROBABLE,
        ),
        KeyPlayerStatus(
            player_name="Nico Schlotterbeck",
            role_group=RoleGroup.DEFENSE,
            importance_weight=0.24,
            season_base_rating=7.38,
            recent5_avg_rating=7.25,
            availability=PlayerAvailability.BENCHED if is_final else PlayerAvailability.DOUBTFUL,
            replacement_drop_factor=0.75,
        ),
        KeyPlayerStatus(
            player_name="Gregor Kobel",
            role_group=RoleGroup.DEFENSE,
            importance_weight=0.22,
            season_base_rating=7.35,
            recent5_avg_rating=7.30,
            availability=PlayerAvailability.CONFIRMED_XI if is_final else PlayerAvailability.PROBABLE,
        ),
    ]

    articles = [
        RawNewsArticle(
            title="Revierderby buildup: Schalke sell out Veltins-Arena as Dortmund manage midweek UCL fatigue",
            source_name="Kicker",
            source_tier=SourceTier.A,
            url="https://www.kicker.de/demo/revierderby-schalke-dortmund-preview",
            published_at_utc=now - timedelta(hours=10),
            snippet="Schalke have had six days to prepare for their bitter rivals while Dortmund return from a gruelling Champions League away trip.",
            target_hint=TargetSide.BOTH,
        ),
    ]
    if is_final:
        articles.append(
            RawNewsArticle(
                title="Confirmed XI: Dortmund rotate key striker Guirassy and defender Schlotterbeck on the bench",
                source_name="Kicker",
                source_tier=SourceTier.A,
                url="https://www.kicker.de/demo/dortmund-confirmed-xi-rotation",
                published_at_utc=now - timedelta(minutes=35),
                snippet="Dortmund coach confirms heavy cup rotation with Guirassy and Schlotterbeck starting among the substitutes.",
                target_hint=TargetSide.AWAY,
            )
        )

    return CanonicalMatchContext(
        match_uid=f"{kd.strftime('%Y%m%d')}_schalke_04_borussia_dortmund_dfb_pokal",
        stage=stage,
        captured_at_utc=now,
        kickoff_date=kd,
        competition=CompetitionInfo(
            code="DFB_POKAL",
            name="德国杯",
            type=CompetitionType.DOMESTIC_CUP_LATE,
            avg_goals_per_match=2.95,
            is_knockout_90m_prediction=True,
        ),
        market_odds=odds,
        home=TeamContext(
            team_id="schalke_04",
            display_name="沙尔克04",
            club_elo=1525.0,
            elo_source="demo_preset",
            recent_matches=schalke_recent,
            key_players=schalke_players,
            schedule_fitness=ScheduleFitness(
                rest_days=6,
                matches_last_7d=1,
                matches_last_14d=2,
                prev_match_extra_time=False,
                prev_match_long_haul_away=False,
                prev_match_starter_overlap=0.90,
                data_available=True,
            ),
            confirmed_lineup_available=is_final,
        ),
        away=TeamContext(
            team_id="borussia_dortmund",
            display_name="多特蒙德",
            club_elo=1830.0,
            elo_source="demo_preset",
            recent_matches=dortmund_recent,
            key_players=dortmund_players,
            schedule_fitness=ScheduleFitness(
                rest_days=3,
                matches_last_7d=2,
                matches_last_14d=4,
                prev_match_extra_time=False,
                prev_match_long_haul_away=True,
                prev_match_starter_overlap=0.92,
                data_available=True,
            ),
            confirmed_lineup_available=is_final,
        ),
        h2h_and_rivalry=H2HAndRivalry(
            derby_id="revierderby",
            derby_name="鲁尔区德比 (Revierderby)",
            derby_tier=3,
            derby_notes="德国著名死敌德比，跨级别交锋弱方常有超常压制力与低比分焦灼表现。",
            recent_5y_meetings=[
                H2HMeeting(
                    date=date(2023, 3, 11),
                    home_team_id="schalke_04",
                    away_team_id="borussia_dortmund",
                    home_goals=2,
                    away_goals=2,
                    home_elo_then=1560.0,
                    away_elo_then=1840.0,
                ),
                H2HMeeting(
                    date=date(2022, 9, 17),
                    home_team_id="borussia_dortmund",
                    away_team_id="schalke_04",
                    home_goals=1,
                    away_goals=0,
                    home_elo_then=1820.0,
                    away_elo_then=1545.0,
                ),
            ],
        ),
        raw_news_articles=articles,
    )


def build_manutd_bus_protest_context(kickoff: date | None = None) -> CanonicalMatchContext:
    """High-pressure catalyst preset: Man Utd on a losing streak, fans block team bus, squad rallies."""
    kd = kickoff or date(2026, 11, 22)
    now = datetime.now(timezone.utc)

    manutd_recent = [
        RecentMatch(
            date=kd - timedelta(days=5),
            opponent_name="Arsenal",
            opponent_elo=1930.0,
            self_elo_before=1765.0,
            is_home=False,
            competition_type=CompetitionType.LEAGUE_TIER1,
            goals_for=0,
            goals_against=1,
            xg_for=1.05,
            xg_against=1.20,
        ),
        RecentMatch(
            date=kd - timedelta(days=11),
            opponent_name="Liverpool",
            opponent_elo=1945.0,
            self_elo_before=1770.0,
            is_home=True,
            competition_type=CompetitionType.LEAGUE_TIER1,
            goals_for=1,
            goals_against=2,
            xg_for=1.40,
            xg_against=1.55,
        ),
        RecentMatch(
            date=kd - timedelta(days=18),
            opponent_name="Newcastle United",
            opponent_elo=1835.0,
            self_elo_before=1775.0,
            is_home=False,
            competition_type=CompetitionType.LEAGUE_TIER1,
            goals_for=1,
            goals_against=2,
            xg_for=1.25,
            xg_against=1.45,
        ),
    ]

    chelsea_recent = [
        RecentMatch(
            date=kd - timedelta(days=3),
            opponent_name="FC Porto",
            opponent_elo=1785.0,
            self_elo_before=1850.0,
            is_home=False,
            competition_type=CompetitionType.UCL,
            goals_for=1,
            goals_against=1,
            xg_for=1.05,
            xg_against=1.35,
        ),
        RecentMatch(
            date=kd - timedelta(days=7),
            opponent_name="Southampton",
            opponent_elo=1580.0,
            self_elo_before=1848.0,
            is_home=True,
            competition_type=CompetitionType.LEAGUE_TIER1,
            goals_for=4,
            goals_against=0,
            xg_for=2.60,
            xg_against=0.60,
        ),
    ]

    articles = [
        RawNewsArticle(
            title="Angry Manchester United fans block team bus in pre-match protest as captain vows squad is united to fight back",
            source_name="BBC Sport",
            source_tier=SourceTier.A,
            url="https://www.bbc.co.uk/sport/football/demo-manutd-bus-protest-rally",
            published_at_utc=now - timedelta(hours=14),
            snippet="Supporters surrounded and blocked the Manchester United team bus following three straight defeats. In the press conference the captain insisted the dressing room is united and ready to fight back at Old Trafford.",
            target_hint=TargetSide.HOME,
        ),
        RawNewsArticle(
            title="Unverified forum rumor claims Chelsea winger might miss training",
            source_name="Random Football Forum",
            source_tier=SourceTier.C,
            url="https://forum.example.com/unverified-chelsea-rumor",
            published_at_utc=now - timedelta(hours=5),
            snippet="Rumors on social media suggest an injury blow, though no Tier A outlet has confirmed it.",
            target_hint=TargetSide.AWAY,
        ),
    ]

    return CanonicalMatchContext(
        match_uid=f"{kd.strftime('%Y%m%d')}_manchester_united_chelsea_epl",
        stage=PredictionStage.EARLY_PRE_MATCH,
        captured_at_utc=now,
        kickoff_date=kd,
        competition=CompetitionInfo(
            code="EPL",
            name="英格兰足球超级联赛",
            type=CompetitionType.LEAGUE_TIER1,
            avg_goals_per_match=2.85,
            is_knockout_90m_prediction=False,
        ),
        market_odds=MarketOdds(
            available=True,
            bookmaker="pinnacle_demo",
            home_win=3.45,
            draw=3.65,
            away_win=2.12,
            over_2_5=1.72,
            under_2_5=2.15,
        ),
        home=TeamContext(
            team_id="manchester_united",
            display_name="曼联",
            club_elo=1765.0,
            elo_source="demo_preset",
            recent_matches=manutd_recent,
            key_players=[
                KeyPlayerStatus(
                    player_name="Bruno Fernandes",
                    role_group=RoleGroup.MIDFIELD,
                    importance_weight=0.32,
                    season_base_rating=7.45,
                    recent5_avg_rating=7.65,
                    recent5_ga=3,
                    season_ga_per_app=0.58,
                    availability=PlayerAvailability.PROBABLE,
                ),
                KeyPlayerStatus(
                    player_name="Lisandro Martinez",
                    role_group=RoleGroup.DEFENSE,
                    importance_weight=0.28,
                    season_base_rating=7.20,
                    recent5_avg_rating=7.25,
                    availability=PlayerAvailability.PROBABLE,
                ),
            ],
            schedule_fitness=ScheduleFitness(
                rest_days=5, matches_last_7d=1, matches_last_14d=2, data_available=True
            ),
        ),
        away=TeamContext(
            team_id="chelsea",
            display_name="切尔西",
            club_elo=1850.0,
            elo_source="demo_preset",
            recent_matches=chelsea_recent,
            key_players=[
                KeyPlayerStatus(
                    player_name="Cole Palmer",
                    role_group=RoleGroup.ATTACK,
                    importance_weight=0.35,
                    season_base_rating=7.65,
                    recent5_avg_rating=7.50,
                    recent5_ga=3,
                    season_ga_per_app=0.72,
                    availability=PlayerAvailability.PROBABLE,
                ),
            ],
            schedule_fitness=ScheduleFitness(
                rest_days=3,
                matches_last_7d=2,
                matches_last_14d=4,
                prev_match_long_haul_away=True,
                data_available=True,
            ),
        ),
        h2h_and_rivalry=H2HAndRivalry(derby_tier=0),
        raw_news_articles=articles,
    )
