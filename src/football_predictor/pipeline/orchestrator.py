"""End-to-end MatchPredictionOrchestrator wiring adapters, resolver, engine, SQLite, and SnapshotDiff."""

from __future__ import annotations

import asyncio
import time
from datetime import date, datetime, timezone
from typing import Any

from football_predictor.adapters.base import SharedHttpPool
from football_predictor.adapters.clubelo import ClubEloAdapter
from football_predictor.adapters.football_api import FootballDataAdapter
from football_predictor.adapters.news_search import NewsSearchAdapter
from football_predictor.adapters.odds_provider import OddsProviderAdapter
from football_predictor.adapters.stats_scraper import StatsScraperAdapter
from football_predictor.domain.config_loader import AppSettings, get_settings, load_model_params
from football_predictor.domain.schemas import (
    CanonicalMatchContext,
    H2HAndRivalry,
    MatchQueryRequest,
    PlayerAvailability,
    PredictionReport,
    PredictionStage,
    SnapshotDiffReport,
    TeamContext,
)
from football_predictor.domain.team_resolver import TeamResolver, build_match_uid, infer_competition
from football_predictor.engine.pipeline import PredictionEngine
from football_predictor.pipeline.reviewer import review_match
from football_predictor.pipeline.snapshot_diff import compute_snapshot_diff
from football_predictor.storage.sqlite_repo import SQLiteRepository


class MatchPredictionOrchestrator:
    """High-level facade orchestrating live data ingestion, prediction, persistence, and diffing."""

    def __init__(
        self,
        repo: SQLiteRepository | None = None,
        settings: AppSettings | None = None,
        params: dict[str, Any] | None = None,
        resolver: TeamResolver | None = None,
        clubelo: ClubEloAdapter | None = None,
        football_api: FootballDataAdapter | None = None,
        stats_scraper: StatsScraperAdapter | None = None,
        odds_provider: OddsProviderAdapter | None = None,
        news_search: NewsSearchAdapter | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.repo = repo or SQLiteRepository(self.settings.resolve_db_path())
        self.params = params if params is not None else load_model_params()
        self.resolver = resolver or TeamResolver()

        # Single shared HTTP keep-alive connection pool & single-flight deduplicator across all 5 adapters
        self._http_pool = SharedHttpPool()
        self.clubelo = clubelo or ClubEloAdapter(repo=self.repo, settings=self.settings, pool=self._http_pool)
        self.football_api = football_api or FootballDataAdapter(
            repo=self.repo, settings=self.settings, pool=self._http_pool
        )
        self.stats_scraper = stats_scraper or StatsScraperAdapter(
            repo=self.repo, settings=self.settings, pool=self._http_pool
        )
        self.odds_provider = odds_provider or OddsProviderAdapter(
            repo=self.repo, settings=self.settings, pool=self._http_pool
        )
        self.news_search = news_search or NewsSearchAdapter(
            repo=self.repo, settings=self.settings, pool=self._http_pool
        )
        self.engine = PredictionEngine(params=self.params, settings=self.settings)
        self._match_locks: dict[str, asyncio.Lock] = {}
        self._prewarmed_at: dict[str, float] = {}

    async def aclose(self) -> None:
        """Close the shared HTTP connection pool cleanly."""
        await self._http_pool.aclose()

    async def prewarm_league(self, league_code: str = "EPL") -> None:
        """Quietly pre-warm league-wide teams, standings Elo, and news feeds in background (max once / 15m)."""
        lc = league_code.upper()
        now = time.monotonic()
        if now - self._prewarmed_at.get(lc, 0.0) < 900.0:
            return
        self._prewarmed_at[lc] = now
        try:
            await asyncio.gather(
                self.football_api.prewarm_league_teams(lc),
                self.clubelo.fetch_espn_standings_elos(lc),
                self.news_search.prewarm_feeds(lc),
                return_exceptions=True,
            )
        except Exception:
            pass

    async def predict_match(
        self,
        req: MatchQueryRequest,
    ) -> tuple[PredictionReport, SnapshotDiffReport | None, CanonicalMatchContext]:
        """Run full live ingestion + hybrid prediction + SQLite snapshot persistence + automatic diff."""
        home_id = self.resolver.resolve(req.home_team)
        away_id = self.resolver.resolve(req.away_team)
        kickoff = req.kickoff_date or date.today()
        comp = infer_competition(home_id, away_id, req.competition_hint)
        match_uid = build_match_uid(home_id.team_id, away_id.team_id, kickoff, comp.code)

        # Serialize concurrent requests for the same match so duplicate clicks never race or flood proxy
        lock = self._match_locks.setdefault(match_uid, asyncio.Lock())
        async with lock:
            return await self._predict_match_locked(req, home_id, away_id, kickoff, comp, match_uid)

    async def _predict_match_locked(
        self,
        req: MatchQueryRequest,
        home_id: Any,
        away_id: Any,
        kickoff: date,
        comp: Any,
        match_uid: str,
    ) -> tuple[PredictionReport, SnapshotDiffReport | None, CanonicalMatchContext]:

        # Static derby check
        derby_info = self.resolver.lookup_derby(home_id.team_id, away_id.team_id)

        # Concurrent external data collection (each adapter handles its own errors gracefully)
        (
            home_elo_res,
            away_elo_res,
            home_bundle,
            away_bundle,
            h2h_meetings,
            espn_summary_extra,
            market_odds,
            news_articles,
        ) = await asyncio.gather(
            self.clubelo.get_team_elo(
                home_id.clubelo_name, home_id.display_en, league_code=home_id.league_code, force_refresh=req.force_refresh
            ),
            self.clubelo.get_team_elo(
                away_id.clubelo_name, away_id.display_en, league_code=away_id.league_code, force_refresh=req.force_refresh
            ),
            self.football_api.fetch_team_bundle(home_id, kickoff, force_refresh=req.force_refresh),
            self.football_api.fetch_team_bundle(away_id, kickoff, force_refresh=req.force_refresh),
            self.football_api.fetch_h2h(home_id, away_id, force_refresh=req.force_refresh),
            self.football_api.fetch_espn_match_summary_enrichment(
                home_id, away_id, comp.code, kickoff, force_refresh=req.force_refresh
            ),
            self.odds_provider.fetch_market_odds(
                home_id,
                away_id,
                comp.code,
                kickoff,
                manual_override=req.manual_odds_override,
                force_refresh=req.force_refresh,
            ),
            self.news_search.fetch_match_news(
                home_id,
                away_id,
                competition_code=comp.code,
                max_articles=int(self.params.get("dimensions", {}).get("d5_news_catalyst", {}).get("max_articles_to_llm", 15)),
                lookback_days=int(self.params.get("dimensions", {}).get("d5_news_catalyst", {}).get("lookback_days", 7)),
                force_refresh=req.force_refresh,
            ),
        )

        # Merge zero-key ESPN 5-year H2H when API-Football H2H is empty
        if not h2h_meetings and espn_summary_extra.get("h2h"):
            h2h_meetings = espn_summary_extra["h2h"]

        # If team resolved to a different tier on ESPN (e.g. promoted/relegated), refresh standings Elo
        if home_elo_res[1].startswith(("default", "league_base")) and home_bundle.resolved_league_code:
            home_elo_res = await self.clubelo.get_team_elo(
                home_id.clubelo_name, home_id.display_en, league_code=home_bundle.resolved_league_code
            )
        if away_elo_res[1].startswith(("default", "league_base")) and away_bundle.resolved_league_code:
            away_elo_res = await self.clubelo.get_team_elo(
                away_id.clubelo_name, away_id.display_en, league_code=away_bundle.resolved_league_code
            )

        # Skip Understat scrape entirely when ESPN/API already populated recent xG & Top-5 core players
        async def _maybe_enrich_understat(
            team_id_obj: Any, bundle: Any
        ) -> tuple[list[Any], list[Any]]:
            recent = bundle.recent_matches
            has_enough_xg = bool(recent) and all(m.xg_for is not None for m in recent[:4])
            has_players = bool(bundle.key_players)
            if has_enough_xg and has_players:
                return recent, []
            return await self.stats_scraper.enrich_recent_xg(
                team_id_obj, recent, force_refresh=req.force_refresh
            )

        (home_recent_xg, home_understat_players), (away_recent_xg, away_understat_players) = await asyncio.gather(
            _maybe_enrich_understat(home_id, home_bundle),
            _maybe_enrich_understat(away_id, away_bundle),
        )

        # Attach opponent Elo ratings concurrently for both teams
        home_lc = home_bundle.resolved_league_code or home_id.league_code
        away_lc = away_bundle.resolved_league_code or away_id.league_code
        home_recent_final, away_recent_final = await asyncio.gather(
            self._attach_opponent_elos(home_recent_xg, home_elo_res[0], fallback_league=home_lc),
            self._attach_opponent_elos(away_recent_xg, away_elo_res[0], fallback_league=away_lc),
        )

        home_players = home_bundle.key_players if home_bundle.key_players else home_understat_players
        away_players = away_bundle.key_players if away_bundle.key_players else away_understat_players

        # Apply official confirmed XI from ESPN summary if released (~60m before kickoff)
        home_xi = {n.lower() for n in espn_summary_extra.get("home_starters", [])}
        away_xi = {n.lower() for n in espn_summary_extra.get("away_starters", [])}
        home_confirmed = home_bundle.confirmed_lineup_available or len(home_xi) >= 9
        away_confirmed = away_bundle.confirmed_lineup_available or len(away_xi) >= 9
        if len(home_xi) >= 9:
            home_players = [
                p.model_copy(
                    update={
                        "availability": PlayerAvailability.CONFIRMED_XI
                        if p.player_name.lower() in home_xi
                        else (p.availability if p.availability == PlayerAvailability.OUT else PlayerAvailability.BENCHED)
                    }
                )
                for p in home_players
            ]
        if len(away_xi) >= 9:
            away_players = [
                p.model_copy(
                    update={
                        "availability": PlayerAvailability.CONFIRMED_XI
                        if p.player_name.lower() in away_xi
                        else (p.availability if p.availability == PlayerAvailability.OUT else PlayerAvailability.BENCHED)
                    }
                )
                for p in away_players
            ]

        stage = (
            PredictionStage.LINEUP_CONFIRMED
            if (home_confirmed and away_confirmed)
            else PredictionStage.EARLY_PRE_MATCH
        )

        ctx = CanonicalMatchContext(
            match_uid=match_uid,
            stage=stage,
            captured_at_utc=datetime.now(timezone.utc),
            kickoff_date=kickoff,
            neutral_venue=req.neutral_venue,
            competition=comp,
            market_odds=market_odds,
            home=TeamContext(
                team_id=home_id.team_id,
                display_name=home_id.display_zh,
                club_elo=home_elo_res[0],
                elo_source=home_elo_res[1],
                recent_matches=home_recent_final,
                key_players=home_players,
                schedule_fitness=home_bundle.schedule_fitness,
                confirmed_lineup_available=home_confirmed,
            ),
            away=TeamContext(
                team_id=away_id.team_id,
                display_name=away_id.display_zh,
                club_elo=away_elo_res[0],
                elo_source=away_elo_res[1],
                recent_matches=away_recent_final,
                key_players=away_players,
                schedule_fitness=away_bundle.schedule_fitness,
                confirmed_lineup_available=away_confirmed,
            ),
            h2h_and_rivalry=H2HAndRivalry(
                derby_id=derby_info["derby_id"] if derby_info else None,
                derby_name=derby_info["name"] if derby_info else None,
                derby_tier=int(derby_info["tier"]) if derby_info else 0,
                derby_notes=derby_info.get("notes") if derby_info else None,
                recent_5y_meetings=h2h_meetings,
            ),
            raw_news_articles=news_articles,
        )

        return await self.predict_from_context(ctx)

    async def predict_from_context(
        self,
        ctx: CanonicalMatchContext,
        persist: bool = True,
    ) -> tuple[PredictionReport, SnapshotDiffReport | None, CanonicalMatchContext]:
        """Run prediction directly from a pre-built CanonicalMatchContext (used by live flow & demos)."""
        prev_pair = self.repo.get_latest_snapshot(ctx.match_uid) if persist else None
        report = await self.engine.predict_async(ctx)

        diff: SnapshotDiffReport | None = None
        if prev_pair is not None:
            prev_ctx, prev_report = prev_pair
            diff = compute_snapshot_diff(prev_ctx, prev_report, ctx, report)

        if persist:
            ctx_with_comp = ctx.model_copy(update={"completeness": report.data_completeness})
            self.repo.save_prediction(ctx_with_comp, report)

        return report, diff, ctx

    async def list_upcoming_fixtures(self, league_code: str = "EPL", force_refresh: bool = False) -> list[dict[str, Any]]:
        """Return real upcoming (uncompleted) matches for a league with localized Chinese/English names."""
        raw = await self.football_api.fetch_upcoming_fixtures(league_code=league_code, force_refresh=force_refresh)
        completed_uids = self.repo.get_completed_match_uids()
        enriched: list[dict[str, Any]] = []
        for fx in raw:
            h_ident = self.resolver.resolve(fx["home_team_en"])
            a_ident = self.resolver.resolve(fx["away_team_en"])
            try:
                kd = date.fromisoformat(fx["kickoff_date"])
                muid = build_match_uid(h_ident.team_id, a_ident.team_id, kd, league_code)
                if muid in completed_uids:
                    continue
            except ValueError:
                pass
            derby = self.resolver.lookup_derby(h_ident.team_id, a_ident.team_id)
            enriched.append(
                {
                    **fx,
                    "home_team_zh": h_ident.display_zh,
                    "away_team_zh": a_ident.display_zh,
                    "derby_tier": int(derby["tier"]) if derby else 0,
                    "derby_name": derby["name"] if derby else None,
                }
            )
        return enriched

    async def sync_finished_matches(self) -> dict[str, Any]:
        """Auto-fetch final 90m scores for unreviewed past matches, persist results, and run post-match reviews."""
        pending = self.repo.list_unreviewed_past_matches(up_to_date=date.today().isoformat())
        if not pending:
            return {"checked": 0, "synced": 0, "synced_matches": []}

        async def _check_one(m: dict[str, Any]) -> dict[str, Any] | None:
            h_ident = self.resolver.resolve(m["home_team_id"])
            if h_ident.league_code == "UNKNOWN" and m.get("home_team_name"):
                h_ident = self.resolver.resolve(str(m["home_team_name"]))
            a_ident = self.resolver.resolve(m["away_team_id"])
            if a_ident.league_code == "UNKNOWN" and m.get("away_team_name"):
                a_ident = self.resolver.resolve(str(m["away_team_name"]))
            try:
                kd = date.fromisoformat(str(m["kickoff_date"]))
            except ValueError:
                return None
            score_info = await self.football_api.fetch_espn_final_score(
                h_ident, a_ident, str(m["competition_code"]), kd
            )
            if score_info is None:
                return None
            hg, ag, detail = score_info
            rec = review_match(
                repo=self.repo,
                match_uid=str(m["match_uid"]),
                home_goals_90m=hg,
                away_goals_90m=ag,
                params=self.params,
                notes=f"自动同步 ESPN 完赛结果 ({detail})",
            )
            return {
                "match_uid": m["match_uid"],
                "home_team": m["home_team_name"],
                "away_team": m["away_team_name"],
                "kickoff_date": m["kickoff_date"],
                "score": f"{hg}-{ag}",
                "outcome": rec.outcome_90m,
                "brier_score": rec.brier_score,
                "brier_skill_score": rec.brier_skill_score,
            }

        results = await asyncio.gather(*(_check_one(m) for m in pending), return_exceptions=True)
        synced = [r for r in results if isinstance(r, dict)]
        return {"checked": len(pending), "synced": len(synced), "synced_matches": synced}

    async def _attach_opponent_elos(
        self, matches: list[Any], self_elo: float, fallback_league: str = "UNKNOWN"
    ) -> list[Any]:
        if not matches:
            return []

        async def _one(m: Any) -> Any:
            opp_ident = self.resolver.resolve(m.opponent_name)
            lc = opp_ident.league_code if opp_ident.league_code != "UNKNOWN" else fallback_league
            opp_elo, _ = await self.clubelo.get_team_elo(
                opp_ident.clubelo_name, opp_ident.display_en, league_code=lc, default_elo=1600.0
            )
            return m.model_copy(update={"opponent_elo": opp_elo, "self_elo_before": self_elo})

        return list(await asyncio.gather(*(_one(m) for m in matches)))
