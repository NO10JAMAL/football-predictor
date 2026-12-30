"""FastAPI local web server (binds 127.0.0.1:8000 by default, zero cloud server required)."""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path
import time
from typing import Any

from fastapi import BackgroundTasks, FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field

from football_predictor.domain.config_loader import AppSettings, get_settings, load_model_params
from football_predictor.domain.schemas import MatchQueryRequest, PredictionStage
from football_predictor.interfaces.web.player_photos import enrich_match_player_headshots
from football_predictor.interfaces.web.team_visuals import (
    DEFAULT_AWAY_COLOR,
    DEFAULT_HOME_COLOR,
    build_match_visual_meta,
    ensure_distinct_pair_colors,
    resolve_team_visual,
)
from football_predictor.pipeline.demo_presets import (
    build_manutd_bus_protest_context,
    build_schalke_vs_dortmund_context,
)
from football_predictor.pipeline.orchestrator import MatchPredictionOrchestrator
from football_predictor.pipeline.reviewer import get_calibration_summary, review_match
from football_predictor.storage.sqlite_repo import SQLiteRepository

TEMPLATES_DIR = Path(__file__).resolve().parent / "templates"
STATIC_DIR = Path(__file__).resolve().parent / "static"


class ReviewRequest(BaseModel):
    home_goals_90m: int = Field(..., ge=0, le=20)
    away_goals_90m: int = Field(..., ge=0, le=20)
    snapshot_id: str | None = None
    notes: str = ""


class DemoRequest(BaseModel):
    scenario: str = Field(..., pattern="^(schalke_early|schalke_final|manutd_protest)$")


def create_app(
    repo: SQLiteRepository | None = None,
    settings: AppSettings | None = None,
    params: dict[str, Any] | None = None,
) -> FastAPI:
    app_settings = settings or get_settings()
    app_repo = repo or SQLiteRepository(app_settings.resolve_db_path())
    app_params = params if params is not None else load_model_params()
    orchestrator = MatchPredictionOrchestrator(repo=app_repo, settings=app_settings, params=app_params)
    templates = Jinja2Templates(directory=str(TEMPLATES_DIR))

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        try:
            yield
        finally:
            await orchestrator.aclose()

    app = FastAPI(
        title="足球赛事预测系统（本机看板）",
        version="0.1.0",
        description="Local-first explainable football match prediction engine",
        lifespan=lifespan,
    )
    STATIC_DIR.mkdir(parents=True, exist_ok=True)
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.get("/", response_class=HTMLResponse)
    async def index(request: Request) -> HTMLResponse:
        known_teams = [
            {"id": t.team_id, "zh": t.display_zh, "en": t.display_en}
            for t in orchestrator.resolver.list_known_teams()
        ]
        return templates.TemplateResponse(
            request=request,
            name="index.html",
            context={
                "known_teams": known_teams,
                "has_llm_key": app_settings.has_llm_key,
                "has_odds_key": bool(app_settings.odds_api_key.strip()),
                "has_football_key": bool(
                    app_settings.api_football_key.strip() or app_settings.football_data_key.strip()
                ),
            },
        )

    @app.get("/api/v1/health")
    async def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "db_path": str(app_repo.db_path),
            "llm_enabled": app_settings.has_llm_key,
            "odds_api_enabled": bool(app_settings.odds_api_key.strip()),
            "football_api_enabled": bool(
                app_settings.api_football_key.strip() or app_settings.football_data_key.strip()
            ),
        }

    @app.post("/api/v1/predict")
    async def api_predict(req: MatchQueryRequest) -> dict[str, Any]:
        t0 = time.perf_counter()
        report, diff, ctx = await orchestrator.predict_match(req)
        match_meta = build_match_visual_meta(ctx, app_repo, orchestrator.resolver)
        await enrich_match_player_headshots(
            match_meta,
            adapter=orchestrator.football_api,
            repo=app_repo,
            league_code=ctx.competition.code,
        )
        elapsed_ms = int((time.perf_counter() - t0) * 1000)
        return {
            "report": report.model_dump(mode="json"),
            "diff": diff.model_dump(mode="json") if diff else None,
            "match_meta": match_meta,
            "elapsed_ms": elapsed_ms,
        }

    @app.post("/api/v1/demo")
    async def api_demo(req: DemoRequest) -> dict[str, Any]:
        if req.scenario == "schalke_early":
            ctx = build_schalke_vs_dortmund_context(PredictionStage.EARLY_PRE_MATCH)
        elif req.scenario == "schalke_final":
            ctx = build_schalke_vs_dortmund_context(PredictionStage.LINEUP_CONFIRMED)
        else:
            ctx = build_manutd_bus_protest_context()

        report, diff, persisted_ctx = await orchestrator.predict_from_context(ctx, persist=True)
        return {
            "report": report.model_dump(mode="json"),
            "diff": diff.model_dump(mode="json") if diff else None,
            "match_meta": build_match_visual_meta(persisted_ctx, app_repo, orchestrator.resolver),
        }

    @app.get("/api/v1/upcoming")
    async def api_upcoming(
        background_tasks: BackgroundTasks,
        league: str = "EPL",
        refresh: bool = False,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        lg = league.upper()
        fixtures = await orchestrator.list_upcoming_fixtures(league_code=lg, force_refresh=refresh)
        decorated: list[dict[str, Any]] = []
        for fx in fixtures:
            h_id = orchestrator.resolver.resolve(fx.get("home_team_en", ""))
            a_id = orchestrator.resolver.resolve(fx.get("away_team_en", ""))
            h_vis = resolve_team_visual(
                h_id.team_id,
                h_id.display_en,
                lg,
                repo=app_repo,
                live_logo=fx.get("home_logo"),
                live_color=fx.get("home_color"),
                live_alt_color=fx.get("home_alt_color"),
                is_home=True,
                identity=h_id,
            )
            a_vis = resolve_team_visual(
                a_id.team_id,
                a_id.display_en,
                lg,
                repo=app_repo,
                live_logo=fx.get("away_logo"),
                live_color=fx.get("away_color"),
                live_alt_color=fx.get("away_alt_color"),
                is_home=False,
                identity=a_id,
            )
            hc, ac = ensure_distinct_pair_colors(
                str(h_vis["color"] or DEFAULT_HOME_COLOR),
                str(a_vis["color"] or DEFAULT_AWAY_COLOR),
                away_alt_hex=a_vis.get("alt_color"),
            )
            decorated.append(
                {
                    **fx,
                    "home_logo": h_vis["logo"],
                    "away_logo": a_vis["logo"],
                    "home_color": hc,
                    "away_color": ac,
                    "home_abbr": h_vis["abbr"],
                    "away_abbr": a_vis["abbr"],
                }
            )
        if decorated:
            # Quietly warm teams, standings Elo, and league news while user browses fixtures
            background_tasks.add_task(orchestrator.prewarm_league, lg)
        elapsed_ms = int((time.perf_counter() - t0) * 1000)
        return {"league": lg, "fixtures": decorated, "elapsed_ms": elapsed_ms}

    @app.get("/api/v1/matches")
    async def api_list_matches(limit: int = 30) -> dict[str, Any]:
        rows = app_repo.list_recent_matches(limit=max(1, min(200, limit)))
        enriched: list[dict[str, Any]] = []
        for m in rows:
            h_id = orchestrator.resolver.resolve(str(m.get("home_team_id") or m.get("home_team_name") or ""))
            a_id = orchestrator.resolver.resolve(str(m.get("away_team_id") or m.get("away_team_name") or ""))
            hv = resolve_team_visual(h_id.team_id, h_id.display_en, h_id.league_code, repo=app_repo, is_home=True, identity=h_id)
            av = resolve_team_visual(a_id.team_id, a_id.display_en, a_id.league_code, repo=app_repo, is_home=False, identity=a_id)
            enriched.append(
                {
                    **m,
                    "home_logo": hv["logo"],
                    "away_logo": av["logo"],
                    "home_abbr": hv["abbr"],
                    "away_abbr": av["abbr"],
                }
            )
        return {"matches": enriched}

    @app.post("/api/v1/matches/sync-results")
    async def api_sync_finished_matches() -> dict[str, Any]:
        return await orchestrator.sync_finished_matches()

    @app.get("/api/v1/matches/{match_uid}/snapshots")
    async def api_match_snapshots(match_uid: str) -> dict[str, Any]:
        snaps = app_repo.list_snapshots_for_match(match_uid)
        if not snaps:
            raise HTTPException(status_code=404, detail=f"未找到比赛 {match_uid} 的快照记录")
        return {
            "match_uid": match_uid,
            "snapshots": [s.model_dump(mode="json") for s in snaps],
        }

    @app.post("/api/v1/matches/{match_uid}/review")
    async def api_review_match(match_uid: str, body: ReviewRequest) -> dict[str, Any]:
        try:
            rec = review_match(
                repo=app_repo,
                match_uid=match_uid,
                home_goals_90m=body.home_goals_90m,
                away_goals_90m=body.away_goals_90m,
                snapshot_id=body.snapshot_id,
                params=app_params,
                notes=body.notes,
            )
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return {"review": rec.model_dump(mode="json")}

    @app.get("/api/v1/analytics/calibration")
    async def api_calibration(last_n: int = 100) -> dict[str, Any]:
        return get_calibration_summary(app_repo, last_n=max(1, min(500, last_n)))

    return app
