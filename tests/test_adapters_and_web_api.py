"""Mocked adapter tests (respx), historical CSV parser tests, and FastAPI Web API integration tests."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import httpx
import pytest
import respx
from fastapi.testclient import TestClient

from football_predictor.adapters.clubelo import ClubEloAdapter
from football_predictor.adapters.news_search import NewsSearchAdapter
from football_predictor.adapters.odds_provider import OddsProviderAdapter
from football_predictor.adapters.stats_scraper import parse_football_data_co_uk_csv
from football_predictor.domain.config_loader import AppSettings
from football_predictor.domain.schemas import ManualOddsOverride
from football_predictor.domain.team_resolver import TeamResolver
from football_predictor.interfaces.web.app import create_app
from football_predictor.storage.sqlite_repo import SQLiteRepository


@pytest.mark.asyncio
async def test_clubelo_adapter_parses_and_caches(tmp_path: Path) -> None:
    repo = SQLiteRepository(tmp_path / "cache.db")
    sample_csv = (
        "Rank,Club,Country,Level,Elo,From,To\n"
        "10,Dortmund,GER,1,1832.5,2026-11-20,2026-11-22\n"
        "120,Schalke,GER,2,1524.8,2026-11-20,2026-11-22\n"
    )
    with respx.mock:
        route = respx.get("http://api.clubelo.com/2026-11-21").mock(
            return_value=httpx.Response(200, text=sample_csv)
        )
        adapter = ClubEloAdapter(repo=repo)
        elo1, src1 = await adapter.get_team_elo("Schalke", "FC Schalke 04", on_date=date(2026, 11, 21))
        elo2, src2 = await adapter.get_team_elo("Dortmund", "Borussia Dortmund", on_date=date(2026, 11, 21))
        assert elo1 == pytest.approx(1524.8)
        assert elo2 == pytest.approx(1832.5)
        assert src1 == "clubelo" and src2 == "clubelo"
        # Second call hit SQLite cache -> only 1 HTTP request total!
        assert route.call_count == 1


@pytest.mark.asyncio
async def test_odds_provider_four_tier_fallback(tmp_path: Path) -> None:
    repo = SQLiteRepository(tmp_path / "odds.db")
    resolver = TeamResolver()
    home = resolver.resolve("阿森纳")
    away = resolver.resolve("热刺")

    adapter = OddsProviderAdapter(repo=repo, settings=AppSettings(ODDS_API_KEY=""))

    # Tier 1: Manual override
    m_odds = await adapter.fetch_market_odds(
        home, away, "EPL", date(2026, 11, 21), manual_override=ManualOddsOverride(home_win=1.85, draw=3.70, away_win=4.20)
    )
    assert m_odds.available is True
    assert m_odds.home_win == 1.85

    # Tier 3: Zero-key ESPN public scoreboard fallback
    espn_payload = {
        "events": [
            {
                "competitions": [
                    {
                        "competitors": [
                            {"homeAway": "home", "team": {"displayName": "Arsenal"}},
                            {"homeAway": "away", "team": {"displayName": "Tottenham Hotspur"}},
                        ],
                        "odds": [
                            {
                                "provider": {"name": "ESPN Bet"},
                                "homeTeamOdds": {"moneyLine": -125},
                                "drawOdds": {"moneyLine": 260},
                                "awayTeamOdds": {"moneyLine": 310},
                            }
                        ],
                    }
                ]
            }
        ]
    }
    with respx.mock:
        respx.get("https://site.api.espn.com/apis/site/v2/sports/soccer/eng.1/scoreboard").mock(
            return_value=httpx.Response(200, json=espn_payload)
        )
        e_odds = await adapter.fetch_market_odds(home, away, "EPL", date(2026, 11, 21), force_refresh=True)
        assert e_odds.available is True
        assert e_odds.bookmaker.startswith("espn_public:")
        assert e_odds.home_win == pytest.approx(1.80, abs=0.01)

    # Tier 3b: Live DraftKings nested moneyline + total 2.5 format
    dk_payload = {
        "events": [
            {
                "competitions": [
                    {
                        "competitors": [
                            {"homeAway": "home", "team": {"displayName": "Arsenal"}},
                            {"homeAway": "away", "team": {"displayName": "Tottenham Hotspur"}},
                        ],
                        "odds": [
                            {
                                "provider": {"name": "DraftKings"},
                                "moneyline": {
                                    "home": {"close": {"odds": "-130"}},
                                    "draw": {"close": {"odds": "+280"}},
                                    "away": {"close": {"odds": "+340"}},
                                },
                                "total": {
                                    "over": {"close": {"line": "o2.5", "odds": "-150"}},
                                    "under": {"close": {"line": "u2.5", "odds": "+125"}},
                                },
                            }
                        ],
                    }
                ]
            }
        ]
    }
    with respx.mock:
        respx.get("https://site.api.espn.com/apis/site/v2/sports/soccer/eng.1/scoreboard").mock(
            return_value=httpx.Response(200, json=dk_payload)
        )
        dk_odds = await adapter.fetch_market_odds(home, away, "EPL", date(2026, 11, 21), force_refresh=True)
        assert dk_odds.available is True
        assert dk_odds.bookmaker == "espn_public:DraftKings"
        assert dk_odds.home_win == pytest.approx(1.7692, abs=0.01)
        assert dk_odds.over_2_5 == pytest.approx(1.6667, abs=0.01)
        assert dk_odds.under_2_5 == pytest.approx(2.25, abs=0.01)

    # Tier 4: Timeout / network failure -> degrades safely without raising
    with respx.mock:
        respx.get("https://site.api.espn.com/apis/site/v2/sports/soccer/eng.1/scoreboard").mock(
            side_effect=httpx.ConnectTimeout("timeout")
        )
        f_odds = await adapter.fetch_market_odds(home, away, "EPL", date(2026, 11, 21), force_refresh=True)
        assert f_odds.available is False


@pytest.mark.asyncio
async def test_news_adapter_rss_parsing_and_tier_classification(tmp_path: Path) -> None:
    repo = SQLiteRepository(tmp_path / "news.db")
    resolver = TeamResolver()
    home = resolver.resolve("曼联")
    away = resolver.resolve("利物浦")

    rss_xml = """<?xml version="1.0" encoding="UTF-8"?>
    <rss version="2.0"><channel><title>BBC Sport</title>
    <item>
      <title>Manchester United fans protest outside training ground ahead of Liverpool derby</title>
      <link>https://www.bbc.co.uk/sport/football/articles/test123</link>
      <description>United captain says squad is united.</description>
      <pubDate>Tue, 29 Dec 2026 10:00:00 GMT</pubDate>
    </item>
    </channel></rss>"""

    with respx.mock:
        respx.route().mock(return_value=httpx.Response(200, text=rss_xml))
        adapter = NewsSearchAdapter(repo=repo, settings=AppSettings(TAVILY_API_KEY="", SERPER_API_KEY=""))
        arts = await adapter.fetch_match_news(home, away, force_refresh=True)
        assert len(arts) >= 1
        assert arts[0].source_tier.value == "A"


def test_football_data_co_uk_csv_parser() -> None:
    sample = (
        "Date,HomeTeam,AwayTeam,FTHG,FTAG,PSH,PSD,PSA,P>2.5,P<2.5\n"
        "21/11/2026,Arsenal,Tottenham,2,1,1.82,3.85,4.45,1.68,2.24\n"
    )
    rows = parse_football_data_co_uk_csv(sample)
    assert len(rows) == 1
    assert rows[0]["home_team"] == "Arsenal"
    assert rows[0]["odds_home"] == pytest.approx(1.82)
    assert rows[0]["odds_over_2_5"] == pytest.approx(1.68)


def test_fastapi_web_api_end_to_end(tmp_path: Path) -> None:
    repo = SQLiteRepository(tmp_path / "web.db")
    app = create_app(repo=repo, settings=AppSettings(DB_PATH=str(tmp_path / "web.db")))
    client = TestClient(app)

    # 1. Homepage, Static Assets & Health
    r_home = client.get("/")
    assert r_home.status_code == 200
    assert "足球赛事预测系统" in r_home.text
    assert "/static/styles.css" in r_home.text
    assert "/static/app.js" in r_home.text

    assert client.get("/static/styles.css").status_code == 200
    assert client.get("/static/app.js").status_code == 200

    r_health = client.get("/api/v1/health")
    assert r_health.status_code == 200
    assert r_health.json()["status"] == "ok"

    # 2. Demo early -> final with automatic SnapshotDiff & match_meta visual payload
    d1 = client.post("/api/v1/demo", json={"scenario": "schalke_early"})
    assert d1.status_code == 200
    assert d1.json()["diff"] is None
    meta1 = d1.json().get("match_meta") or {}
    assert meta1.get("home_color") and meta1.get("away_color")
    assert meta1["home_color"] != meta1["away_color"]
    assert "teamlogos/soccer" in str(meta1.get("home_logo") or "")
    assert isinstance(meta1.get("home_recent_form"), list)
    match_uid = d1.json()["report"]["match_uid"]

    d2 = client.post("/api/v1/demo", json={"scenario": "schalke_final"})
    assert d2.status_code == 200
    assert d2.json()["diff"] is not None
    assert d2.json()["diff"]["probability_shift"]["away"] < 0

    # 3. Demo Man Utd bus protest
    d3 = client.post("/api/v1/demo", json={"scenario": "manutd_protest"})
    assert d3.status_code == 200
    assert d3.json()["report"]["goals_and_scorelines"]["temperature_tau"] > 1.0

    # 4. List matches & snapshots
    m_list = client.get("/api/v1/matches")
    assert m_list.status_code == 200
    assert len(m_list.json()["matches"]) == 2

    snaps = client.get(f"/api/v1/matches/{match_uid}/snapshots")
    assert snaps.status_code == 200
    assert len(snaps.json()["snapshots"]) == 2

    # 5. Post-match review & calibration analytics
    rv = client.post(f"/api/v1/matches/{match_uid}/review", json={"home_goals_90m": 0, "away_goals_90m": 0})
    assert rv.status_code == 200
    assert rv.json()["review"]["outcome_90m"] == "D"

    cal = client.get("/api/v1/analytics/calibration")
    assert cal.status_code == 200
    assert cal.json()["sample_count"] == 1


def test_auto_sync_finished_matches_endpoint(tmp_path: Path) -> None:
    repo = SQLiteRepository(tmp_path / "sync.db")
    app = create_app(repo=repo, settings=AppSettings(DB_PATH=str(tmp_path / "sync.db")))
    client = TestClient(app)

    # Create an unreviewed past EPL match (Arsenal vs Tottenham on 2026-12-28)
    from football_predictor.domain.schemas import CanonicalMatchContext, CompetitionInfo, TeamContext
    from football_predictor.engine.pipeline import PredictionEngine

    ctx = CanonicalMatchContext(
        match_uid="20261228_arsenal_tottenham_hotspur_epl",
        kickoff_date=date(2026, 12, 28),
        competition=CompetitionInfo(code="EPL", name="英超"),
        home=TeamContext(team_id="arsenal", display_name="阿森纳", club_elo=1900.0),
        away=TeamContext(team_id="tottenham_hotspur", display_name="热刺", club_elo=1750.0),
    )
    rep = PredictionEngine().predict_sync(ctx)
    repo.save_prediction(ctx, rep)

    completed_sb = {
        "events": [
            {
                "id": "99999",
                "competitions": [
                    {
                        "status": {"type": {"completed": True, "shortDetail": "FT"}},
                        "competitors": [
                            {"homeAway": "home", "team": {"displayName": "Arsenal"}, "score": "2"},
                            {"homeAway": "away", "team": {"displayName": "Tottenham Hotspur"}, "score": "1"},
                        ],
                    }
                ],
            }
        ]
    }
    with respx.mock:
        respx.get("https://site.api.espn.com/apis/site/v2/sports/soccer/eng.1/scoreboard").mock(
            return_value=httpx.Response(200, json=completed_sb)
        )
        res = client.post("/api/v1/matches/sync-results")
        assert res.status_code == 200
        body = res.json()
        assert body["checked"] == 1
        assert body["synced"] == 1
        assert body["synced_matches"][0]["score"] == "2-1"

    # Match is now marked completed in match_results and reviewed in calibration stats
    assert "20261228_arsenal_tottenham_hotspur_epl" in repo.get_completed_match_uids()
    cal = client.get("/api/v1/analytics/calibration").json()
    assert cal["sample_count"] == 1


@pytest.mark.asyncio
async def test_shared_pool_singleflight_and_upcoming_odds_reuse(tmp_path: Path) -> None:
    import asyncio

    from football_predictor.adapters.base import SharedHttpPool
    from football_predictor.adapters.football_api import FootballDataAdapter

    repo = SQLiteRepository(tmp_path / "perf.db")
    pool = SharedHttpPool()
    resolver = TeamResolver()
    home = resolver.resolve("阿森纳")
    away = resolver.resolve("热刺")

    # 1. Single-flight coalesces concurrent identical ClubElo fetches into 1 HTTP request
    sample_csv = (
        "Rank,Club,Country,Level,Elo,From,To\n"
        "5,Arsenal,ENG,1,1910.0,2026-12-29,2026-12-31\n"
        "25,Tottenham,ENG,1,1760.0,2026-12-29,2026-12-31\n"
    )
    with respx.mock:
        route = respx.get("http://api.clubelo.com/2026-12-30").mock(
            return_value=httpx.Response(200, text=sample_csv)
        )
        ce = ClubEloAdapter(repo=repo, pool=pool)
        r1, r2 = await asyncio.gather(
            ce.get_team_elo("Arsenal", "Arsenal", on_date=date(2026, 12, 30)),
            ce.get_team_elo("Tottenham", "Tottenham Hotspur", on_date=date(2026, 12, 30)),
        )
        assert r1[0] == pytest.approx(1910.0)
        assert r2[0] == pytest.approx(1760.0)
        assert route.call_count == 1

    # 2. Upcoming fixtures cache feeds raw events -> OddsProvider hits 0 HTTP requests!
    sb_payload = {
        "events": [
            {
                "id": "77777",
                "date": "2026-12-30T19:45Z",
                "shortName": "TOT @ ARS",
                "competitions": [
                    {
                        "status": {"type": {"state": "pre", "shortDetail": "Dec 30"}},
                        "competitors": [
                            {"homeAway": "home", "team": {"displayName": "Arsenal"}},
                            {"homeAway": "away", "team": {"displayName": "Tottenham Hotspur"}},
                        ],
                        "odds": [
                            {
                                "provider": {"name": "DraftKings"},
                                "moneyline": {
                                    "home": {"close": {"odds": "-150"}},
                                    "draw": {"close": {"odds": "+300"}},
                                    "away": {"close": {"odds": "+400"}},
                                },
                            }
                        ],
                    }
                ],
            }
        ]
    }
    with respx.mock:
        sb_route = respx.get("https://site.api.espn.com/apis/site/v2/sports/soccer/eng.1/scoreboard").mock(
            return_value=httpx.Response(200, json=sb_payload)
        )
        fa = FootballDataAdapter(repo=repo, pool=pool)
        op = OddsProviderAdapter(repo=repo, settings=AppSettings(ODDS_API_KEY=""), pool=pool)
        fixtures = await fa.fetch_upcoming_fixtures("EPL", force_refresh=True)
        assert len(fixtures) == 1
        calls_after_upcoming = sb_route.call_count

        odds = await op.fetch_market_odds(home, away, "EPL", date(2026, 12, 30), force_refresh=False)
        assert odds.available is True
        assert odds.bookmaker == "espn_public:DraftKings"
        assert sb_route.call_count == calls_after_upcoming

    await pool.aclose()


def test_ml_features_and_dual_mode_formula_vs_ml_engine(tmp_path: Path) -> None:
    import numpy as np

    from football_predictor.domain.config_loader import load_model_params
    from football_predictor.domain.schemas import MarketOdds
    from football_predictor.engine.ml_features import (
        FUNDAMENTAL_FEATURE_NAMES,
        MARKET_FEATURE_NAMES,
        extract_feature_dict,
        feature_dict_to_vector,
    )
    from football_predictor.engine.ml_predictor import LocalMLPredictor, get_default_ml_predictor
    from football_predictor.engine.pipeline import PredictionEngine
    from football_predictor.pipeline.demo_presets import build_schalke_vs_dortmund_context

    params = load_model_params()
    ctx = build_schalke_vs_dortmund_context()

    # 1. Feature vector dimensions & finiteness
    fd = extract_feature_dict(ctx, params)
    v_fund = feature_dict_to_vector(fd, include_market=False)
    v_mkt = feature_dict_to_vector(fd, include_market=True)
    assert len(v_fund) == len(FUNDAMENTAL_FEATURE_NAMES) == 42
    assert len(v_mkt) == len(MARKET_FEATURE_NAMES) == 56
    assert np.all(np.isfinite(v_fund)) and np.all(np.isfinite(v_mkt))

    # 2. Missing artifact degrades cleanly to None
    missing_pred = LocalMLPredictor(model_path=tmp_path / "does_not_exist.joblib")
    assert missing_pred.is_available() is False

    # 3. With trained local artifact, Track B keeps FORMULA_PRIMARY while Track A activates ML_FUSION_PRIMARY
    if get_default_ml_predictor().is_available():
        engine = PredictionEngine(params=params)
        rep_mkt = engine.predict_sync(ctx)
        assert rep_mkt.model_comparison is not None
        assert rep_mkt.model_comparison.active_mode == "FORMULA_PRIMARY"
        assert rep_mkt.model_comparison.formula_weight == pytest.approx(1.0)
        assert rep_mkt.probabilities_90m.final_model == rep_mkt.model_comparison.formula_probs

        ctx_no_odds = ctx.model_copy(update={"market_odds": MarketOdds(available=False)})
        rep_fund = engine.predict_sync(ctx_no_odds)
        assert rep_fund.model_comparison is not None
        assert rep_fund.model_comparison.active_mode == "ML_FUSION_PRIMARY"
        assert rep_fund.model_comparison.ml_weight > 0.5
        assert len(rep_fund.goals_and_scorelines.top_scorelines) == 5


def test_rolling_evolution_split_and_promotion_gate(tmp_path: Path) -> None:
    from football_predictor.pipeline.evolution import detect_rolling_season_split, evaluate_promotion_gate

    # 1. Auto-detects newly added future seasons cleanly into warmup / train / val / test
    for s in ("1718", "1819", "1920", "2021", "2122", "2223", "2324", "2425", "2526", "2627", "2728"):
        (tmp_path / f"{s}_E0.csv").write_text("HomeTeam\n", encoding="utf-8")
    all_s, warmup, train, val, test = detect_rolling_season_split(tmp_path)
    assert warmup == ("1718",)
    assert test == ("2627", "2728")
    assert val == ("2526",)
    assert train == ("1819", "1920", "2021", "2122", "2223", "2324", "2425")

    def _fake_summary(mkt_all: float, mkt_c7: float, fund_all: float, fund_c7: float, n_test: int = 6711) -> dict:
        return {
            "dataset": {"n_test_all": n_test},
            "fusion_decisions": {"market_fusion_wins": False, "fundamental_fusion_wins": True},
            "track_market": {
                "test_all_metrics": {"dixon_coles_formula": {"log_loss": mkt_all}},
                "test_core7_metrics": {"dixon_coles_formula": {"log_loss": mkt_c7}},
            },
            "track_fundamental": {
                "test_all_metrics": {"formula_plus_ml_fusion": {"log_loss": fund_all}},
                "test_core7_metrics": {"formula_plus_ml_fusion": {"log_loss": fund_c7}},
            },
        }

    inc = _fake_summary(0.99704, 0.99634, 1.01122, 1.01065)
    # 2. Regressing candidate MUST be blocked
    worse = _fake_summary(0.99780, 0.99710, 1.01250, 1.01190)
    ok_worse, _, _ = evaluate_promotion_gate(worse, inc)
    assert ok_worse is False

    # 3. Improving candidate MUST be promoted
    better = _fake_summary(0.99690, 0.99620, 1.01050, 1.01010)
    ok_better, _, _ = evaluate_promotion_gate(better, inc)
    assert ok_better is True


def test_team_visuals_color_readability_and_clash_guard() -> None:
    from football_predictor.interfaces.web.team_visuals import (
        ensure_distinct_pair_colors,
        pick_readable_club_color,
    )

    # Pure white primary kit (e.g., Spurs / Real Madrid) automatically falls back to readable alt color
    assert pick_readable_club_color("#FFFFFF", "#1C2E4A", "#144A32") == "#1C2E4A"
    # Similar red-vs-red clash (Arsenal vs Liverpool) automatically shifts away color for clear diagonal split
    h_col, a_col = ensure_distinct_pair_colors("#D61F26", "#B81D24", away_alt_hex="#184E3C")
    assert h_col == "#D61F26"
    assert a_col == "#184E3C"


def test_web_ui_fan_friendly_no_raw_jargon(tmp_path: Path) -> None:
    import re

    repo = SQLiteRepository(tmp_path / "fan_ui.db")
    app = create_app(repo=repo, settings=AppSettings(DB_PATH=str(tmp_path / "fan_ui.db")))
    client = TestClient(app)

    html = client.get("/").text
    assert "五大看点与伤停" in html
    assert "历史战绩与复盘" in html
    assert not re.findall(
        r"Dixon-Coles|Leave-One-Factor-Out|Brier|Log-Loss|BSS|ClubElo|免 Key|API Key|LLM|UVI|Δlnλ|xG \(λ\)",
        html,
    )

    for sc in ("schalke_early", "schalke_final", "manutd_protest"):
        payload = client.post("/api/v1/demo", json={"scenario": sc}).json()
        rep = payload["report"]
        prose = [
            rep["narrative_summary"],
            rep["volatility_alert"]["headline"],
            *(d["explanation"] for d in rep["five_dimension_breakdown"]),
            *rep["data_completeness"]["warnings"],
        ]
        if rep.get("model_comparison"):
            prose.append(rep["model_comparison"]["consensus_note"])
        if payload.get("diff"):
            prose.extend(dr["summary"] for dr in payload["diff"]["top_change_drivers"])

        joined = "\n".join(prose)
        assert not re.findall(
            r"D[1-5][_\s]|Dixon-Coles|ClubElo|Elo |Tier [123ABC]|残差|先验|锚点|极高熵|τ=|p=0\.|ML|LLM|API Key|"
            r"EXPECTED_XI|PROBABLE|DOUBTFUL|PRESSURE_CATALYST|HARD_NEGATIVE|HARD_POSITIVE|ROTATION_SIGNAL",
            joined,
        ), f"Raw jargon leaked in scenario {sc}: {joined}"


@pytest.mark.asyncio
async def test_accent_safe_collision_proof_espn_matching_and_all_comp_schedule(tmp_path: Path) -> None:
    from football_predictor.adapters.football_api import FootballDataAdapter
    from football_predictor.domain.team_resolver import score_team_name_match, team_name_matches

    resolver = TeamResolver()
    atleti = resolver.resolve("Atlético Madrid")
    rayo = resolver.resolve("Rayo Vallecano")
    inter = resolver.resolve("国际米兰")
    milan = resolver.resolve("AC米兰")
    psg = resolver.resolve("巴黎圣日耳曼")
    paris_fc = resolver.resolve("Paris FC")
    koln = resolver.resolve("科隆")
    gladbach = resolver.resolve("门兴")

    assert atleti.team_id == "atletico_madrid"
    assert rayo.team_id == "rayo_vallecano" and rayo.display_zh == "巴列卡诺"

    # 1. Accent-folded matching works for Atlético, Mönchengladbach, FC Cologne
    assert team_name_matches("Atlético Madrid", atleti)
    assert team_name_matches("Borussia Mönchengladbach", gladbach)
    assert team_name_matches("FC Cologne", koln)

    # 2. Collision guard: Inter Milan must NEVER match AC Milan ('Milan'); PSG must NEVER match Paris FC!
    assert score_team_name_match(["AC Milan", "AC Milan", "Milan"], inter) < 75
    assert score_team_name_match(["Internazionale", "Internazionale", "Internazionale"], inter) >= 95
    assert score_team_name_match(["AC Milan", "AC Milan", "Milan"], milan) >= 95
    assert score_team_name_match(["Paris FC", "Paris FC", "Paris FC"], psg) < 75
    assert score_team_name_match(["Paris Saint-Germain", "PSG", "Paris Saint-Germain"], psg) >= 95
    assert score_team_name_match(["Paris Saint-Germain", "PSG", "Paris Saint-Germain"], paris_fc) < 75

    # 3. ESPN /all/teams/{id}/schedule includes League + UCL + Cup and excludes Club Friendly
    repo = SQLiteRepository(tmp_path / "espn_all.db")
    teams_esp = {
        "sports": [
            {
                "leagues": [
                    {
                        "teams": [
                            {"team": {"id": "1068", "displayName": "Atlético Madrid", "shortDisplayName": "Atlético", "name": "Atlético Madrid"}}
                        ]
                    }
                ]
            }
        ]
    }
    sched_all = {
        "events": [
            {
                "id": "e1",
                "date": "2026-12-20T18:00Z",
                "league": {"name": "Spanish LALIGA", "slug": "esp.1"},
                "competitions": [
                    {
                        "status": {"type": {"completed": True}},
                        "competitors": [
                            {"homeAway": "home", "team": {"id": "85", "displayName": "Celta Vigo"}, "score": {"value": 0}},
                            {"homeAway": "away", "team": {"id": "1068", "displayName": "Atlético Madrid"}, "score": {"value": 2}},
                        ],
                    }
                ],
            },
            {
                "id": "e2",
                "date": "2026-12-16T18:00Z",
                "league": {"name": "Spanish Copa del Rey", "slug": "esp.copa_del_rey"},
                "competitions": [
                    {
                        "status": {"type": {"completed": True}},
                        "competitors": [
                            {"homeAway": "home", "team": {"id": "999", "displayName": "Arosa"}, "score": {"value": 0}},
                            {"homeAway": "away", "team": {"id": "1068", "displayName": "Atlético Madrid"}, "score": {"value": 5}},
                        ],
                    }
                ],
            },
            {
                "id": "e3",
                "date": "2026-12-09T20:00Z",
                "league": {"name": "UEFA Champions League", "slug": "uefa.champions"},
                "competitions": [
                    {
                        "status": {"type": {"completed": True}},
                        "competitors": [
                            {"homeAway": "home", "team": {"id": "148", "displayName": "PSV Eindhoven"}, "score": {"value": 1}},
                            {"homeAway": "away", "team": {"id": "1068", "displayName": "Atlético Madrid"}, "score": {"value": 1}},
                        ],
                    }
                ],
            },
            {
                "id": "e4",
                "date": "2026-08-14T15:30Z",
                "league": {"name": "Club Friendly", "slug": "club.friendly"},
                "competitions": [
                    {
                        "status": {"type": {"completed": True}},
                        "competitors": [
                            {"homeAway": "home", "team": {"id": "176", "displayName": "Marseille"}, "score": {"value": 1}},
                            {"homeAway": "away", "team": {"id": "1068", "displayName": "Atlético Madrid"}, "score": {"value": 2}},
                        ],
                    }
                ],
            },
        ]
    }
    with respx.mock:
        respx.get("https://site.api.espn.com/apis/site/v2/sports/soccer/esp.1/teams").mock(
            return_value=httpx.Response(200, json=teams_esp)
        )
        respx.get("https://site.api.espn.com/apis/site/v2/sports/soccer/all/teams/1068/schedule").mock(
            return_value=httpx.Response(200, json=sched_all)
        )
        respx.get("https://site.api.espn.com/apis/site/v2/sports/soccer/esp.1/teams/1068/roster").mock(
            return_value=httpx.Response(200, json={"athletes": []})
        )
        respx.route(url__regex=r".*/summary.*").mock(return_value=httpx.Response(200, json={}))

        fa = FootballDataAdapter(repo=repo)
        bundle = await fa.fetch_team_bundle(atleti, date(2027, 1, 2), force_refresh=True)
        assert len(bundle.recent_matches) == 3  # League + Copa del Rey + UCL; Club Friendly excluded!
        assert [m.opponent_name for m in bundle.recent_matches] == ["Celta Vigo", "Arosa", "PSV Eindhoven"]
        assert bundle.schedule_fitness.data_available is True
        assert bundle.schedule_fitness.rest_days == 13

        # 4. Cross-week historical score sync works even 1 week later via accented name matching
        respx.get("https://site.api.espn.com/apis/site/v2/sports/soccer/esp.1/scoreboard").mock(
            return_value=httpx.Response(200, json={"events": []})
        )
        # Falls back to /all/teams/1068/schedule and matches Celta Vigo 0-2 Atlético Madrid even when queried 2 weeks later!
        celta = resolver.resolve("Celta Vigo")
        score = await fa.fetch_espn_final_score(celta, atleti, "LA_LIGA", date(2026, 12, 20))
        assert score is not None
        assert score[0] == 0 and score[1] == 2


def test_tactical_preview_30d_lineup_injury_swap_matchups_and_radar(tmp_path: Path) -> None:
    from football_predictor.domain.schemas import CanonicalMatchContext, CompetitionInfo, TeamContext
    from football_predictor.interfaces.web.tactical_preview import build_tactical_preview

    repo = SQLiteRepository(tmp_path / "tactical.db")
    kd = date(2027, 1, 2)

    def _mk_player(pid: str, name: str, jersey: str, pos: str, goals: int = 0, assists: int = 0, shots: int = 1, sot: int = 1):
        return {
            "id": pid,
            "name": name,
            "jersey": jersey,
            "pos_abbr": pos,
            "pos_name": pos,
            "formation_place": None,
            "subbed_out": False,
            "subbed_in": False,
            "stats": {
                "goals": goals,
                "assists": assists,
                "shots": shots,
                "sot": sot,
                "fouls_committed": 1,
                "fouls_suffered": 2,
                "yellow_cards": 0,
                "red_cards": 0,
                "saves": 4 if pos == "G" else 0,
                "goals_conceded": 1,
            },
        }

    home_11 = [
        _mk_player("h1", "Home GK", "1", "G"),
        _mk_player("h2", "Home LB", "3", "LB"),
        _mk_player("h3", "Home LCB", "6", "CD-L"),
        _mk_player("h4", "Home RCB", "2", "CD-R"),
        _mk_player("h5", "Home RB", "4", "RB"),
        _mk_player("h6", "Home LCM", "8", "CM-L", assists=1),
        _mk_player("h7", "Home CM", "41", "CM"),
        _mk_player("h8", "Home RCM", "23", "CM-R"),
        _mk_player("h9", "Home LW", "11", "LF", goals=1, shots=3, sot=2),
        _mk_player("h10", "Injured Star ST", "9", "F", goals=2, shots=4, sot=3),
        _mk_player("h11", "Home RW", "7", "RF", goals=1, assists=1, shots=3, sot=2),
    ]
    away_11 = [
        _mk_player("a1", "Away GK", "1", "G"),
        _mk_player("a2", "Away LB", "3", "LB"),
        _mk_player("a3", "Away LCB", "5", "CD-L"),
        _mk_player("a4", "Away RCB", "4", "CD-R"),
        _mk_player("a5", "Away RB", "2", "RB"),
        _mk_player("a6", "Away DM", "6", "CDM"),
        _mk_player("a7", "Away CM", "8", "CM", assists=1),
        _mk_player("a8", "Away AM", "10", "CAM", goals=1, assists=1),
        _mk_player("a9", "Away LW", "11", "LW", goals=1),
        _mk_player("a10", "Away ST", "9", "ST", goals=2, shots=4, sot=2),
        _mk_player("a11", "Away RW", "7", "RW"),
    ]

    # Seed 2 recent completed matches within 30 days
    for eid in ("ev_h1", "ev_h2"):
        repo.cache_set(f"espn:lineup_ev_v1:{eid}", {"359": {"formation": "4-3-3", "starters": home_11, "bench": []}}, 3600)
    for eid in ("ev_a1", "ev_a2"):
        repo.cache_set(f"espn:lineup_ev_v1:{eid}", {"367": {"formation": "4-2-3-1", "starters": away_11, "bench": []}}, 3600)

    # Mark Home #9 "Injured Star ST" as OUT and provide healthy backup "Backup ST"
    home_squad = [
        {
            "id": p["id"],
            "name": p["name"],
            "jersey": p["jersey"],
            "pos_abbr": p["pos_abbr"],
            "pos_name": p["pos_name"],
            "role": "GK" if p["pos_abbr"] == "G" else "DEF" if p["pos_abbr"] in ("LB", "RB", "CD-L", "CD-R") else "FWD" if p["pos_abbr"] in ("LF", "RF", "F") else "MID",
            "availability": "OUT" if p["id"] == "h10" else "PROBABLE",
            "injury_note": "Hamstring" if p["id"] == "h10" else "",
            "season": {"apps": 15, "starts": 14, "goals": p["stats"]["goals"] * 4, "assists": p["stats"]["assists"] * 4, "shots": 20, "sot": 10, "fouls_committed": 10, "fouls_suffered": 15, "yellow_cards": 1, "saves": 35 if p["pos_abbr"] == "G" else 0, "goals_conceded": 12},
        }
        for p in home_11
    ] + [
        {
            "id": "h12",
            "name": "Backup ST",
            "jersey": "14",
            "pos_abbr": "F",
            "pos_name": "Forward",
            "role": "FWD",
            "availability": "PROBABLE",
            "injury_note": "",
            "season": {"apps": 10, "starts": 4, "goals": 3, "assists": 1, "shots": 14, "sot": 7, "fouls_committed": 5, "fouls_suffered": 8, "yellow_cards": 0, "saves": 0, "goals_conceded": 0},
        }
    ]
    away_squad = [
        {
            "id": p["id"],
            "name": p["name"],
            "jersey": p["jersey"],
            "pos_abbr": p["pos_abbr"],
            "pos_name": p["pos_name"],
            "role": "GK" if p["pos_abbr"] == "G" else "DEF" if p["pos_abbr"] in ("LB", "RB", "CD-L", "CD-R") else "FWD" if p["pos_abbr"] in ("LW", "RW", "ST") else "MID",
            "availability": "PROBABLE",
            "injury_note": "",
            "season": {"apps": 15, "starts": 14, "goals": p["stats"]["goals"] * 4, "assists": p["stats"]["assists"] * 4, "shots": 20, "sot": 10, "fouls_committed": 12, "fouls_suffered": 14, "yellow_cards": 2, "saves": 32 if p["pos_abbr"] == "G" else 0, "goals_conceded": 14},
        }
        for p in away_11
    ]

    repo.cache_set("espn:tactical_team_v1:arsenal", {"espn_team_id": "359", "squad": home_squad, "recent_events": [{"date": "2026-12-27", "event_id": "ev_h1"}, {"date": "2026-12-20", "event_id": "ev_h2"}]}, 3600)
    repo.cache_set("espn:tactical_team_v1:tottenham_hotspur", {"espn_team_id": "367", "squad": away_squad, "recent_events": [{"date": "2026-12-28", "event_id": "ev_a1"}, {"date": "2026-12-21", "event_id": "ev_a2"}]}, 3600)

    ctx = CanonicalMatchContext(
        match_uid="20270102_arsenal_tottenham_hotspur_epl",
        kickoff_date=kd,
        competition=CompetitionInfo(code="EPL", name="英超"),
        home=TeamContext(team_id="arsenal", display_name="阿森纳", club_elo=1900.0),
        away=TeamContext(team_id="tottenham_hotspur", display_name="热刺", club_elo=1760.0),
    )

    tp = build_tactical_preview(ctx, repo)
    assert tp["available"] is True
    assert tp["home"]["formation"] == "4-3-3"
    assert tp["away"]["formation"] == "4-2-3-1"
    assert len(tp["home"]["starters"]) == 11
    assert len(tp["away"]["starters"]) == 11

    # Injured #9 must be excluded & listed in absent_starters; Backup ST promoted with replaced_for!
    home_names = [p["name"] for p in tp["home"]["starters"]]
    assert "Injured Star ST" not in home_names
    assert "Backup ST" in home_names
    assert any(p["name"] == "Backup ST" and p["replaced_for"] == "Injured Star ST" for p in tp["home"]["starters"])
    assert any(a["name"] == "Injured Star ST" for a in tp["home"]["absent_starters"])

    # Home Left flank aligns opposite Away Right flank (both at top half y < 40)
    h_lw = next(p for p in tp["home"]["starters"] if p["name"] == "Home LW")
    a_rb = next(p for p in tp["away"]["starters"] if p["name"] == "Away RB")
    assert h_lw["y"] < 40 and a_rb["y"] < 40

    # 4 tactical matchups + valid 6-axis radar scores
    assert len(tp["matchups"]) == 4
    assert len(tp["default_radar_pair"]) == 2
    for p in tp["home"]["starters"]:
        assert set(p["radar"].keys()) == {"scoring", "creating", "shooting", "dribbling", "duels", "stability"}
        assert all(18 <= v <= 99 for v in p["radar"].values())


@pytest.mark.asyncio
async def test_player_headshot_enrichment_fpl_and_fotmob_with_cache(tmp_path: Path) -> None:
    from football_predictor.adapters.football_api import FootballDataAdapter
    from football_predictor.interfaces.web.player_photos import enrich_match_player_headshots

    repo = SQLiteRepository(tmp_path / "photos.db")
    adapter = FootballDataAdapter(repo=repo)

    match_meta = {
        "home_en": "CRYSTAL PALACE",
        "away_en": "ATLETICO MADRID",
        "home_players": [{"name": "Jean-Philippe Mateta"}],
        "away_players": [{"name": "Álex Baena"}],
        "tactical_preview": {
            "available": True,
            "home": {"starters": [{"id": "h_1", "name": "Jean-Philippe Mateta", "photo": ""}]},
            "away": {"starters": [{"id": "a_1", "name": "Álex Baena", "photo": ""}]},
            "matchups": [{"home_name": "Jean-Philippe Mateta", "away_name": "Álex Baena", "home_photo": "", "away_photo": ""}],
        },
    }

    with respx.mock:
        fpl_route = respx.get("https://fantasy.premierleague.com/api/bootstrap-static/").mock(
            return_value=httpx.Response(
                200,
                json={"elements": [{"code": 231747, "first_name": "Jean-Philippe", "second_name": "Mateta", "web_name": "Mateta"}]},
            )
        )
        fm_route = respx.get("https://apigw.fotmob.com/searchapi/suggest").mock(
            return_value=httpx.Response(
                200,
                json={
                    "squadMemberSuggest": [
                        {
                            "options": [
                                {"text": "Álex Baena|942372", "payload": {"id": "942372", "teamName": "Atlético Madrid"}}
                            ]
                        }
                    ]
                },
            )
        )
        await enrich_match_player_headshots(match_meta, adapter=adapter, repo=repo, league_code="EPL")
        assert "231747.png" in match_meta["tactical_preview"]["home"]["starters"][0]["photo"]
        assert "942372.png" in match_meta["tactical_preview"]["away"]["starters"][0]["photo"]
        assert "231747.png" in match_meta["tactical_preview"]["matchups"][0]["home_photo"]
        assert "942372.png" in match_meta["tactical_preview"]["matchups"][0]["away_photo"]
        assert "231747.png" in match_meta["home_players"][0]["photo"]
        assert fpl_route.call_count == 1
        assert fm_route.call_count == 1

        # Second call hits 30-day SQLite cache -> ZERO extra HTTP calls!
        match_meta["tactical_preview"]["home"]["starters"][0]["photo"] = ""
        match_meta["tactical_preview"]["away"]["starters"][0]["photo"] = ""
        await enrich_match_player_headshots(match_meta, adapter=adapter, repo=repo, league_code="EPL")
        assert fpl_route.call_count == 1
        assert fm_route.call_count == 1





