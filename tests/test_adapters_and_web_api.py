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

