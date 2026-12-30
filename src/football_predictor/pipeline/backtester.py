"""Strict chronological no-lookahead historical backtesting & multi-parameter calibration engine.

Uses free football-data.co.uk multi-season CSV archives (9,000+ European matches with
scores, shots, shots on target, red cards, and sharp closing/average 1X2 & O/U 2.5 odds)
to evaluate and calibrate BOTH:
  1. MARKET_ODDS Prior + Bounded Residual Mode
  2. CLUBELO_FALLBACK & ESPN Live Standings Elo Fallback Mode (zero-odds pure fundamentals)
"""

from __future__ import annotations

import asyncio
import csv
import math
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import date, datetime
from pathlib import Path
from typing import Any

import httpx
import numpy as np

from football_predictor.adapters.clubelo import LEAGUE_BASE_ELO
from football_predictor.domain.config_loader import find_project_root, load_model_params
from football_predictor.domain.schemas import (
    AnchorSource,
    CanonicalMatchContext,
    CompetitionInfo,
    CompetitionType,
    H2HAndRivalry,
    H2HMeeting,
    MarketOdds,
    OutcomeProbabilities,
    RecentMatch,
    ScheduleFitness,
    TeamContext,
)
from football_predictor.domain.team_resolver import TeamResolver
from football_predictor.engine.anchor import compute_clubelo_lambdas, devig_power_method, solve_implied_lambdas
from football_predictor.engine.dixon_coles import compute_dixon_coles, dixon_coles_1x2_ou_fast
from football_predictor.engine.fitness_factor import compute_fitness_factor
from football_predictor.engine.form_factor import compute_form_factor
from football_predictor.engine.h2h_derby_factor import compute_h2h_derby_factor
from football_predictor.engine.pipeline import PredictionEngine

DIV_TO_LEAGUE: dict[str, tuple[str, str, CompetitionType, float]] = {
    "E0": ("EPL", "英格兰足球超级联赛", CompetitionType.LEAGUE_TIER1, 2.85),
    "E1": ("CHAMPIONSHIP", "英格兰足球冠军联赛", CompetitionType.LEAGUE_TIER2, 2.58),
    "D1": ("BUNDESLIGA", "德国足球甲级联赛", CompetitionType.LEAGUE_TIER1, 3.05),
    "D2": ("BUNDESLIGA2", "德国足球乙级联赛", CompetitionType.LEAGUE_TIER2, 2.95),
    "SP1": ("LA_LIGA", "西班牙足球甲级联赛", CompetitionType.LEAGUE_TIER1, 2.55),
    "SP2": ("LA_LIGA2", "西班牙足球乙级联赛", CompetitionType.LEAGUE_TIER2, 2.25),
    "I1": ("SERIE_A", "意大利足球甲级联赛", CompetitionType.LEAGUE_TIER1, 2.60),
    "I2": ("SERIE_B", "意大利足球乙级联赛", CompetitionType.LEAGUE_TIER2, 2.45),
    "F1": ("LIGUE_1", "法国足球甲级联赛", CompetitionType.LEAGUE_TIER1, 2.70),
    "F2": ("LIGUE_2", "法国足球乙级联赛", CompetitionType.LEAGUE_TIER2, 2.40),
    "N1": ("EREDIVISIE", "荷兰足球甲级联赛", CompetitionType.LEAGUE_TIER1, 3.05),
    "P1": ("PRIMEIRA_LIGA", "葡萄牙足球超级联赛", CompetitionType.LEAGUE_TIER1, 2.55),
    "SC0": ("SCOTTISH_PREMIERSHIP", "苏格兰足球超级联赛", CompetitionType.LEAGUE_TIER1, 2.75),
}

CORE_7_LEAGUES: frozenset[str] = frozenset(
    {"EPL", "CHAMPIONSHIP", "BUNDESLIGA", "BUNDESLIGA2", "LA_LIGA", "SERIE_A", "LIGUE_1"}
)

ALL_10_SEASONS: tuple[str, ...] = (
    "1718",
    "1819",
    "1920",
    "2021",
    "2122",
    "2223",
    "2324",
    "2425",
    "2526",
    "2627",
)

ALL_13_DIVS: tuple[str, ...] = tuple(DIV_TO_LEAGUE.keys())


async def download_historical_csvs(
    csv_dir: str | Path | None = None,
    seasons: tuple[str, ...] = ALL_10_SEASONS,
    divs: tuple[str, ...] = ALL_13_DIVS,
    refresh_current: bool = True,
) -> dict[str, Any]:
    """Download multi-season historical CSVs from football-data.co.uk directly into project data/historical_csv/."""
    root = find_project_root()
    out_dir = Path(csv_dir) if csv_dir else (root / "data" / "historical_csv")
    out_dir.mkdir(parents=True, exist_ok=True)

    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
        )
    }
    sem = asyncio.Semaphore(10)
    downloaded = 0
    skipped = 0
    failed: list[str] = []
    latest_season = max(seasons)

    async with httpx.AsyncClient(follow_redirects=True, timeout=20.0, headers=headers) as client:

        async def _fetch(season: str, div: str) -> None:
            nonlocal downloaded, skipped
            target = out_dir / f"{season}_{div}.csv"
            if target.exists() and target.stat().st_size > 10000 and not (refresh_current and season == latest_season):
                skipped += 1
                return
            url = f"https://www.football-data.co.uk/mmz4281/{season}/{div}.csv"
            async with sem:
                for attempt in range(3):
                    try:
                        r = await client.get(url)
                        if r.status_code == 200 and len(r.content) > 500 and b"HomeTeam" in r.content[:600]:
                            target.write_bytes(r.content)
                            downloaded += 1
                            return
                    except Exception:
                        pass
                    await asyncio.sleep(0.4 * (attempt + 1))
            failed.append(f"{season}_{div}")

        await asyncio.gather(*(_fetch(s, d) for s in seasons for d in divs))

    return {
        "dir": str(out_dir),
        "downloaded": downloaded,
        "skipped": skipped,
        "failed": failed,
        "total_csv": len(list(out_dir.glob("*.csv"))),
    }

# Common football-data.co.uk abbreviated team names -> canonical alias strings
FD_TEAM_NORMALIZATION: dict[str, str] = {
    "Nott'm Forest": "Nottingham Forest",
    "Ath Madrid": "Atletico Madrid",
    "Ath Bilbao": "Athletic Bilbao",
    "Ein Frankfurt": "Eintracht Frankfurt",
    "M'gladbach": "Borussia Monchengladbach",
    "FC Koln": "1. FC Koln",
    "St Pauli": "FC St. Pauli",
    "Sociedad": "Real Sociedad",
    "Betis": "Real Betis",
    "Celta": "Celta Vigo",
    "Vallecano": "Rayo Vallecano",
    "Paris SG": "Paris Saint-Germain",
    "Marseille": "Olympique de Marseille",
    "Lyon": "Olympique Lyonnais",
    "Monaco": "AS Monaco",
    "Inter": "Inter Milan",
    "Milan": "AC Milan",
    "Roma": "AS Roma",
    "Werder Bremen": "Werder Bremen",
    "Hertha": "Hertha BSC",
    "Hamburg": "Hamburger SV",
    "Schalke 04": "FC Schalke 04",
    "Dortmund": "Borussia Dortmund",
    "Bayern Munich": "Bayern Munich",
    "Leverkusen": "Bayer Leverkusen",
    "Stuttgart": "VfB Stuttgart",
    "Freiburg": "SC Freiburg",
    "Wolfsburg": "VfL Wolfsburg",
    "Mainz": "Mainz 05",
    "Hoffenheim": "TSG Hoffenheim",
    "Augsburg": "FC Augsburg",
    "Bochum": "VfL Bochum",
    "Man United": "Manchester United",
    "Man City": "Manchester City",
    "Tottenham": "Tottenham Hotspur",
    "Newcastle": "Newcastle United",
    "West Ham": "West Ham United",
    "Wolves": "Wolverhampton Wanderers",
    "Leicester": "Leicester City",
    "Leeds": "Leeds United",
    "Ipswich": "Ipswich Town",
    "Birmingham": "Birmingham City",
    "Coventry": "Coventry City",
    "Hull": "Hull City",
}


@dataclass
class HistoricalSample:
    season: str
    league_code: str
    ctx: CanonicalMatchContext
    home_goals: int
    away_goals: int
    outcome: str  # "H" | "D" | "A"
    # Pre-match standings stats (for calibrating ESPN Standings Elo fallback!)
    home_standings: tuple[int, float, float]  # (gp, pts, gd)
    away_standings: tuple[int, float, float]
    # Pre-computed market anchor & raw market probabilities (for fast optimization)
    market_probs: OutcomeProbabilities | None = None
    market_lambda_h: float | None = None
    market_lambda_a: float | None = None
    market_over_2_5_prob: float | None = None
    # Pre-computed raw factor signals (invariant across beta weights)
    d1_home_off: float = 0.0
    d1_home_def: float = 0.0
    d1_away_off: float = 0.0
    d1_away_def: float = 0.0
    d3_home_fatigue: float = 0.0
    d3_away_fatigue: float = 0.0
    d4_h2h_shrunk: float = 0.0
    derby_tier: int = 0


def _parse_float(row: dict[str, str], keys: tuple[str, ...]) -> float | None:
    for k in keys:
        val = (row.get(k) or "").strip()
        if val:
            try:
                f = float(val)
                if f > 1.01:
                    return f
            except ValueError:
                pass
    return None


def _parse_int(row: dict[str, str], key: str) -> int | None:
    val = (row.get(key) or "").strip()
    if not val:
        return None
    try:
        return int(float(val))
    except ValueError:
        return None


def _parse_date(raw: str) -> date | None:
    s = raw.strip()
    for fmt in ("%d/%m/%Y", "%d/%m/%y", "%Y-%m-%d"):
        try:
            return datetime.strptime(s, fmt).date()
        except ValueError:
            continue
    return None


def _elo_update(elo_h: float, elo_a: float, hg: int, ag: int, hfa: float = 65.0, k_base: float = 20.0) -> tuple[float, float]:
    """Standard margin-of-victory online ClubElo update (strictly post-match!)."""
    exp_h = 1.0 / (1.0 + 10.0 ** (-((elo_h + hfa) - elo_a) / 400.0))
    actual_h = 1.0 if hg > ag else (0.5 if hg == ag else 0.0)
    gd = abs(hg - ag)
    mov = 1.0 if gd <= 1 else (1.5 if gd == 2 else (1.75 + (gd - 3) / 8.0))
    delta = k_base * mov * (actual_h - exp_h)
    return round(elo_h + delta, 2), round(elo_a - delta, 2)


def _shot_xg_proxy(shots: int | None, sot: int | None) -> float | None:
    if sot is None:
        return None
    tot = shots if (shots is not None and shots >= sot) else sot
    off = max(0, tot - sot)
    return round(0.29 * sot + 0.045 * off, 3)


def load_historical_samples(
    csv_dir: str | Path | None = None,
    seasons: tuple[str, ...] = ("2324", "2425", "2526", "2627"),
    precompute_market_lambdas: bool = True,
    params: dict[str, Any] | None = None,
    warmup_seasons: tuple[str, ...] | None = None,
) -> list[HistoricalSample]:
    """Load CSV files strictly chronologically and build zero-lookahead pre-match contexts."""
    root = find_project_root()
    folder = Path(csv_dir) if csv_dir else (root / "data" / "historical_csv")
    if not folder.exists():
        raise FileNotFoundError(f"Historical CSV directory not found: {folder}")

    warmup_set = set(warmup_seasons) if warmup_seasons is not None else {seasons[0]}

    resolver = TeamResolver()
    cfg = params if params is not None else load_model_params()
    anchor_cfg = cfg.get("anchor", {})
    rho0 = float(anchor_cfg.get("default_rho", -0.06))
    ou_weight = float(anchor_cfg.get("over_under_fit_weight", 0.40))

    raw_rows: list[dict[str, Any]] = []
    for path in sorted(folder.glob("*.csv")):
        parts = path.stem.split("_")
        if len(parts) != 2:
            continue
        season, div = parts
        if season not in seasons or div not in DIV_TO_LEAGUE:
            continue
        league_code, comp_name, comp_type, avg_goals = DIV_TO_LEAGUE[div]
        with path.open("r", encoding="utf-8-sig", errors="replace") as f:
            for row in csv.DictReader(f):
                dt = _parse_date(row.get("Date") or "")
                ht_raw = (row.get("HomeTeam") or "").strip()
                at_raw = (row.get("AwayTeam") or "").strip()
                hg = _parse_int(row, "FTHG")
                ag = _parse_int(row, "FTAG")
                if dt is None or not ht_raw or not at_raw or hg is None or ag is None:
                    continue

                ht_norm = FD_TEAM_NORMALIZATION.get(ht_raw, ht_raw)
                at_norm = FD_TEAM_NORMALIZATION.get(at_raw, at_raw)
                h_id = resolver.resolve(ht_norm)
                a_id = resolver.resolve(at_norm)

                # Prefer Pinnacle closing/opening odds, else Market Avg, else Bet365
                oh = _parse_float(row, ("PSH", "AvgH", "B365H"))
                od = _parse_float(row, ("PSD", "AvgD", "B365D"))
                oa = _parse_float(row, ("PSA", "AvgA", "B365A"))
                o25 = _parse_float(row, ("P>2.5", "Avg>2.5", "B365>2.5"))
                u25 = _parse_float(row, ("P<2.5", "Avg<2.5", "B365<2.5"))

                raw_rows.append(
                    {
                        "season": season,
                        "date": dt,
                        "league_code": league_code,
                        "comp_name": comp_name,
                        "comp_type": comp_type,
                        "avg_goals": avg_goals,
                        "home_id": h_id,
                        "away_id": a_id,
                        "hg": hg,
                        "ag": ag,
                        "hs": _parse_int(row, "HS"),
                        "as": _parse_int(row, "AS"),
                        "hst": _parse_int(row, "HST"),
                        "ast": _parse_int(row, "AST"),
                        "hr": _parse_int(row, "HR") or 0,
                        "ar": _parse_int(row, "AR") or 0,
                        "oh": oh,
                        "od": od,
                        "oa": oa,
                        "o25": o25,
                        "u25": u25,
                    }
                )

    raw_rows.sort(key=lambda r: (r["date"], r["league_code"], r["home_id"].team_id))

    # Strict online state trackers (updated ONLY AFTER generating each sample!)
    elo_by_team: dict[str, float] = {}
    last_season_by_team: dict[str, str] = {}
    recent_by_team: dict[str, list[RecentMatch]] = defaultdict(list)
    h2h_by_pair: dict[frozenset[str], list[H2HMeeting]] = defaultdict(list)
    # Standings per (season, league_code, team_id) -> [gp, pts, gd]
    standings: dict[tuple[str, str, str], list[float]] = defaultdict(lambda: [0.0, 0.0, 0.0])

    samples: list[HistoricalSample] = []

    for idx, r in enumerate(raw_rows):
        season: str = r["season"]
        lc: str = r["league_code"]
        dt: date = r["date"]
        h_ident = r["home_id"]
        a_ident = r["away_id"]
        h_tid = h_ident.team_id
        a_tid = a_ident.team_id
        base_elo = LEAGUE_BASE_ELO.get(lc, ("", 1650.0))[1]

        # Initialize or summer mean-revert team Elo at season transition
        for tid in (h_tid, a_tid):
            if tid not in elo_by_team:
                elo_by_team[tid] = base_elo
            elif last_season_by_team.get(tid) != season:
                # 15% off-season mean reversion toward current league tier base
                elo_by_team[tid] = round(0.85 * elo_by_team[tid] + 0.15 * base_elo, 2)
            last_season_by_team[tid] = season

        elo_h = elo_by_team[h_tid]
        elo_a = elo_by_team[a_tid]

        # Build pre-match recent history & schedule congestion (strictly dates < dt)
        h_recent = list(recent_by_team[h_tid][-8:])
        a_recent = list(recent_by_team[a_tid][-8:])

        def _sched(hist: list[RecentMatch]) -> ScheduleFitness:
            if not hist:
                return ScheduleFitness(data_available=False)
            last_d = hist[-1].date
            rest = max(0, (dt - last_d).days)
            m7 = sum(1 for m in hist if 0 < (dt - m.date).days <= 7)
            m14 = sum(1 for m in hist if 0 < (dt - m.date).days <= 14)
            return ScheduleFitness(
                rest_days=rest,
                matches_last_7d=m7,
                matches_last_14d=m14,
                data_available=True,
            )

        derby = resolver.lookup_derby(h_tid, a_tid)
        derby_tier = int(derby["tier"]) if derby else 0
        pair_key = frozenset([h_tid, a_tid])
        h2h_list = list(h2h_by_pair[pair_key][-8:])

        odds_ok = bool(r["oh"] and r["od"] and r["oa"])
        market_odds = (
            MarketOdds(
                available=True,
                bookmaker="historical_sharp",
                home_win=r["oh"],
                draw=r["od"],
                away_win=r["oa"],
                over_2_5=r["o25"],
                under_2_5=r["u25"],
            )
            if odds_ok
            else MarketOdds(available=False)
        )

        ctx = CanonicalMatchContext(
            match_uid=f"hist_{season}_{lc}_{idx:05d}",
            kickoff_date=dt,
            competition=CompetitionInfo(
                code=lc,
                name=r["comp_name"],
                type=r["comp_type"],
                avg_goals_per_match=r["avg_goals"],
                is_knockout_90m_prediction=False,
            ),
            market_odds=market_odds,
            home=TeamContext(
                team_id=h_tid,
                display_name=h_ident.display_zh,
                club_elo=elo_h,
                elo_source="online_elo",
                recent_matches=h_recent,
                schedule_fitness=_sched(h_recent),
            ),
            away=TeamContext(
                team_id=a_tid,
                display_name=a_ident.display_zh,
                club_elo=elo_a,
                elo_source="online_elo",
                recent_matches=a_recent,
                schedule_fitness=_sched(a_recent),
            ),
            h2h_and_rivalry=H2HAndRivalry(
                derby_id=derby["derby_id"] if derby else None,
                derby_name=derby["name"] if derby else None,
                derby_tier=derby_tier,
                recent_5y_meetings=h2h_list,
            ),
        )

        h_st = standings[(season, lc, h_tid)]
        a_st = standings[(season, lc, a_tid)]
        outcome = "H" if r["hg"] > r["ag"] else ("D" if r["hg"] == r["ag"] else "A")

        sample = HistoricalSample(
            season=season,
            league_code=lc,
            ctx=ctx,
            home_goals=r["hg"],
            away_goals=r["ag"],
            outcome=outcome,
            home_standings=(int(h_st[0]), h_st[1], h_st[2]),
            away_standings=(int(a_st[0]), a_st[1], a_st[2]),
            derby_tier=derby_tier,
        )

        # Extract pre-match invariant raw signals for fast evaluation & calibration (only for post-warmup seasons)
        if season not in warmup_set:
            d1 = compute_form_factor(ctx, cfg, AnchorSource.MARKET_ODDS)
            sample.d1_home_off = float(d1.detail_metrics["home"].get("form_off_poe", 0.0) or 0.0)
            sample.d1_home_def = float(d1.detail_metrics["home"].get("form_def_poe", 0.0) or 0.0)
            sample.d1_away_off = float(d1.detail_metrics["away"].get("form_off_poe", 0.0) or 0.0)
            sample.d1_away_def = float(d1.detail_metrics["away"].get("form_def_poe", 0.0) or 0.0)

            d3 = compute_fitness_factor(ctx, cfg, AnchorSource.MARKET_ODDS)
            sample.d3_home_fatigue = float(d3.detail_metrics["home"].get("effective_fatigue", 0.0) or 0.0)
            sample.d3_away_fatigue = float(d3.detail_metrics["away"].get("effective_fatigue", 0.0) or 0.0)

            d4, _, _, _ = compute_h2h_derby_factor(ctx, cfg)
            n_h2h = int(d4.detail_metrics.get("h2h_valid_matches", 0))
            avg_poe = float(d4.detail_metrics.get("h2h_avg_poe", 0.0))
            shrink_k = float(cfg["dimensions"]["d4_h2h_and_derby"].get("bayesian_shrinkage_k", 4.0))
            sample.d4_h2h_shrunk = (n_h2h / (n_h2h + shrink_k)) * avg_poe if n_h2h > 0 else 0.0

            if odds_ok:
                ph, pd, pa = devig_power_method([r["oh"], r["od"], r["oa"]])
                sample.market_probs = OutcomeProbabilities(home=ph, draw=pd, away=pa)
                if r["o25"] and r["u25"]:
                    po, _ = devig_power_method([r["o25"], r["u25"]])
                    sample.market_over_2_5_prob = po
                if precompute_market_lambdas:
                    lh, la = solve_implied_lambdas(
                        sample.market_probs,
                        over_2_5_prob=sample.market_over_2_5_prob,
                        avg_goals=r["avg_goals"],
                        rho0=rho0,
                        ou_weight=ou_weight,
                    )
                    sample.market_lambda_h = lh
                    sample.market_lambda_a = la

            samples.append(sample)

        # ---- STRICTLY POST-MATCH STATE UPDATES ----
        xg_h = _shot_xg_proxy(r["hs"], r["hst"])
        xg_a = _shot_xg_proxy(r["as"], r["ast"])
        has_red = (r["hr"] > 0) or (r["ar"] > 0)

        recent_by_team[h_tid].append(
            RecentMatch(
                date=dt,
                opponent_name=a_ident.display_en,
                opponent_elo=elo_a,
                self_elo_before=elo_h,
                is_home=True,
                competition_type=r["comp_type"],
                goals_for=r["hg"],
                goals_against=r["ag"],
                xg_for=xg_h,
                xg_against=xg_a,
                shots_on_target_for=r["hst"],
                shots_on_target_against=r["ast"],
                red_card_before_60m=has_red,
            )
        )
        recent_by_team[a_tid].append(
            RecentMatch(
                date=dt,
                opponent_name=h_ident.display_en,
                opponent_elo=elo_h,
                self_elo_before=elo_a,
                is_home=False,
                competition_type=r["comp_type"],
                goals_for=r["ag"],
                goals_against=r["hg"],
                xg_for=xg_a,
                xg_against=xg_h,
                shots_on_target_for=r["ast"],
                shots_on_target_against=r["hst"],
                red_card_before_60m=has_red,
            )
        )
        h2h_by_pair[pair_key].append(
            H2HMeeting(
                date=dt,
                home_team_id=h_tid,
                away_team_id=a_tid,
                home_goals=r["hg"],
                away_goals=r["ag"],
                home_elo_then=elo_h,
                away_elo_then=elo_a,
            )
        )

        new_elo_h, new_elo_a = _elo_update(elo_h, elo_a, r["hg"], r["ag"])
        elo_by_team[h_tid] = new_elo_h
        elo_by_team[a_tid] = new_elo_a

        # Update season standings
        standings[(season, lc, h_tid)][0] += 1.0
        standings[(season, lc, a_tid)][0] += 1.0
        standings[(season, lc, h_tid)][2] += float(r["hg"] - r["ag"])
        standings[(season, lc, a_tid)][2] += float(r["ag"] - r["hg"])
        if r["hg"] > r["ag"]:
            standings[(season, lc, h_tid)][1] += 3.0
        elif r["hg"] == r["ag"]:
            standings[(season, lc, h_tid)][1] += 1.0
            standings[(season, lc, a_tid)][1] += 1.0
        else:
            standings[(season, lc, a_tid)][1] += 3.0

    return samples


def compute_metrics(probs_list: list[tuple[float, float, float]], outcomes: list[str]) -> dict[str, Any]:
    """Compute Brier Score, Log-Loss, Top-1 Accuracy, Expected Calibration Error (ECE), and draw calibration."""
    n = len(outcomes)
    if n == 0:
        return {"n": 0}

    bs_sum = 0.0
    ll_sum = 0.0
    hits = 0
    pred_h_sum = pred_d_sum = pred_a_sum = 0.0
    act_h_sum = act_d_sum = act_a_sum = 0.0

    # Calibration bins over all 3N predicted outcome probabilities
    bin_edges = [0.0, 0.15, 0.25, 0.35, 0.50, 0.65, 0.80, 1.01]
    bin_pred = [0.0] * (len(bin_edges) - 1)
    bin_act = [0.0] * (len(bin_edges) - 1)
    bin_cnt = [0] * (len(bin_edges) - 1)

    for (ph, pd, pa), out in zip(probs_list, outcomes):
        yh = 1.0 if out == "H" else 0.0
        yd = 1.0 if out == "D" else 0.0
        ya = 1.0 if out == "A" else 0.0

        bs_sum += (ph - yh) ** 2 + (pd - yd) ** 2 + (pa - ya) ** 2
        p_true = ph if out == "H" else (pd if out == "D" else pa)
        ll_sum += -math.log(max(p_true, 1e-6))

        pred_top = "H" if (ph >= pd and ph >= pa) else ("D" if pd >= pa else "A")
        if pred_top == out:
            hits += 1

        pred_h_sum += ph
        pred_d_sum += pd
        pred_a_sum += pa
        act_h_sum += yh
        act_d_sum += yd
        act_a_sum += ya

        for p_val, y_val in ((ph, yh), (pd, yd), (pa, ya)):
            for b in range(len(bin_edges) - 1):
                if bin_edges[b] <= p_val < bin_edges[b + 1]:
                    bin_pred[b] += p_val
                    bin_act[b] += y_val
                    bin_cnt[b] += 1
                    break

    total_events = 3 * n
    ece = 0.0
    bins_summary = []
    for b in range(len(bin_edges) - 1):
        if bin_cnt[b] > 0:
            mp = bin_pred[b] / bin_cnt[b]
            ma = bin_act[b] / bin_cnt[b]
            ece += (bin_cnt[b] / total_events) * abs(mp - ma)
            bins_summary.append(
                {
                    "range": f"{int(bin_edges[b]*100)}-{int(min(100, bin_edges[b+1]*100))}%",
                    "count": bin_cnt[b],
                    "mean_pred": round(mp, 4),
                    "actual_rate": round(ma, 4),
                    "gap": round(mp - ma, 4),
                }
            )

    return {
        "n": n,
        "brier": round(bs_sum / n, 5),
        "log_loss": round(ll_sum / n, 5),
        "accuracy": round(hits / n, 4),
        "ece": round(ece, 5),
        "pred_hda": (round(pred_h_sum / n, 4), round(pred_d_sum / n, 4), round(pred_a_sum / n, 4)),
        "actual_hda": (round(act_h_sum / n, 4), round(act_d_sum / n, 4), round(act_a_sum / n, 4)),
        "calibration_bins": bins_summary,
    }


def fast_predict_sample(
    s: HistoricalSample,
    mode: str,  # "MARKET_ODDS" | "CLUBELO_FALLBACK" | "STANDINGS_ELO"
    *,
    rho0: float = -0.06,
    hfa_elo: float = 65.0,
    derby_hfa_elo: float = 55.0,
    gamma_elo: float = 0.55,
    beta_d1: float = 0.14,
    beta_d3_att: float = 0.012,
    beta_d3_def: float = 0.018,
    beta_d4_h2h: float = 0.05,
    derby_compression_scale: float = 1.0,  # 1.0 = full tier kappa/eta/rho, 0.0 = off
    derby_tiers_cfg: dict[Any, dict[str, Any]] | None = None,
    standings_ppg_slope: float = 145.0,
    standings_gd_slope: float = 70.0,
    standings_min_games_shrink: float = 10.0,
    cap_d1: float = 0.14,
    cap_d3: float = 0.14,
    cap_d4: float = 0.06,
    r_max: float = 0.35,
) -> tuple[float, float, float]:
    """Fast vectorized-friendly single-sample evaluator mirroring PredictionEngine math exactly."""
    avg_goals = s.ctx.competition.avg_goals_per_match

    if mode == "MARKET_ODDS" and s.market_lambda_h is not None and s.market_lambda_a is not None:
        lh0 = s.market_lambda_h
        la0 = s.market_lambda_a
    else:
        if mode == "STANDINGS_ELO":
            base = LEAGUE_BASE_ELO.get(s.league_code, ("", 1680.0))[1]
            h_gp, h_pts, h_gd = s.home_standings
            a_gp, a_pts, a_gd = s.away_standings
            h_rel = min(1.0, h_gp / max(standings_min_games_shrink, 1.0)) if h_gp > 0 else 0.0
            a_rel = min(1.0, a_gp / max(standings_min_games_shrink, 1.0)) if a_gp > 0 else 0.0
            elo_h = base + h_rel * (standings_ppg_slope * ((h_pts / max(h_gp, 1)) - 1.38) + standings_gd_slope * (h_gd / max(h_gp, 1)))
            elo_a = base + a_rel * (standings_ppg_slope * ((a_pts / max(a_gp, 1)) - 1.38) + standings_gd_slope * (a_gd / max(a_gp, 1)))
        else:
            elo_h = s.ctx.home.club_elo
            elo_a = s.ctx.away.club_elo

        hfa = derby_hfa_elo if s.derby_tier > 0 else hfa_elo
        delta_elo = (elo_h + hfa) - elo_a
        half = avg_goals / 2.0
        lh0 = max(0.20, min(4.80, half * math.exp(gamma_elo * (delta_elo / 400.0))))
        la0 = max(0.20, min(4.80, half * math.exp(-gamma_elo * (delta_elo / 400.0))))

    # D1
    d1_h = max(-cap_d1, min(cap_d1, beta_d1 * (s.d1_home_off - s.d1_away_def)))
    d1_a = max(-cap_d1, min(cap_d1, beta_d1 * (s.d1_away_off - s.d1_home_def)))

    # D3
    df = s.d3_home_fatigue - s.d3_away_fatigue
    d3_h = max(-cap_d3, min(cap_d3, -beta_d3_att * max(0.0, df) + beta_d3_def * max(0.0, -df)))
    d3_a = max(-cap_d3, min(cap_d3, -beta_d3_att * max(0.0, -df) + beta_d3_def * max(0.0, df)))

    # D4 H2H
    d4_h = max(-cap_d4, min(cap_d4, beta_d4_h2h * s.d4_h2h_shrunk))
    d4_a = -d4_h

    r_h = max(-r_max, min(r_max, d1_h + d3_h + d4_h))
    r_a = max(-r_max, min(r_max, d1_a + d3_a + d4_a))

    lh_t = lh0 * math.exp(r_h)
    la_t = la0 * math.exp(r_a)

    # D4 Derby compression (scaled by derby_compression_scale for market vs fallback separation)
    kappa = 1.0
    eta = 1.0
    delta_rho = 0.0
    if s.derby_tier > 0 and derby_tiers_cfg and derby_compression_scale > 0.0:
        tcfg = derby_tiers_cfg.get(s.derby_tier) or derby_tiers_cfg.get(str(s.derby_tier)) or {}
        raw_kappa = float(tcfg.get("kappa_compression", 1.0))
        raw_eta = float(tcfg.get("total_goals_eta", 1.0))
        raw_drho = float(tcfg.get("delta_rho", 0.0))
        kappa = 1.0 - derby_compression_scale * (1.0 - raw_kappa)
        eta = 1.0 - derby_compression_scale * (1.0 - raw_eta)
        delta_rho = derby_compression_scale * raw_drho

    tot_t = lh_t + la_t
    log_rat = math.log(max(lh_t, 1e-4) / max(la_t, 1e-4))
    d_star = kappa * log_rat
    t_star = eta * tot_t
    exp_d = math.exp(max(-10.0, min(10.0, d_star)))
    lh_star = t_star * exp_d / (1.0 + exp_d)
    la_star = t_star / (1.0 + exp_d)

    ph, pd, pa, _ = dixon_coles_1x2_ou_fast(lh_star, la_star, rho=rho0 + delta_rho, max_goals=8)
    return (ph, pd, pa)
