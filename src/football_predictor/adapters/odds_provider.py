"""Four-tier zero-cost market odds provider:

  1. User manual_odds_override (always highest priority)
  2. The Odds API free tier (500 req/month, 1 call fetches whole league, 2h cached) if ODDS_API_KEY set
  3. Zero-key ESPN public scoreboard odds JSON (supports both DraftKings moneyline/totals & legacy moneyLine, +/-1 day TZ window)
  4. Graceful MarketOdds(available=False) -> triggers ClubElo / ESPN Standings fundamental anchor
"""

from __future__ import annotations

import asyncio
import statistics
from datetime import date, timedelta
from typing import Any

from football_predictor.adapters.base import BaseAdapter
from football_predictor.adapters.football_api import ESPN_LEAGUE_SLUGS
from football_predictor.domain.schemas import ManualOddsOverride, MarketOdds
from football_predictor.domain.team_resolver import TeamIdentity

ODDS_TTL_SECONDS = 2 * 3600

THE_ODDS_API_SPORT_KEYS: dict[str, str] = {
    "EPL": "soccer_epl",
    "CHAMPIONSHIP": "soccer_efl_champ",
    "BUNDESLIGA": "soccer_germany_bundesliga",
    "BUNDESLIGA2": "soccer_germany_bundesliga2",
    "LA_LIGA": "soccer_spain_la_liga",
    "SERIE_A": "soccer_italy_serie_a",
    "LIGUE_1": "soccer_france_ligue_one",
    "UCL": "soccer_uefa_champs_league",
    "UEL": "soccer_uefa_europa_league",
    "FA_CUP": "soccer_fa_cup",
}


def _american_to_decimal(raw_american: Any) -> float | None:
    if raw_american is None:
        return None
    s = str(raw_american).strip().upper()
    if not s:
        return None
    if s in ("EVEN", "EV", "PK"):
        return 2.0
    try:
        american = float(s)
    except ValueError:
        return None
    if american == 0:
        return None
    if american > 0:
        return round(1.0 + american / 100.0, 4)
    return round(1.0 + 100.0 / abs(american), 4)


def _name_matches(target: str, identity: TeamIdentity) -> bool:
    low = target.strip().lower()
    for cand in (identity.display_en, identity.clubelo_name, identity.team_id.replace("_", " ")):
        c_low = cand.strip().lower()
        if c_low and (c_low in low or low in c_low):
            return True
    return False


def _extract_espn_odds_entry(od: dict[str, Any]) -> MarketOdds | None:
    """Parse both ESPN DraftKings nested moneyline/total schema and legacy moneyLine schema."""
    provider = str(od.get("provider", {}).get("name") or od.get("provider", {}).get("displayName") or "espn_public")

    oh = od_v = oa = None
    # Schema A (live DraftKings / ESPN Bet nested format)
    ml = od.get("moneyline")
    if isinstance(ml, dict):
        h_raw = (ml.get("home", {}).get("close") or ml.get("home", {}).get("open") or {}).get("odds")
        d_raw = (ml.get("draw", {}).get("close") or ml.get("draw", {}).get("open") or {}).get("odds")
        a_raw = (ml.get("away", {}).get("close") or ml.get("away", {}).get("open") or {}).get("odds")
        oh = _american_to_decimal(h_raw)
        od_v = _american_to_decimal(d_raw)
        oa = _american_to_decimal(a_raw)

    # Schema B (legacy flat moneyLine format)
    if not (oh and od_v and oa):
        h_ml = od.get("homeTeamOdds", {}).get("moneyLine")
        a_ml = od.get("awayTeamOdds", {}).get("moneyLine")
        d_ml = od.get("drawOdds", {}).get("moneyLine")
        oh = oh or _american_to_decimal(h_ml)
        od_v = od_v or _american_to_decimal(d_ml)
        oa = oa or _american_to_decimal(a_ml)

    if not (oh and od_v and oa and min(oh, od_v, oa) > 1.01):
        return None

    # Optional Over/Under 2.5 extraction
    o25 = u25 = None
    tot = od.get("total")
    if isinstance(tot, dict):
        over_obj = tot.get("over", {}).get("close") or tot.get("over", {}).get("open") or {}
        under_obj = tot.get("under", {}).get("close") or tot.get("under", {}).get("open") or {}
        o_line = str(over_obj.get("line", ""))
        u_line = str(under_obj.get("line", ""))
        if "2.5" in o_line and "2.5" in u_line:
            o25 = _american_to_decimal(over_obj.get("odds"))
            u25 = _american_to_decimal(under_obj.get("odds"))

    return MarketOdds(
        available=True,
        bookmaker=f"espn_public:{provider}",
        home_win=oh,
        draw=od_v,
        away_win=oa,
        over_2_5=o25 if (o25 and o25 > 1.01) else None,
        under_2_5=u25 if (u25 and u25 > 1.01) else None,
    )


class OddsProviderAdapter(BaseAdapter):
    """Fetch pre-match 1X2 and Over/Under 2.5 odds with a 4-tier zero-cost fallback chain."""

    async def fetch_market_odds(
        self,
        home: TeamIdentity,
        away: TeamIdentity,
        competition_code: str,
        kickoff_date: date,
        manual_override: ManualOddsOverride | None = None,
        force_refresh: bool = False,
    ) -> MarketOdds:
        # Tier 1: Manual user override
        if manual_override is not None:
            return MarketOdds(
                available=True,
                bookmaker=manual_override.bookmaker,
                home_win=manual_override.home_win,
                draw=manual_override.draw,
                away_win=manual_override.away_win,
                over_2_5=manual_override.over_2_5,
                under_2_5=manual_override.under_2_5,
                devig_method="power",
            )

        # Tier 2: The Odds API free tier (if key set)
        if self.settings.odds_api_key.strip():
            odds = await self._fetch_from_the_odds_api(
                home, away, competition_code, force_refresh=force_refresh
            )
            if odds.available:
                return odds

        # Tier 3: Zero-key ESPN public scoreboard odds fallback
        espn_odds = await self._fetch_from_espn_public_odds(
            home, away, competition_code, kickoff_date, force_refresh=force_refresh
        )
        if espn_odds.available:
            return espn_odds

        # Tier 4: Graceful fallback to ClubElo / ESPN Standings baseline
        return MarketOdds(available=False, bookmaker="unavailable")

    async def _fetch_from_the_odds_api(
        self,
        home: TeamIdentity,
        away: TeamIdentity,
        competition_code: str,
        force_refresh: bool = False,
    ) -> MarketOdds:
        sport_key = THE_ODDS_API_SPORT_KEYS.get(competition_code)
        if not sport_key:
            return MarketOdds(available=False)

        cache_key = f"theoddsapi:{sport_key}"
        events = self._cache_get(cache_key, force_refresh=force_refresh)
        if not isinstance(events, list):
            events = await self._get_json(
                f"https://api.the-odds-api.com/v4/sports/{sport_key}/odds",
                params={
                    "apiKey": self.settings.odds_api_key.strip(),
                    "regions": "eu,uk",
                    "markets": "h2h,totals",
                    "oddsFormat": "decimal",
                },
            )
            if isinstance(events, list):
                self._cache_set(cache_key, events, ODDS_TTL_SECONDS)
            else:
                return MarketOdds(available=False)

        for ev in events:
            h_name = ev.get("home_team", "")
            a_name = ev.get("away_team", "")
            if not (_name_matches(h_name, home) and _name_matches(a_name, away)):
                continue

            h_prices: list[float] = []
            d_prices: list[float] = []
            a_prices: list[float] = []
            o25_prices: list[float] = []
            u25_prices: list[float] = []
            pinnacle_h2h: dict[str, float] | None = None

            for bm in ev.get("bookmakers", []):
                bm_key = str(bm.get("key", "")).lower()
                for mkt in bm.get("markets", []):
                    if mkt.get("key") == "h2h":
                        cur: dict[str, float] = {}
                        for out in mkt.get("outcomes", []):
                            name = out.get("name", "")
                            price = float(out.get("price", 0.0))
                            if price <= 1.01:
                                continue
                            if name == h_name:
                                cur["H"] = price
                            elif name == a_name:
                                cur["A"] = price
                            elif name.lower() == "draw":
                                cur["D"] = price
                        if len(cur) == 3:
                            h_prices.append(cur["H"])
                            d_prices.append(cur["D"])
                            a_prices.append(cur["A"])
                            if bm_key == "pinnacle":
                                pinnacle_h2h = cur
                    elif mkt.get("key") == "totals":
                        for out in mkt.get("outcomes", []):
                            if out.get("point") == 2.5:
                                price = float(out.get("price", 0.0))
                                if price <= 1.01:
                                    continue
                                if str(out.get("name", "")).lower() == "over":
                                    o25_prices.append(price)
                                elif str(out.get("name", "")).lower() == "under":
                                    u25_prices.append(price)

            if pinnacle_h2h:
                return MarketOdds(
                    available=True,
                    bookmaker="pinnacle",
                    home_win=pinnacle_h2h["H"],
                    draw=pinnacle_h2h["D"],
                    away_win=pinnacle_h2h["A"],
                    over_2_5=round(statistics.median(o25_prices), 3) if o25_prices else None,
                    under_2_5=round(statistics.median(u25_prices), 3) if u25_prices else None,
                )
            if h_prices and d_prices and a_prices:
                return MarketOdds(
                    available=True,
                    bookmaker="the_odds_api_median",
                    home_win=round(statistics.median(h_prices), 3),
                    draw=round(statistics.median(d_prices), 3),
                    away_win=round(statistics.median(a_prices), 3),
                    over_2_5=round(statistics.median(o25_prices), 3) if o25_prices else None,
                    under_2_5=round(statistics.median(u25_prices), 3) if u25_prices else None,
                )

        return MarketOdds(available=False)

    @staticmethod
    def _extract_odds_from_events(events: list[Any], home: TeamIdentity, away: TeamIdentity) -> MarketOdds | None:
        for ev in events:
            comps = ev.get("competitions", [])
            if not comps:
                continue
            comp = comps[0]
            competitors = comp.get("competitors", [])
            if len(competitors) != 2:
                continue
            h_comp = next((c for c in competitors if c.get("homeAway") == "home"), None)
            a_comp = next((c for c in competitors if c.get("homeAway") == "away"), None)
            if not h_comp or not a_comp:
                continue
            h_name = h_comp.get("team", {}).get("displayName", "")
            a_name = a_comp.get("team", {}).get("displayName", "")
            if not (_name_matches(h_name, home) and _name_matches(a_name, away)):
                continue

            for od in comp.get("odds") or []:
                if not isinstance(od, dict):
                    continue
                parsed = _extract_espn_odds_entry(od)
                if parsed is not None:
                    return parsed
        return None

    async def _fetch_espn_scoreboard(
        self,
        slug: str,
        dt: date,
        force_refresh: bool = False,
        retries_override: int | None = None,
    ) -> dict[str, Any] | None:
        date_compact = dt.strftime("%Y%m%d")
        cache_key = f"espn:scoreboard:{slug}:{date_compact}"
        data = self._cache_get(cache_key, force_refresh=force_refresh)
        if isinstance(data, dict):
            return data

        async def _fetch() -> dict[str, Any] | None:
            resp = await self._get_json(
                f"https://site.api.espn.com/apis/site/v2/sports/soccer/{slug}/scoreboard",
                params={"dates": date_compact},
                timeout_override=5.5,
                retries_override=retries_override,
            )
            if isinstance(resp, dict):
                self._cache_set(cache_key, resp, ODDS_TTL_SECONDS)
                return resp
            return None

        return await self._singleflight(cache_key, _fetch)

    async def _fetch_from_espn_public_odds(
        self,
        home: TeamIdentity,
        away: TeamIdentity,
        competition_code: str,
        kickoff_date: date,
        force_refresh: bool = False,
    ) -> MarketOdds:
        """Zero-key public ESPN scoreboard odds extractor (reuses upcoming cache first, then exact date, then +/-1d parallel)."""
        slug = ESPN_LEAGUE_SLUGS.get(competition_code) or ESPN_LEAGUE_SLUGS.get(home.league_code)
        if not slug:
            return MarketOdds(available=False)

        # Fast path: reuse raw events already fetched by upcoming fixtures picker (0.00s!)
        if not force_refresh:
            upcoming_events = self._cache_get(f"espn:upcoming_raw_events:{slug}")
            if isinstance(upcoming_events, list):
                hit = self._extract_odds_from_events(upcoming_events, home, away)
                if hit is not None:
                    return hit

        # Check exact kickoff date first (single-flight shared with match summary lookup)
        exact_data = await self._fetch_espn_scoreboard(slug, kickoff_date, force_refresh=force_refresh)
        if isinstance(exact_data, dict):
            hit = self._extract_odds_from_events(exact_data.get("events", []), home, away)
            if hit is not None:
                return hit

        # Only if not on exact date (e.g. UTC vs UTC+8 offset), check -1d and +1d in parallel
        adj_results = await asyncio.gather(
            self._fetch_espn_scoreboard(slug, kickoff_date - timedelta(days=1), force_refresh=force_refresh, retries_override=0),
            self._fetch_espn_scoreboard(slug, kickoff_date + timedelta(days=1), force_refresh=force_refresh, retries_override=0),
            return_exceptions=True,
        )
        for data in adj_results:
            if isinstance(data, dict):
                hit = self._extract_odds_from_events(data.get("events", []), home, away)
                if hit is not None:
                    return hit

        return MarketOdds(available=False)
