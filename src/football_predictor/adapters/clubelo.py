"""Cross-tier European club rating adapter: ClubElo primary + zero-key ESPN live standings Elo fallback."""

from __future__ import annotations

import asyncio
import csv
import difflib
import io
import re
from datetime import date

from football_predictor.adapters.base import BaseAdapter
from football_predictor.domain.config_loader import load_model_params
from football_predictor.domain.team_resolver import strip_accents

CLUBELO_TTL_SECONDS = 24 * 3600
CLUBELO_FAIL_TTL_SECONDS = 6 * 3600
STANDINGS_TTL_SECONDS = 12 * 3600

LEAGUE_BASE_ELO: dict[str, tuple[str, float]] = {
    "EPL": ("eng.1", 1765.0),
    "CHAMPIONSHIP": ("eng.2", 1585.0),
    "BUNDESLIGA": ("ger.1", 1715.0),
    "BUNDESLIGA2": ("ger.2", 1565.0),
    "LA_LIGA": ("esp.1", 1720.0),
    "LA_LIGA2": ("esp.2", 1545.0),
    "SERIE_A": ("ita.1", 1715.0),
    "SERIE_B": ("ita.2", 1535.0),
    "LIGUE_1": ("fra.1", 1675.0),
    "LIGUE_2": ("fra.2", 1520.0),
    "EREDIVISIE": ("ned.1", 1625.0),
    "PRIMEIRA_LIGA": ("por.1", 1630.0),
    "SCOTTISH_PREMIERSHIP": ("sco.1", 1545.0),
}

SISTER_LEAGUES: dict[str, list[str]] = {
    "EPL": ["EPL", "CHAMPIONSHIP"],
    "CHAMPIONSHIP": ["CHAMPIONSHIP", "EPL"],
    "BUNDESLIGA": ["BUNDESLIGA", "BUNDESLIGA2"],
    "BUNDESLIGA2": ["BUNDESLIGA2", "BUNDESLIGA"],
}


def _norm_club(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", strip_accents(name).strip().lower())


class ClubEloAdapter(BaseAdapter):
    """Fetch cross-tier European club Elo from ClubElo, automatically falling back to ESPN live standings Elo."""

    async def fetch_ratings_table(
        self,
        on_date: date | None = None,
        force_refresh: bool = False,
    ) -> dict[str, float]:
        target_date = on_date or date.today()
        date_str = target_date.strftime("%Y-%m-%d")
        cache_key = f"clubelo:table:{date_str}"

        cached = self._cache_get(cache_key, force_refresh=force_refresh)
        if isinstance(cached, dict):
            if cached.get("__unavailable__"):
                return {}
            if cached:
                return {k: float(v) for k, v in cached.items()}

        async def _fetch() -> dict[str, float]:
            # Fast 1.8s single-attempt probe so an unreachable ClubElo endpoint never stalls predictions
            text = await self._get_text(
                f"http://api.clubelo.com/{date_str}",
                timeout_override=1.8,
                retries_override=0,
            )
            if not text or "Club,Country" not in text[:120]:
                self._cache_set(cache_key, {"__unavailable__": True}, CLUBELO_FAIL_TTL_SECONDS)
                return {}

            ratings: dict[str, float] = {}
            reader = csv.DictReader(io.StringIO(text))
            for row in reader:
                club = (row.get("Club") or "").strip()
                elo_str = (row.get("Elo") or "").strip()
                if not club or not elo_str:
                    continue
                try:
                    elo_val = float(elo_str)
                except ValueError:
                    continue
                ratings[_norm_club(club)] = round(elo_val, 2)

            if ratings:
                self._cache_set(cache_key, ratings, CLUBELO_TTL_SECONDS)
            return ratings

        return await self._singleflight(cache_key, _fetch)

    async def fetch_espn_standings_elos(
        self,
        league_code: str,
        force_refresh: bool = False,
    ) -> dict[str, float]:
        """Estimate live Elo ratings directly from ESPN current league standings (PPG + GD/G + tier base)."""
        info = LEAGUE_BASE_ELO.get(league_code)
        if not info:
            return {}
        slug, base_elo = info
        cache_key = f"espn:standings_elo_v2:{slug}"
        cached = self._cache_get(cache_key, force_refresh=force_refresh)
        if isinstance(cached, dict) and cached:
            return {k: float(v) for k, v in cached.items()}

        async def _fetch() -> dict[str, float]:
            data = await self._get_json(
                f"https://site.api.espn.com/apis/v2/sports/soccer/{slug}/standings",
                timeout_override=6.0,
            )
            if not isinstance(data, dict):
                return {}

            entries = []
            for child in data.get("children", []):
                entries.extend(child.get("standings", {}).get("entries", []))
            if not entries and "standings" in data:
                entries = data["standings"].get("entries", [])

            st_cfg = load_model_params().get("anchor", {}).get("espn_standings_elo", {})
            ppg_slope = float(st_cfg.get("ppg_slope", 60.0))
            gd_slope = float(st_cfg.get("gd_slope", 88.0))
            shrink_games = max(1.0, float(st_cfg.get("shrink_games", 12.0)))

            ratings: dict[str, float] = {}
            for entry in entries:
                team = entry.get("team", {})
                stats = {s.get("name"): s.get("value") for s in entry.get("stats", []) if s.get("name")}
                gp = float(stats.get("gamesPlayed") or 0.0)
                pts = float(stats.get("points") or 0.0)
                gd = float(stats.get("pointDifferential") or 0.0)
                if gp <= 0:
                    est = base_elo
                else:
                    ppg = pts / gp
                    gd_pg = gd / gp
                    # Shrink early-season noise toward league base using backtest-calibrated slopes
                    reliability = min(1.0, gp / shrink_games)
                    est = base_elo + reliability * (ppg_slope * (ppg - 1.38) + gd_slope * gd_pg)
                est = round(max(1320.0, min(2080.0, est)), 1)
                for name in (team.get("displayName"), team.get("shortDisplayName"), team.get("name")):
                    if name:
                        ratings[_norm_club(str(name))] = est

            if ratings:
                self._cache_set(cache_key, ratings, STANDINGS_TTL_SECONDS)
            return ratings

        return await self._singleflight(cache_key, _fetch)

    async def get_team_elo(
        self,
        clubelo_name: str,
        display_en: str = "",
        league_code: str = "UNKNOWN",
        on_date: date | None = None,
        force_refresh: bool = False,
        default_elo: float = 1600.0,
    ) -> tuple[float, str]:
        """Return (elo_value, source_label). Uses ClubElo first, then ESPN live standings Elo fallback."""
        target_date = on_date or date.today()
        ce_cache_key = f"clubelo:table:{target_date.strftime('%Y-%m-%d')}"
        ce_cached = self._cache_get(ce_cache_key, force_refresh=force_refresh)

        # When ClubElo is uncached AND we know the league, race/overlap ClubElo probe with ESPN standings
        # so an unreachable ClubElo endpoint adds zero sequential fallback delay.
        prefetched_standings: dict[str, float] | None = None
        if ce_cached is None and league_code in LEAGUE_BASE_ELO:
            table, prefetched_standings = await asyncio.gather(
                self.fetch_ratings_table(on_date=target_date, force_refresh=force_refresh),
                self.fetch_espn_standings_elos(league_code, force_refresh=force_refresh),
            )
        else:
            table = await self.fetch_ratings_table(on_date=target_date, force_refresh=force_refresh)

        if table:
            for candidate in (clubelo_name, display_en):
                if not candidate:
                    continue
                norm = _norm_club(candidate)
                if norm in table:
                    return table[norm], "clubelo"
                close = difflib.get_close_matches(norm, list(table.keys()), n=1, cutoff=0.82)
                if close:
                    return table[close[0]], "clubelo_fuzzy"

        # Fallback: ESPN live league standings Elo estimation
        leagues_to_try = SISTER_LEAGUES.get(league_code, [league_code] if league_code in LEAGUE_BASE_ELO else [])
        for lc in leagues_to_try:
            if lc == league_code and prefetched_standings is not None:
                st_table = prefetched_standings
            else:
                st_table = await self.fetch_espn_standings_elos(lc, force_refresh=force_refresh)
            if not st_table:
                continue
            for candidate in (display_en, clubelo_name):
                if not candidate:
                    continue
                norm = _norm_club(candidate)
                if norm in st_table:
                    return st_table[norm], f"espn_standings:{lc}"
                close = difflib.get_close_matches(norm, list(st_table.keys()), n=1, cutoff=0.78)
                if close:
                    return st_table[close[0]], f"espn_standings:{lc}"

        # League tier base fallback if standings unavailable
        if league_code in LEAGUE_BASE_ELO:
            return LEAGUE_BASE_ELO[league_code][1], f"league_base:{league_code}"
        return default_elo, "default_offline"
