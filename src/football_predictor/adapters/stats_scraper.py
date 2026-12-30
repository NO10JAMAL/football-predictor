"""Advanced xG / player stats adapter (Understat public scrape) + free football-data.co.uk CSV helper."""

from __future__ import annotations

import csv
import io
import json
import re
from datetime import date, datetime
from typing import Any

from football_predictor.adapters.base import BaseAdapter
from football_predictor.domain.schemas import KeyPlayerStatus, RecentMatch, RoleGroup
from football_predictor.domain.team_resolver import TeamIdentity

STATS_TTL_SECONDS = 12 * 3600
STATS_FAIL_TTL_SECONDS = 24 * 3600

UNDERSTAT_LEAGUES = {"EPL", "BUNDESLIGA", "LA_LIGA", "SERIE_A", "LIGUE_1"}


class StatsScraperAdapter(BaseAdapter):
    """Best-effort public xG & key player enricher (gracefully degrades when blocked or non-Big5)."""

    async def enrich_recent_xg(
        self,
        team: TeamIdentity,
        recent_matches: list[RecentMatch],
        season_year: int | None = None,
        force_refresh: bool = False,
    ) -> tuple[list[RecentMatch], list[KeyPlayerStatus]]:
        """Attempt to enrich recent matches with Understat xG and extract Top-5 core players."""
        if team.league_code not in UNDERSTAT_LEAGUES:
            return recent_matches, []

        year = season_year or (date.today().year if date.today().month >= 8 else date.today().year - 1)
        slug = team.display_en.replace(" ", "_")
        cache_key = f"understat:team:{team.team_id}:{year}"

        cached = self._cache_get(cache_key, force_refresh=force_refresh)
        if not isinstance(cached, dict):
            async def _fetch() -> dict[str, Any]:
                html = await self._get_text(
                    f"https://understat.com/team/{slug}/{year}",
                    timeout_override=3.0,
                    retries_override=0,
                )
                if not html:
                    self._cache_set(cache_key, {"__unavailable__": True}, STATS_FAIL_TTL_SECONDS)
                    return {"__unavailable__": True}
                parsed = self._parse_understat_team_html(html)
                if not parsed.get("xg_by_date") and not parsed.get("key_players"):
                    # Understat SPA shell without embedded JSON -> negative-cache 24h so we don't stall repeatedly
                    self._cache_set(cache_key, {"__unavailable__": True}, STATS_FAIL_TTL_SECONDS)
                    return {"__unavailable__": True}
                self._cache_set(cache_key, parsed, STATS_TTL_SECONDS)
                return parsed

            cached = await self._singleflight(cache_key, _fetch)

        if not cached or cached.get("__unavailable__"):
            return recent_matches, []

        xg_by_date: dict[str, tuple[float, float]] = cached.get("xg_by_date", {})
        enriched: list[RecentMatch] = []
        for m in recent_matches:
            key = m.date.isoformat()
            if key in xg_by_date and m.xg_for is None:
                xgf, xga = xg_by_date[key]
                enriched.append(m.model_copy(update={"xg_for": xgf, "xg_against": xga}))
            else:
                enriched.append(m)

        players = [KeyPlayerStatus.model_validate(p) for p in cached.get("key_players", [])]
        return enriched, players

    @staticmethod
    def _parse_understat_team_html(html: str) -> dict[str, Any]:
        xg_by_date: dict[str, tuple[float, float]] = {}
        key_players: list[dict[str, Any]] = []

        dates_m = re.search(r"var\s+datesData\s*=\s*JSON\.parse\('([^']+)'\)", html)
        if dates_m:
            try:
                raw_json = dates_m.group(1).encode("utf-8").decode("unicode_escape")
                for row in json.loads(raw_json):
                    if not row.get("isResult"):
                        continue
                    dt = str(row.get("datetime", ""))[:10]
                    side = row.get("side", "h")
                    xg = row.get("xG", {})
                    xgf = float(xg.get(side, 0.0))
                    xga = float(xg.get("a" if side == "h" else "h", 0.0))
                    if dt:
                        xg_by_date[dt] = (round(xgf, 3), round(xga, 3))
            except Exception:
                pass

        players_m = re.search(r"var\s+playersData\s*=\s*JSON\.parse\('([^']+)'\)", html)
        if players_m:
            try:
                raw_json = players_m.group(1).encode("utf-8").decode("unicode_escape")
                plist = json.loads(raw_json)
                # Score players by minutes + xGChain involvement
                plist.sort(
                    key=lambda p: float(p.get("xGChain", 0.0)) + float(p.get("time", 0.0)) / 900.0,
                    reverse=True,
                )
                top5 = plist[:5]
                total_score = sum(max(1.0, float(p.get("xGChain", 0.0)) + 1.0) for p in top5) or 1.0
                for p in top5:
                    pos = str(p.get("position", "")).upper()
                    if any(c in pos for c in ("F", "S")):
                        role = RoleGroup.ATTACK
                    elif any(c in pos for c in ("D", "G")):
                        role = RoleGroup.DEFENSE
                    else:
                        role = RoleGroup.MIDFIELD
                    games = max(1, int(p.get("games", 1)))
                    ga = int(p.get("goals", 0)) + int(p.get("assists", 0))
                    w = (max(1.0, float(p.get("xGChain", 0.0)) + 1.0)) / total_score
                    key_players.append(
                        KeyPlayerStatus(
                            player_name=str(p.get("player_name", "Unknown")),
                            role_group=role,
                            importance_weight=round(w, 3),
                            season_ga_per_app=round(ga / games, 3),
                            recent5_ga=int(round((ga / games) * 5)),
                        ).model_dump(mode="json")
                    )
            except Exception:
                pass

        return {"xg_by_date": xg_by_date, "key_players": key_players}


def parse_football_data_co_uk_csv(csv_text: str) -> list[dict[str, Any]]:
    """Parse free historical match & Pinnacle/Bet365 closing odds CSV from football-data.co.uk."""
    rows: list[dict[str, Any]] = []
    reader = csv.DictReader(io.StringIO(csv_text))
    for row in reader:
        raw_date = (row.get("Date") or "").strip()
        home = (row.get("HomeTeam") or "").strip()
        away = (row.get("AwayTeam") or "").strip()
        fthg = row.get("FTHG")
        ftag = row.get("FTAG")
        if not (raw_date and home and away and fthg and ftag):
            continue
        parsed_date = None
        for fmt in ("%d/%m/%Y", "%d/%m/%y", "%Y-%m-%d"):
            try:
                parsed_date = datetime.strptime(raw_date, fmt).date()
                break
            except ValueError:
                continue
        if parsed_date is None:
            continue

        def _f(keys: tuple[str, ...]) -> float | None:
            for k in keys:
                val = (row.get(k) or "").strip()
                if val:
                    try:
                        return float(val)
                    except ValueError:
                        pass
            return None

        rows.append(
            {
                "date": parsed_date,
                "home_team": home,
                "away_team": away,
                "home_goals": int(fthg),
                "away_goals": int(ftag),
                "odds_home": _f(("PSH", "AvgH", "B365H")),
                "odds_draw": _f(("PSD", "AvgD", "B365D")),
                "odds_away": _f(("PSA", "AvgA", "B365A")),
                "odds_over_2_5": _f(("P>2.5", "Avg>2.5", "B365>2.5")),
                "odds_under_2_5": _f(("P<2.5", "Avg<2.5", "B365<2.5")),
            }
        )
    return rows
