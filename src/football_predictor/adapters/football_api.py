"""Fixtures, recent matches, schedule fitness, key players/injuries, H2H & upcoming schedules adapter.

Priority:
  1. API-Football v3 (free tier 100 req/day, if API_FOOTBALL_KEY configured)
  2. Football-Data.org v4 (free tier major leagues, if FOOTBALL_DATA_KEY configured)
  3. Zero-key ESPN public API (recent matches + roster/stats/injuries + upcoming fixtures across major leagues)
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from typing import Any

from football_predictor.adapters.base import BaseAdapter
from football_predictor.domain.schemas import (
    CompetitionType,
    H2HMeeting,
    KeyPlayerStatus,
    PlayerAvailability,
    RecentMatch,
    RoleGroup,
    ScheduleFitness,
)
from football_predictor.domain.team_resolver import TeamIdentity

FIXTURE_TTL_SECONDS = 6 * 3600

ESPN_LEAGUE_SLUGS: dict[str, str] = {
    "EPL": "eng.1",
    "CHAMPIONSHIP": "eng.2",
    "BUNDESLIGA": "ger.1",
    "BUNDESLIGA2": "ger.2",
    "LA_LIGA": "esp.1",
    "SERIE_A": "ita.1",
    "LIGUE_1": "fra.1",
    "EREDIVISIE": "ned.1",
    "PRIMEIRA_LIGA": "por.1",
    "SCOTTISH_PREMIERSHIP": "sco.1",
    "UCL": "uefa.champions",
    "UEL": "uefa.europa",
    "DFB_POKAL": "ger.dfb_pokal",
    "FA_CUP": "eng.fa",
}

SISTER_SLUGS: dict[str, list[str]] = {
    "EPL": ["eng.1", "eng.2"],
    "CHAMPIONSHIP": ["eng.2", "eng.1"],
    "BUNDESLIGA": ["ger.1", "ger.2"],
    "BUNDESLIGA2": ["ger.2", "ger.1"],
}


@dataclass
class TeamMatchDataBundle:
    recent_matches: list[RecentMatch] = field(default_factory=list)
    key_players: list[KeyPlayerStatus] = field(default_factory=list)
    schedule_fitness: ScheduleFitness = field(default_factory=lambda: ScheduleFitness(data_available=False))
    confirmed_lineup_available: bool = False
    source_name: str = "unavailable"
    resolved_league_code: str | None = None


def compute_schedule_fitness_from_matches(
    matches: list[RecentMatch],
    kickoff_date: date,
) -> ScheduleFitness:
    """Derive 7d/14d fixture congestion & rest days from recent competitive match dates."""
    past = sorted([m for m in matches if m.date < kickoff_date], key=lambda m: m.date, reverse=True)
    if not past:
        return ScheduleFitness(data_available=False)

    rest_days = max(0, (kickoff_date - past[0].date).days)
    m_7d = sum(1 for m in past if 0 < (kickoff_date - m.date).days <= 7)
    m_14d = sum(1 for m in past if 0 < (kickoff_date - m.date).days <= 14)

    prev = past[0]
    long_haul = (not prev.is_home) and prev.competition_type in (CompetitionType.UCL, CompetitionType.UEL_UECL)

    return ScheduleFitness(
        rest_days=rest_days,
        matches_last_7d=m_7d,
        matches_last_14d=m_14d,
        prev_match_extra_time=False,
        prev_match_long_haul_away=long_haul,
        prev_match_starter_overlap=None,
        data_available=True,
    )


def _map_comp_type(name: str) -> CompetitionType:
    low = name.lower()
    if "champions league" in low or "uefa.champions" in low:
        return CompetitionType.UCL
    if "europa" in low or "conference" in low:
        return CompetitionType.UEL_UECL
    if any(k in low for k in ("cup", "pokal", "copa", "coppa", "coupe", "trophy", "fa")):
        return CompetitionType.DOMESTIC_CUP_LATE
    if any(k in low for k in ("2.", "championship", "segunda", "serie b", "ligue 2", "eng.2", "ger.2")):
        return CompetitionType.LEAGUE_TIER2
    return CompetitionType.LEAGUE_TIER1


def _parse_espn_roster_to_key_players(roster_json: dict[str, Any]) -> list[KeyPlayerStatus]:
    """Extract Top 5 core outfield/GK players + injury availability from ESPN public team roster JSON."""
    athletes = roster_json.get("athletes", [])
    if not athletes:
        return []

    scored: list[tuple[float, KeyPlayerStatus]] = []
    for ath in athletes:
        name = str(ath.get("displayName") or ath.get("fullName") or "").strip()
        if not name:
            continue
        pos_abbr = str(ath.get("position", {}).get("abbreviation", "M")).upper()
        if pos_abbr in ("F", "FW", "ST", "CF", "LW", "RW"):
            role = RoleGroup.ATTACK
        elif pos_abbr in ("D", "DF", "CB", "LB", "RB", "G", "GK"):
            role = RoleGroup.DEFENSE
        else:
            role = RoleGroup.MIDFIELD

        cats = (ath.get("statistics") or {}).get("splits", {}).get("categories", [])
        stats: dict[str, float] = {}
        for cat in cats:
            for st in cat.get("stats", []):
                sname = st.get("name")
                val = st.get("value")
                if sname and val is not None:
                    try:
                        stats[sname] = float(val)
                    except (TypeError, ValueError):
                        pass

        apps = stats.get("appearances", 0.0)
        sub_ins = stats.get("subIns", 0.0)
        starts = max(0.0, apps - sub_ins)
        goals = stats.get("totalGoals", 0.0)
        assists = stats.get("goalAssists", 0.0)
        sot = stats.get("shotsOnTarget", 0.0)
        saves = stats.get("saves", 0.0)

        # Skip squad fringe players with minimal minutes
        if apps < 3:
            continue

        # Importance heuristic combining starts + attacking output + GK saves
        ga_total = goals + assists
        impact = starts * 1.1 + apps * 0.4 + ga_total * 2.6 + sot * 0.18 + saves * 0.12

        # Detect live injuries from ESPN athlete object
        injuries = ath.get("injuries") or []
        avail = PlayerAvailability.PROBABLE
        missed = 0
        if injuries:
            inj_status = str(injuries[0].get("status", "")).lower()
            if any(k in inj_status for k in ("out", "suspended", "red card")):
                avail = PlayerAvailability.OUT
                missed = 1
            elif any(k in inj_status for k in ("questionable", "doubtful", "day-to-day")):
                avail = PlayerAvailability.DOUBTFUL

        ga_per_app = ga_total / max(1.0, apps)
        # Mild form signal when attacking efficiency is strong or quiet
        recent5_ga_est = int(round(ga_per_app * 5.0))

        scored.append(
            (
                impact,
                KeyPlayerStatus(
                    player_name=name,
                    role_group=role,
                    importance_weight=0.2,  # normalized below
                    season_base_rating=None,
                    recent5_avg_rating=None,
                    recent5_ga=recent5_ga_est,
                    season_ga_per_app=round(ga_per_app, 3),
                    availability=avail,
                    missed_consecutive_matches=missed,
                    replacement_drop_factor=0.72 if impact > 20 else 0.62,
                ),
            )
        )

    if not scored:
        return []

    scored.sort(key=lambda item: item[0], reverse=True)
    # Pick balanced spine: top 2 ATTACK, top 1 MIDFIELD, top 2 DEFENSE (fill from best overall if scarce)
    selected: list[tuple[float, KeyPlayerStatus]] = []
    used_names: set[str] = set()
    quotas = [(RoleGroup.ATTACK, 2), (RoleGroup.MIDFIELD, 1), (RoleGroup.DEFENSE, 2)]
    for grp, quota in quotas:
        count = 0
        for sc, p in scored:
            if p.role_group == grp and p.player_name not in used_names:
                selected.append((sc, p))
                used_names.add(p.player_name)
                count += 1
                if count >= quota:
                    break
    for sc, p in scored:
        if len(selected) >= 5:
            break
        if p.player_name not in used_names:
            selected.append((sc, p))
            used_names.add(p.player_name)

    total_imp = sum(sc for sc, _ in selected) or 1.0
    return [
        p.model_copy(update={"importance_weight": round(sc / total_imp, 3)})
        for sc, p in selected[:5]
    ]


class FootballDataAdapter(BaseAdapter):
    """Unified adapter for recent match history, schedule load, key players, H2H, and upcoming fixtures."""

    async def fetch_team_bundle(
        self,
        team: TeamIdentity,
        kickoff_date: date,
        force_refresh: bool = False,
    ) -> TeamMatchDataBundle:
        # Track 1: API-Football v3 (if key configured)
        if self.settings.api_football_key.strip():
            bundle = await self._fetch_from_api_football(team, kickoff_date, force_refresh=force_refresh)
            if bundle.recent_matches:
                return bundle

        # Track 2: Football-Data.org v4 (if key configured)
        if self.settings.football_data_key.strip():
            bundle = await self._fetch_from_football_data_org(team, kickoff_date, force_refresh=force_refresh)
            if bundle.recent_matches:
                return bundle

        # Track 3: Zero-key ESPN public schedule + roster/stats/injuries
        return await self._fetch_from_espn_public(team, kickoff_date, force_refresh=force_refresh)

    async def prewarm_league_teams(self, league_code: str = "EPL") -> None:
        """Pre-warm ESPN league teams list cache in background for instant team_id resolution."""
        slug = ESPN_LEAGUE_SLUGS.get(league_code)
        if not slug:
            return
        await self._fetch_espn_teams_list(slug)

    async def _fetch_espn_teams_list(self, slug: str) -> dict[str, Any] | None:
        teams_cache_key = f"espn:teams_list:{slug}"
        teams_data = self._cache_get(teams_cache_key)
        if isinstance(teams_data, dict):
            return teams_data

        async def _fetch() -> dict[str, Any] | None:
            resp = await self._get_json(
                f"https://site.api.espn.com/apis/site/v2/sports/soccer/{slug}/teams",
                timeout_override=5.5,
            )
            if isinstance(resp, dict):
                self._cache_set(teams_cache_key, resp, 24 * 3600)
                return resp
            return None

        return await self._singleflight(teams_cache_key, _fetch)

    async def fetch_upcoming_fixtures(
        self,
        league_code: str = "EPL",
        days_ahead: int = 7,
        force_refresh: bool = False,
    ) -> list[dict[str, Any]]:
        """Fetch real upcoming matches (next N days) from zero-key ESPN public scoreboard."""
        slug = ESPN_LEAGUE_SLUGS.get(league_code, "eng.1")
        cache_key = f"espn:upcoming:{slug}:{date.today().isoformat()}"
        cached = self._cache_get(cache_key, force_refresh=force_refresh)
        if isinstance(cached, list):
            return cached

        async def _fetch() -> list[dict[str, Any]]:
            # Query single-day scoreboards in parallel (ESPN soccer scoreboard returns HTTP 400 on date ranges)
            today = date.today()
            n_days = max(1, min(days_ahead, 7))
            base_url = f"https://site.api.espn.com/apis/site/v2/sports/soccer/{slug}/scoreboard"
            day_strs = [(today + timedelta(days=i)).strftime("%Y%m%d") for i in range(n_days)]

            urls_params: list[tuple[str, dict[str, Any] | None]] = [
                (base_url, {"dates": d_str}) for d_str in day_strs
            ]
            responses = await self._get_json_many(
                urls_params, timeout_override=5.5, retries_override=0, concurrency=7
            )

            seen_ids: set[str] = set()
            fixtures: list[dict[str, Any]] = []
            raw_events: list[dict[str, Any]] = []
            for d_str, resp in zip(day_strs, responses):
                if not isinstance(resp, dict):
                    continue
                # Populate per-day scoreboard cache so odds_provider & match summary reuse it in 0.00s
                self._cache_set(f"espn:scoreboard:{slug}:{d_str}", resp, 2 * 3600)
                for ev in resp.get("events", []):
                    ev_id = str(ev.get("id", ""))
                    if not ev_id or ev_id in seen_ids:
                        continue
                    comps = ev.get("competitions", [])
                    if not comps:
                        continue
                    comp = comps[0]
                    state = comp.get("status", {}).get("type", {}).get("state", "")
                    if state not in ("pre", "in"):
                        continue
                    competitors = comp.get("competitors", [])
                    if len(competitors) != 2:
                        continue
                    h_c = next((c for c in competitors if c.get("homeAway") == "home"), None)
                    a_c = next((c for c in competitors if c.get("homeAway") == "away"), None)
                    if not h_c or not a_c:
                        continue
                    seen_ids.add(ev_id)
                    raw_events.append(ev)
                    dt_raw = str(ev.get("date", ""))
                    kickoff_iso = dt_raw[:10]
                    odds_raw = [o for o in (comp.get("odds") or []) if isinstance(o, dict)]
                    has_odds = any(
                        bool(o.get("moneyline")) or (o.get("homeTeamOdds", {}).get("moneyLine") is not None)
                        for o in odds_raw
                    )
                    h_tm = h_c.get("team", {}) or {}
                    a_tm = a_c.get("team", {}) or {}
                    v_obj = comp.get("venue") or {}
                    v_name = v_obj.get("fullName") or ""
                    fixtures.append(
                        {
                            "event_id": ev_id,
                            "league_code": league_code,
                            "kickoff_date": kickoff_iso,
                            "kickoff_utc": dt_raw,
                            "home_team_en": h_tm.get("displayName", ""),
                            "away_team_en": a_tm.get("displayName", ""),
                            "home_logo": h_tm.get("logo"),
                            "away_logo": a_tm.get("logo"),
                            "home_color": h_tm.get("color"),
                            "home_alt_color": h_tm.get("alternateColor"),
                            "away_color": a_tm.get("color"),
                            "away_alt_color": a_tm.get("alternateColor"),
                            "venue": v_name,
                            "short_name": ev.get("shortName", ""),
                            "has_live_odds": has_odds,
                            "status_detail": comp.get("status", {}).get("type", {}).get("shortDetail", ""),
                        }
                    )

            fixtures.sort(key=lambda x: x["kickoff_utc"])
            if fixtures:
                self._cache_set(cache_key, fixtures, 1800)
                # Also cache raw events so clicking any match reuses odds & event_id in 0.00s!
                self._cache_set(f"espn:upcoming_raw_events:{slug}", raw_events, 1800)
            return fixtures

        return await self._singleflight(cache_key, _fetch)

    async def fetch_h2h(
        self,
        home: TeamIdentity,
        away: TeamIdentity,
        force_refresh: bool = False,
    ) -> list[H2HMeeting]:
        if not self.settings.api_football_key.strip():
            return []

        cache_key = f"apifootball:h2h:{home.team_id}:{away.team_id}"
        cached = self._cache_get(cache_key, force_refresh=force_refresh)
        if isinstance(cached, list):
            return [H2HMeeting.model_validate(item) for item in cached]

        h_id = await self._resolve_apifootball_team_id(home)
        a_id = await self._resolve_apifootball_team_id(away)
        if not h_id or not a_id:
            return []

        data = await self._get_json(
            "https://v3.football.api-sports.io/fixtures/headtohead",
            params={"h2h": f"{h_id}-{a_id}", "last": 8},
            headers={"x-apisports-key": self.settings.api_football_key.strip()},
        )
        meetings: list[H2HMeeting] = []
        for fx in (data or {}).get("response", []):
            status = fx.get("fixture", {}).get("status", {}).get("short", "")
            if status not in ("FT", "AET", "PEN"):
                continue
            dt_str = fx.get("fixture", {}).get("date", "")[:10]
            goals = fx.get("goals", {})
            if goals.get("home") is None or goals.get("away") is None:
                continue
            league_name = fx.get("league", {}).get("name", "")
            fx_home_id = fx.get("teams", {}).get("home", {}).get("id")
            meetings.append(
                H2HMeeting(
                    date=date.fromisoformat(dt_str),
                    home_team_id=home.team_id if fx_home_id == h_id else away.team_id,
                    away_team_id=away.team_id if fx_home_id == h_id else home.team_id,
                    home_goals=int(goals["home"]),
                    away_goals=int(goals["away"]),
                    is_friendly="friendly" in league_name.lower(),
                )
            )
        if meetings:
            self._cache_set(cache_key, [m.model_dump(mode="json") for m in meetings], FIXTURE_TTL_SECONDS)
        return meetings

    async def _resolve_apifootball_team_id(self, team: TeamIdentity) -> int | None:
        cache_key = f"apifootball:teamid:{team.team_id}"
        cached = self._cache_get(cache_key)
        if isinstance(cached, int):
            return cached
        data = await self._get_json(
            "https://v3.football.api-sports.io/teams",
            params={"search": team.display_en},
            headers={"x-apisports-key": self.settings.api_football_key.strip()},
        )
        items = (data or {}).get("response", [])
        if items:
            tid = int(items[0]["team"]["id"])
            self._cache_set(cache_key, tid, 30 * 24 * 3600)
            return tid
        return None

    async def _fetch_from_api_football(
        self,
        team: TeamIdentity,
        kickoff_date: date,
        force_refresh: bool = False,
    ) -> TeamMatchDataBundle:
        cache_key = f"apifootball:recent:{team.team_id}:{kickoff_date.isoformat()}"
        cached = self._cache_get(cache_key, force_refresh=force_refresh)
        if isinstance(cached, dict):
            recent = [RecentMatch.model_validate(m) for m in cached.get("recent_matches", [])]
            players = [KeyPlayerStatus.model_validate(p) for p in cached.get("key_players", [])]
            sched = compute_schedule_fitness_from_matches(recent, kickoff_date)
            return TeamMatchDataBundle(
                recent_matches=recent,
                key_players=players,
                schedule_fitness=sched,
                confirmed_lineup_available=bool(cached.get("confirmed_lineup_available", False)),
                source_name="api_football",
            )

        tid = await self._resolve_apifootball_team_id(team)
        if not tid:
            return TeamMatchDataBundle()

        headers = {"x-apisports-key": self.settings.api_football_key.strip()}
        fx_data = await self._get_json(
            "https://v3.football.api-sports.io/fixtures",
            params={"team": tid, "last": 8},
            headers=headers,
        )
        recent: list[RecentMatch] = []
        for fx in (fx_data or {}).get("response", []):
            dt_str = fx.get("fixture", {}).get("date", "")[:10]
            if not dt_str:
                continue
            m_date = date.fromisoformat(dt_str)
            if m_date >= kickoff_date:
                continue
            goals = fx.get("goals", {})
            if goals.get("home") is None or goals.get("away") is None:
                continue
            is_home = fx.get("teams", {}).get("home", {}).get("id") == tid
            opp_name = (
                fx.get("teams", {}).get("away", {}).get("name", "Unknown")
                if is_home
                else fx.get("teams", {}).get("home", {}).get("name", "Unknown")
            )
            recent.append(
                RecentMatch(
                    date=m_date,
                    opponent_name=opp_name,
                    is_home=is_home,
                    competition_type=_map_comp_type(fx.get("league", {}).get("name", "")),
                    goals_for=int(goals["home"] if is_home else goals["away"]),
                    goals_against=int(goals["away"] if is_home else goals["home"]),
                )
            )

        inj_data = await self._get_json(
            "https://v3.football.api-sports.io/injuries",
            params={"team": tid, "date": kickoff_date.isoformat()},
            headers=headers,
        )
        players: list[KeyPlayerStatus] = []
        seen_names: set[str] = set()
        for item in (inj_data or {}).get("response", [])[:5]:
            pname = item.get("player", {}).get("name", "").strip()
            if not pname or pname in seen_names:
                continue
            seen_names.add(pname)
            reason = (item.get("player", {}).get("type") or "").lower()
            avail = PlayerAvailability.DOUBTFUL if "questionable" in reason else PlayerAvailability.OUT
            players.append(
                KeyPlayerStatus(
                    player_name=pname,
                    role_group=RoleGroup.MIDFIELD,
                    importance_weight=0.20,
                    availability=avail,
                    missed_consecutive_matches=1,
                )
            )

        if recent or players:
            self._cache_set(
                cache_key,
                {
                    "recent_matches": [m.model_dump(mode="json") for m in recent],
                    "key_players": [p.model_dump(mode="json") for p in players],
                    "confirmed_lineup_available": False,
                },
                FIXTURE_TTL_SECONDS,
            )

        return TeamMatchDataBundle(
            recent_matches=recent,
            key_players=players,
            schedule_fitness=compute_schedule_fitness_from_matches(recent, kickoff_date),
            confirmed_lineup_available=False,
            source_name="api_football",
        )

    async def _fetch_from_football_data_org(
        self,
        team: TeamIdentity,
        kickoff_date: date,
        force_refresh: bool = False,
    ) -> TeamMatchDataBundle:
        cache_key = f"fdorg:recent:{team.team_id}:{kickoff_date.isoformat()}"
        cached = self._cache_get(cache_key, force_refresh=force_refresh)
        if isinstance(cached, list):
            recent = [RecentMatch.model_validate(m) for m in cached]
            return TeamMatchDataBundle(
                recent_matches=recent,
                schedule_fitness=compute_schedule_fitness_from_matches(recent, kickoff_date),
                source_name="football_data_org",
            )

        comp_map = {"EPL": "PL", "BUNDESLIGA": "BL1", "LA_LIGA": "PD", "SERIE_A": "SA", "LIGUE_1": "FL1", "CHAMPIONSHIP": "ELC"}
        fd_comp = comp_map.get(team.league_code)
        if not fd_comp:
            return TeamMatchDataBundle()

        headers = {"X-Auth-Token": self.settings.football_data_key.strip()}
        teams_resp = await self._get_json(f"https://api.football-data.org/v4/competitions/{fd_comp}/teams", headers=headers)
        target_id: int | None = None
        en_low = team.display_en.lower()
        for t in (teams_resp or {}).get("teams", []):
            names = [t.get("name", ""), t.get("shortName", ""), t.get("tla", "")]
            if any(en_low in n.lower() or n.lower() in en_low for n in names if n):
                target_id = int(t["id"])
                break
        if not target_id:
            return TeamMatchDataBundle()

        m_resp = await self._get_json(
            f"https://api.football-data.org/v4/teams/{target_id}/matches",
            params={"status": "FINISHED", "limit": 8},
            headers=headers,
        )
        recent: list[RecentMatch] = []
        for m in (m_resp or {}).get("matches", []):
            dt_str = (m.get("utcDate") or "")[:10]
            if not dt_str:
                continue
            m_date = date.fromisoformat(dt_str)
            if m_date >= kickoff_date:
                continue
            ft = m.get("score", {}).get("fullTime", {})
            if ft.get("home") is None or ft.get("away") is None:
                continue
            is_home = m.get("homeTeam", {}).get("id") == target_id
            opp_name = m.get("awayTeam", {}).get("name", "Unknown") if is_home else m.get("homeTeam", {}).get("name", "Unknown")
            recent.append(
                RecentMatch(
                    date=m_date,
                    opponent_name=opp_name,
                    is_home=is_home,
                    competition_type=_map_comp_type(m.get("competition", {}).get("name", "")),
                    goals_for=int(ft["home"] if is_home else ft["away"]),
                    goals_against=int(ft["away"] if is_home else ft["home"]),
                )
            )
        if recent:
            self._cache_set(cache_key, [m.model_dump(mode="json") for m in recent], FIXTURE_TTL_SECONDS)
        return TeamMatchDataBundle(
            recent_matches=recent,
            schedule_fitness=compute_schedule_fitness_from_matches(recent, kickoff_date),
            source_name="football_data_org",
        )

    async def _fetch_from_espn_public(
        self,
        team: TeamIdentity,
        kickoff_date: date,
        force_refresh: bool = False,
    ) -> TeamMatchDataBundle:
        """Zero-key public ESPN team schedule + roster/stats/injuries fallback."""
        slugs_to_try = SISTER_SLUGS.get(team.league_code)
        if not slugs_to_try:
            primary = ESPN_LEAGUE_SLUGS.get(team.league_code)
            slugs_to_try = [primary] if primary else ["eng.1", "ger.1", "esp.1", "ita.1", "fra.1"]

        cache_key = f"espn:bundle_v2:{team.team_id}:{kickoff_date.isoformat()}"
        cached = self._cache_get(cache_key, force_refresh=force_refresh)
        if isinstance(cached, dict):
            recent = [RecentMatch.model_validate(m) for m in cached.get("recent_matches", [])]
            players = [KeyPlayerStatus.model_validate(p) for p in cached.get("key_players", [])]
            return TeamMatchDataBundle(
                recent_matches=recent,
                key_players=players,
                schedule_fitness=compute_schedule_fitness_from_matches(recent, kickoff_date),
                source_name="espn_public",
                resolved_league_code=cached.get("resolved_league_code"),
            )

        espn_team_id: str | None = None
        matched_slug: str | None = None
        en_low = team.display_en.lower()
        clubelo_low = team.clubelo_name.lower()

        for slug in slugs_to_try:
            teams_data = await self._fetch_espn_teams_list(slug)
            if not isinstance(teams_data, dict):
                continue

            for sport in teams_data.get("sports", []):
                for lg in sport.get("leagues", []):
                    for wrapper in lg.get("teams", []):
                        t = wrapper.get("team", {})
                        candidates = [t.get("displayName", ""), t.get("shortDisplayName", ""), t.get("name", "")]
                        if any(
                            en_low in c.lower() or c.lower() in en_low or clubelo_low in c.lower()
                            for c in candidates
                            if c
                        ):
                            espn_team_id = str(t.get("id"))
                            matched_slug = slug
                            break
                    if espn_team_id:
                        break
                if espn_team_id:
                    break
            if espn_team_id:
                break

        if not espn_team_id or not matched_slug:
            stale = self._cache_get(cache_key, force_refresh=False, allow_stale=True)
            if isinstance(stale, dict):
                recent_s = [RecentMatch.model_validate(m) for m in stale.get("recent_matches", [])]
                players_s = [KeyPlayerStatus.model_validate(p) for p in stale.get("key_players", [])]
                return TeamMatchDataBundle(
                    recent_matches=recent_s,
                    key_players=players_s,
                    schedule_fitness=compute_schedule_fitness_from_matches(recent_s, kickoff_date),
                    source_name="espn_public_stale",
                    resolved_league_code=stale.get("resolved_league_code"),
                )
            return TeamMatchDataBundle()

        sched_url = f"https://site.api.espn.com/apis/site/v2/sports/soccer/{matched_slug}/teams/{espn_team_id}/schedule"
        roster_url = f"https://site.api.espn.com/apis/site/v2/sports/soccer/{matched_slug}/teams/{espn_team_id}/roster"
        sched_data, roster_data = await asyncio.gather(
            self._get_json(sched_url, timeout_override=6.0),
            self._get_json(roster_url, timeout_override=6.0),
            return_exceptions=True,
        )

        recent: list[RecentMatch] = []
        event_ids_by_date: list[tuple[date, str]] = []
        if isinstance(sched_data, dict):
            for ev in sched_data.get("events", []):
                dt_raw = ev.get("date", "")
                if not dt_raw:
                    continue
                try:
                    m_date = datetime.fromisoformat(dt_raw.replace("Z", "+00:00")).date()
                except ValueError:
                    continue
                if m_date >= kickoff_date:
                    continue
                comps = ev.get("competitions", [])
                if not comps:
                    continue
                comp = comps[0]
                if not comp.get("status", {}).get("type", {}).get("completed", False):
                    continue
                competitors = comp.get("competitors", [])
                if len(competitors) != 2:
                    continue
                self_c = next((c for c in competitors if str(c.get("team", {}).get("id")) == espn_team_id), None)
                opp_c = next((c for c in competitors if str(c.get("team", {}).get("id")) != espn_team_id), None)
                if not self_c or not opp_c:
                    continue
                try:
                    s_self = self_c.get("score")
                    s_opp = opp_c.get("score")
                    gf = int(float(s_self.get("value", 0) if isinstance(s_self, dict) else s_self))
                    ga = int(float(s_opp.get("value", 0) if isinstance(s_opp, dict) else s_opp))
                except (TypeError, ValueError):
                    continue
                comp_name = (
                    ev.get("league", {}).get("name")
                    or ev.get("seasonType", {}).get("name")
                    or matched_slug
                )
                ev_id = str(ev.get("id", ""))
                if ev_id:
                    event_ids_by_date.append((m_date, ev_id))
                recent.append(
                    RecentMatch(
                        date=m_date,
                        opponent_name=opp_c.get("team", {}).get("displayName", "Unknown"),
                        is_home=self_c.get("homeAway") == "home",
                        competition_type=_map_comp_type(str(comp_name)),
                        goals_for=gf,
                        goals_against=ga,
                    )
                )

        recent.sort(key=lambda m: m.date, reverse=True)
        recent = recent[:8]

        # Enrich the latest 4 completed matches with shotsOnTarget / redCards / shot-quality xG proxy (cached permanently!)
        if recent and event_ids_by_date:
            ev_map = {d: eid for d, eid in event_ids_by_date}
            recent = await self._enrich_espn_recent_boxscores(matched_slug, espn_team_id, recent, ev_map)

        players = _parse_espn_roster_to_key_players(roster_data) if isinstance(roster_data, dict) else []

        slug_to_code = {v: k for k, v in ESPN_LEAGUE_SLUGS.items()}
        resolved_lc = slug_to_code.get(matched_slug, team.league_code)

        if recent or players:
            self._cache_set(
                cache_key,
                {
                    "recent_matches": [m.model_dump(mode="json") for m in recent],
                    "key_players": [p.model_dump(mode="json") for p in players],
                    "resolved_league_code": resolved_lc,
                },
                FIXTURE_TTL_SECONDS,
            )
        return TeamMatchDataBundle(
            recent_matches=recent,
            key_players=players,
            schedule_fitness=compute_schedule_fitness_from_matches(recent, kickoff_date),
            source_name="espn_public" if (recent or players) else "unavailable",
            resolved_league_code=resolved_lc,
        )

    async def _enrich_espn_recent_boxscores(
        self,
        slug: str,
        espn_team_id: str,
        recent: list[RecentMatch],
        ev_map: dict[date, str],
    ) -> list[RecentMatch]:
        """Fetch completed match boxscores (shotsOnTarget, totalShots, penalties, redCards) to compute shot-quality xG."""
        to_fetch: list[tuple[int, str]] = []
        cached_stats: dict[int, dict[str, Any]] = {}
        for idx, m in enumerate(recent[:6]):
            eid = ev_map.get(m.date)
            if not eid:
                continue
            ev_hit = self._cache_get(f"espn:boxscore_ev:{eid}")
            if isinstance(ev_hit, dict) and espn_team_id in ev_hit:
                cached_stats[idx] = ev_hit[espn_team_id]
                continue
            ck = f"espn:boxscore:{eid}:{espn_team_id}"
            hit = self._cache_get(ck)
            if isinstance(hit, dict):
                cached_stats[idx] = hit
            else:
                to_fetch.append((idx, eid))

        if to_fetch:
            reqs = [
                (f"https://site.api.espn.com/apis/site/v2/sports/soccer/{slug}/summary", {"event": eid})
                for _, eid in to_fetch
            ]
            # Fast single-attempt concurrent fetch over shared keep-alive pool; cached 30 days once fetched
            resps = await self._get_json_many(reqs, timeout_override=4.5, retries_override=0, concurrency=6)
            for (idx, eid), data in zip(to_fetch, resps):
                if not isinstance(data, dict):
                    continue
                bt = (data.get("boxscore") or {}).get("teams") or []
                if len(bt) != 2:
                    continue

                def _parse_team_stats(box: dict[str, Any]) -> tuple[int, float, bool]:
                    st = {s.get("name"): s.get("displayValue") for s in box.get("statistics", []) if s.get("name")}
                    sot = int(float(st.get("shotsOnTarget") or 0))
                    tot = int(float(st.get("totalShots") or sot))
                    pks = int(float(st.get("penaltyKickShots") or 0))
                    reds = int(float(st.get("redCards") or 0))
                    off_t = max(0, tot - sot)
                    # Calibrated shot-quality expected goals proxy
                    est_xg = round(0.29 * sot + 0.045 * off_t + 0.72 * pks, 3)
                    return sot, est_xg, reds > 0

                t0_id = str(bt[0].get("team", {}).get("id", ""))
                t1_id = str(bt[1].get("team", {}).get("id", ""))
                sot0, xg0, red0 = _parse_team_stats(bt[0])
                sot1, xg1, red1 = _parse_team_stats(bt[1])
                any_red = red0 or red1

                # Cache BOTH teams in this completed match permanently (30 days) for zero duplicate work
                ev_payload = {
                    t0_id: {
                        "shots_on_target_for": sot0,
                        "shots_on_target_against": sot1,
                        "xg_for": xg0,
                        "xg_against": xg1,
                        "red_card_before_60m": any_red,
                    },
                    t1_id: {
                        "shots_on_target_for": sot1,
                        "shots_on_target_against": sot0,
                        "xg_for": xg1,
                        "xg_against": xg0,
                        "red_card_before_60m": any_red,
                    },
                }
                self._cache_set(f"espn:boxscore_ev:{eid}", ev_payload, 30 * 24 * 3600)
                if espn_team_id in ev_payload:
                    cached_stats[idx] = ev_payload[espn_team_id]

        out: list[RecentMatch] = []
        for idx, m in enumerate(recent):
            st = cached_stats.get(idx)
            if st:
                out.append(
                    m.model_copy(
                        update={
                            "shots_on_target_for": st["shots_on_target_for"],
                            "shots_on_target_against": st["shots_on_target_against"],
                            "xg_for": m.xg_for if m.xg_for is not None else st["xg_for"],
                            "xg_against": m.xg_against if m.xg_against is not None else st["xg_against"],
                            "red_card_before_60m": m.red_card_before_60m or bool(st["red_card_before_60m"]),
                        }
                    )
                )
            else:
                out.append(m)
        return out

    @staticmethod
    def _find_event_id_in_events(
        events: list[Any],
        h_en: str,
        a_en: str,
        h_ce: str,
        a_ce: str,
    ) -> str | None:
        for ev in events:
            comps = ev.get("competitions", [])
            if not comps:
                continue
            competitors = comps[0].get("competitors", [])
            if len(competitors) != 2:
                continue
            hc = next((c for c in competitors if c.get("homeAway") == "home"), None)
            ac = next((c for c in competitors if c.get("homeAway") == "away"), None)
            if not hc or not ac:
                continue
            hn = str(hc.get("team", {}).get("displayName", "")).lower()
            an = str(ac.get("team", {}).get("displayName", "")).lower()
            if (h_en in hn or hn in h_en or h_ce in hn) and (a_en in an or an in a_en or a_ce in an):
                return str(ev.get("id", ""))
        return None

    async def _fetch_espn_scoreboard_cached(
        self,
        slug: str,
        dt: date,
        retries_override: int | None = None,
    ) -> dict[str, Any] | None:
        d_str = dt.strftime("%Y%m%d")
        ck = f"espn:scoreboard:{slug}:{d_str}"
        sb = self._cache_get(ck, force_refresh=False)
        if isinstance(sb, dict):
            return sb

        async def _fetch() -> dict[str, Any] | None:
            resp = await self._get_json(
                f"https://site.api.espn.com/apis/site/v2/sports/soccer/{slug}/scoreboard",
                params={"dates": d_str},
                timeout_override=5.5,
                retries_override=retries_override,
            )
            if isinstance(resp, dict):
                self._cache_set(ck, resp, 2 * 3600)
                return resp
            return None

        return await self._singleflight(ck, _fetch)

    async def fetch_espn_match_summary_enrichment(
        self,
        home: TeamIdentity,
        away: TeamIdentity,
        competition_code: str,
        kickoff_date: date,
        force_refresh: bool = False,
    ) -> dict[str, Any]:
        """Extract zero-key 5-year H2H meetings and confirmed starting XI (when released ~60m before kickoff)."""
        slug = ESPN_LEAGUE_SLUGS.get(competition_code) or ESPN_LEAGUE_SLUGS.get(home.league_code)
        if not slug:
            return {"h2h": [], "home_starters": [], "away_starters": []}

        ev_id: str | None = None
        h_en = home.display_en.lower()
        a_en = away.display_en.lower()
        h_ce = home.clubelo_name.lower()
        a_ce = away.clubelo_name.lower()

        # Fast path: reuse event_id from upcoming fixtures cache (0.00s!)
        upcoming_events = self._cache_get(f"espn:upcoming_raw_events:{slug}")
        if isinstance(upcoming_events, list):
            ev_id = self._find_event_id_in_events(upcoming_events, h_en, a_en, h_ce, a_ce)

        # Fallback 1: check exact kickoff date (single-flight shared with odds_provider!)
        if not ev_id:
            sb = await self._fetch_espn_scoreboard_cached(slug, kickoff_date)
            if isinstance(sb, dict):
                ev_id = self._find_event_id_in_events(sb.get("events", []), h_en, a_en, h_ce, a_ce)

        # Fallback 2: check -1d and +1d in parallel
        if not ev_id:
            adj_sbs = await asyncio.gather(
                self._fetch_espn_scoreboard_cached(slug, kickoff_date - timedelta(days=1), retries_override=0),
                self._fetch_espn_scoreboard_cached(slug, kickoff_date + timedelta(days=1), retries_override=0),
                return_exceptions=True,
            )
            for sb in adj_sbs:
                if isinstance(sb, dict):
                    ev_id = self._find_event_id_in_events(sb.get("events", []), h_en, a_en, h_ce, a_ce)
                    if ev_id:
                        break

        if not ev_id:
            return {"h2h": [], "home_starters": [], "away_starters": []}

        sum_ck = f"espn:match_summary:{ev_id}"
        summary = self._cache_get(sum_ck, force_refresh=force_refresh)
        if not isinstance(summary, dict):
            async def _fetch_sum() -> dict[str, Any] | None:
                resp = await self._get_json(
                    f"https://site.api.espn.com/apis/site/v2/sports/soccer/{slug}/summary",
                    params={"event": ev_id},
                    timeout_override=5.5,
                    retries_override=0,
                )
                if isinstance(resp, dict):
                    # Short 15m TTL so pre-match confirmed lineups pick up quickly
                    self._cache_set(sum_ck, resp, 900)
                    return resp
                return None

            summary = await self._singleflight(sum_ck, _fetch_sum)
        if not isinstance(summary, dict):
            return {"h2h": [], "home_starters": [], "away_starters": []}

        # 1. Parse 5-year H2H meetings from seasonseries
        h2h: list[H2HMeeting] = []
        for series in summary.get("seasonseries") or []:
            for ev in series.get("events") or []:
                if not (ev.get("statusType") or {}).get("completed", False):
                    continue
                dt_raw = str(ev.get("date", ""))[:10]
                if not dt_raw:
                    continue
                try:
                    m_date = date.fromisoformat(dt_raw)
                except ValueError:
                    continue
                comps = ev.get("competitors") or []
                if len(comps) != 2:
                    continue
                hc = next((c for c in comps if c.get("homeAway") == "home"), None)
                ac = next((c for c in comps if c.get("homeAway") == "away"), None)
                if not hc or not ac:
                    continue
                hn = str(hc.get("team", {}).get("displayName", "")).lower()
                try:
                    hg = int(float(hc.get("score", 0)))
                    ag = int(float(ac.get("score", 0)))
                except (TypeError, ValueError):
                    continue
                home_is_curr_home = (h_en in hn or hn in h_en or h_ce in hn)
                h2h.append(
                    H2HMeeting(
                        date=m_date,
                        home_team_id=home.team_id if home_is_curr_home else away.team_id,
                        away_team_id=away.team_id if home_is_curr_home else home.team_id,
                        home_goals=hg,
                        away_goals=ag,
                        is_friendly="friendly" in str(ev.get("competitionName", "")).lower(),
                    )
                )

        # 2. Parse confirmed starting XI if released (~60 mins pre-kickoff)
        home_starters: list[str] = []
        away_starters: list[str] = []
        for r_blk in summary.get("rosters") or []:
            side = r_blk.get("homeAway")
            starters = [
                str(p.get("athlete", {}).get("displayName", "")).strip()
                for p in (r_blk.get("roster") or [])
                if p.get("starter")
            ]
            if side == "home":
                home_starters = [s for s in starters if s]
            elif side == "away":
                away_starters = [s for s in starters if s]

        return {"h2h": h2h, "home_starters": home_starters, "away_starters": away_starters}

    async def fetch_espn_final_score(
        self,
        home: TeamIdentity,
        away: TeamIdentity,
        competition_code: str,
        kickoff_date: date,
    ) -> tuple[int, int, str] | None:
        """Check ESPN public scoreboard on kickoff_date +/- 1 day and return (home_goals, away_goals, status) if completed."""
        slug = ESPN_LEAGUE_SLUGS.get(competition_code) or ESPN_LEAGUE_SLUGS.get(home.league_code)
        if not slug:
            return None

        h_en = home.display_en.lower()
        a_en = away.display_en.lower()
        h_ce = home.clubelo_name.lower()
        a_ce = away.clubelo_name.lower()

        reqs = [
            (
                f"https://site.api.espn.com/apis/site/v2/sports/soccer/{slug}/scoreboard",
                {"dates": dt.strftime("%Y%m%d")},
            )
            for dt in (kickoff_date, kickoff_date - timedelta(days=1), kickoff_date + timedelta(days=1))
        ]
        responses = await self._get_json_many(reqs, timeout_override=8.0)

        for sb in responses:
            if not isinstance(sb, dict):
                continue
            for ev in sb.get("events", []):
                comps = ev.get("competitions", [])
                if not comps:
                    continue
                comp = comps[0]
                status_type = comp.get("status", {}).get("type", {})
                if not status_type.get("completed", False):
                    continue
                competitors = comp.get("competitors", [])
                if len(competitors) != 2:
                    continue
                hc = next((c for c in competitors if c.get("homeAway") == "home"), None)
                ac = next((c for c in competitors if c.get("homeAway") == "away"), None)
                if not hc or not ac:
                    continue
                hn = str(hc.get("team", {}).get("displayName", "")).lower()
                an = str(ac.get("team", {}).get("displayName", "")).lower()
                if not ((h_en in hn or hn in h_en or h_ce in hn) and (a_en in an or an in a_en or a_ce in an)):
                    continue
                try:
                    sh = hc.get("score")
                    sa = ac.get("score")
                    hg = int(float(sh.get("value", 0) if isinstance(sh, dict) else sh))
                    ag = int(float(sa.get("value", 0) if isinstance(sa, dict) else sa))
                except (TypeError, ValueError):
                    continue
                detail = str(status_type.get("shortDetail") or status_type.get("description") or "FT")
                return hg, ag, detail
        return None
