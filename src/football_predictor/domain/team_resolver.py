"""Team name resolution across Chinese/English aliases, ClubElo names, and competition inference."""

from __future__ import annotations

import difflib
import re
import unicodedata
from dataclasses import dataclass
from datetime import date

from football_predictor.domain.config_loader import load_derbies_config, load_team_aliases
from football_predictor.domain.schemas import CompetitionInfo, CompetitionType


@dataclass(frozen=True)
class TeamIdentity:
    team_id: str
    display_zh: str
    display_en: str
    clubelo_name: str
    league_code: str = "UNKNOWN"


def _normalize_text(text: str) -> str:
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii") if text.isascii() else text
    text = text.strip().lower()
    text = re.sub(r"[\s\-_.'’&/]+", "", text)
    return text


def _slugify(name: str) -> str:
    cleaned = re.sub(r"[^a-z0-9\u4e00-\u9fff]+", "_", name.strip().lower()).strip("_")
    return cleaned or "unknown_team"


class TeamResolver:
    """Resolve user-supplied team names to canonical team identities and detect derbies."""

    def __init__(
        self,
        aliases_list: list[dict] | None = None,
        derbies_list: list[dict] | None = None,
    ) -> None:
        self._teams_by_id: dict[str, TeamIdentity] = {}
        self._alias_map: dict[str, str] = {}
        self._derby_lookup: dict[frozenset[str], dict] = {}

        for entry in aliases_list if aliases_list is not None else load_team_aliases():
            ident = TeamIdentity(
                team_id=entry["id"],
                display_zh=entry.get("display_zh", entry["id"]),
                display_en=entry.get("display_en", entry["id"]),
                clubelo_name=entry.get("clubelo_name", entry.get("display_en", entry["id"])),
                league_code=entry.get("league_code", "UNKNOWN"),
            )
            self._teams_by_id[ident.team_id] = ident
            all_names = [ident.team_id, ident.display_zh, ident.display_en, ident.clubelo_name] + list(
                entry.get("aliases", [])
            )
            for alias in all_names:
                norm = _normalize_text(alias)
                if norm:
                    self._alias_map[norm] = ident.team_id

        for derby in derbies_list if derbies_list is not None else load_derbies_config():
            pair = frozenset(derby.get("teams", []))
            if len(pair) == 2:
                self._derby_lookup[pair] = derby
            for tid, alias_names in derby.get("aliases", {}).items():
                for alias in alias_names:
                    norm = _normalize_text(alias)
                    if norm and norm not in self._alias_map:
                        self._alias_map[norm] = tid

    def resolve(self, raw_name: str) -> TeamIdentity:
        norm = _normalize_text(raw_name)
        if norm in self._alias_map:
            tid = self._alias_map[norm]
            if tid in self._teams_by_id:
                return self._teams_by_id[tid]

        # Fuzzy fallback across known aliases
        if self._alias_map and norm:
            matches = difflib.get_close_matches(norm, list(self._alias_map.keys()), n=1, cutoff=0.80)
            if matches:
                tid = self._alias_map[matches[0]]
                if tid in self._teams_by_id:
                    return self._teams_by_id[tid]

        # Graceful fallback for unseen clubs
        clean_display = raw_name.strip()
        return TeamIdentity(
            team_id=_slugify(clean_display),
            display_zh=clean_display,
            display_en=clean_display,
            clubelo_name=clean_display,
            league_code="UNKNOWN",
        )

    def lookup_derby(self, team_a_id: str, team_b_id: str) -> dict | None:
        return self._derby_lookup.get(frozenset([team_a_id, team_b_id]))

    def list_known_teams(self) -> list[TeamIdentity]:
        return list(self._teams_by_id.values())


COMPETITION_DEFAULTS: dict[str, tuple[str, CompetitionType, float, bool]] = {
    "EPL": ("英格兰足球超级联赛", CompetitionType.LEAGUE_TIER1, 2.85, False),
    "BUNDESLIGA": ("德国足球甲级联赛", CompetitionType.LEAGUE_TIER1, 3.05, False),
    "LA_LIGA": ("西班牙足球甲级联赛", CompetitionType.LEAGUE_TIER1, 2.55, False),
    "SERIE_A": ("意大利足球甲级联赛", CompetitionType.LEAGUE_TIER1, 2.60, False),
    "LIGUE_1": ("法国足球甲级联赛", CompetitionType.LEAGUE_TIER1, 2.70, False),
    "CHAMPIONSHIP": ("英格兰足球冠军联赛", CompetitionType.LEAGUE_TIER2, 2.58, False),
    "BUNDESLIGA2": ("德国足球乙级联赛", CompetitionType.LEAGUE_TIER2, 2.95, False),
    "UCL": ("欧洲冠军联赛", CompetitionType.UCL, 2.90, True),
    "UEL": ("欧足联欧洲联赛", CompetitionType.UEL_UECL, 2.75, True),
    "UECL": ("欧足联欧洲协会联赛", CompetitionType.UEL_UECL, 2.70, True),
    "DFB_POKAL": ("德国杯", CompetitionType.DOMESTIC_CUP_LATE, 2.95, True),
    "FA_CUP": ("英格兰足总杯", CompetitionType.DOMESTIC_CUP_LATE, 2.80, True),
    "EFL_CUP": ("英格兰联赛杯", CompetitionType.DOMESTIC_CUP_EARLY, 2.75, True),
    "COPA_DEL_REY": ("西班牙国王杯", CompetitionType.DOMESTIC_CUP_LATE, 2.65, True),
    "COPPA_ITALIA": ("意大利杯", CompetitionType.DOMESTIC_CUP_LATE, 2.60, True),
}


def infer_competition(
    home: TeamIdentity,
    away: TeamIdentity,
    competition_hint: str | None = None,
) -> CompetitionInfo:
    if competition_hint:
        hint_norm = _normalize_text(competition_hint)
        hint_map = {
            "epl": "EPL",
            "英超": "EPL",
            "premierleague": "EPL",
            "bundesliga": "BUNDESLIGA",
            "德甲": "BUNDESLIGA",
            "bundesliga2": "BUNDESLIGA2",
            "2bundesliga": "BUNDESLIGA2",
            "德乙": "BUNDESLIGA2",
            "laliga": "LA_LIGA",
            "西甲": "LA_LIGA",
            "seriea": "SERIE_A",
            "意甲": "SERIE_A",
            "ligue1": "LIGUE_1",
            "法甲": "LIGUE_1",
            "championship": "CHAMPIONSHIP",
            "英冠": "CHAMPIONSHIP",
            "ucl": "UCL",
            "championsleague": "UCL",
            "欧冠": "UCL",
            "uel": "UEL",
            "europaleague": "UEL",
            "欧联": "UEL",
            "uecl": "UECL",
            "欧协联": "UECL",
            "dfbpokal": "DFB_POKAL",
            "德国杯": "DFB_POKAL",
            "facup": "FA_CUP",
            "足总杯": "FA_CUP",
            "eflcup": "EFL_CUP",
            "carabaocup": "EFL_CUP",
            "联赛杯": "EFL_CUP",
            "copadelrey": "COPA_DEL_REY",
            "国王杯": "COPA_DEL_REY",
            "coppaitalia": "COPPA_ITALIA",
            "意大利杯": "COPPA_ITALIA",
        }
        code = hint_map.get(hint_norm)
        if code and code in COMPETITION_DEFAULTS:
            name, ctype, avg_g, ko = COMPETITION_DEFAULTS[code]
            return CompetitionInfo(
                code=code,
                name=name,
                type=ctype,
                avg_goals_per_match=avg_g,
                is_knockout_90m_prediction=ko,
            )
        return CompetitionInfo(
            code=_slugify(competition_hint).upper(),
            name=competition_hint.strip(),
            type=CompetitionType.DOMESTIC_CUP_LATE
            if any(k in hint_norm for k in ("cup", "pokal", "杯"))
            else CompetitionType.LEAGUE_TIER1,
            avg_goals_per_match=2.65,
            is_knockout_90m_prediction=any(k in hint_norm for k in ("cup", "pokal", "杯", "knockout")),
        )

    # Infer from teams' leagues
    if home.league_code == away.league_code and home.league_code in COMPETITION_DEFAULTS:
        code = home.league_code
        name, ctype, avg_g, ko = COMPETITION_DEFAULTS[code]
        return CompetitionInfo(
            code=code,
            name=name,
            type=ctype,
            avg_goals_per_match=avg_g,
            is_knockout_90m_prediction=ko,
        )

    # Cross-tier domestic cup inference (e.g. Schalke BUNDESLIGA2 vs Dortmund BUNDESLIGA)
    german = {"BUNDESLIGA", "BUNDESLIGA2"}
    english = {"EPL", "CHAMPIONSHIP"}
    if {home.league_code, away.league_code} <= german:
        name, ctype, avg_g, ko = COMPETITION_DEFAULTS["DFB_POKAL"]
        return CompetitionInfo(
            code="DFB_POKAL", name=name, type=ctype, avg_goals_per_match=avg_g, is_knockout_90m_prediction=ko
        )
    if {home.league_code, away.league_code} <= english:
        name, ctype, avg_g, ko = COMPETITION_DEFAULTS["FA_CUP"]
        return CompetitionInfo(
            code="FA_CUP", name=name, type=ctype, avg_goals_per_match=avg_g, is_knockout_90m_prediction=ko
        )

    # Different top European leagues -> likely UCL/European tie
    if home.league_code != "UNKNOWN" and away.league_code != "UNKNOWN" and home.league_code != away.league_code:
        name, ctype, avg_g, ko = COMPETITION_DEFAULTS["UCL"]
        return CompetitionInfo(
            code="UCL", name=name, type=ctype, avg_goals_per_match=avg_g, is_knockout_90m_prediction=ko
        )

    return CompetitionInfo(
        code="EUROPEAN_MATCH",
        name="欧洲俱乐部赛事",
        type=CompetitionType.LEAGUE_TIER1,
        avg_goals_per_match=2.65,
        is_knockout_90m_prediction=False,
    )


def build_match_uid(
    home_id: str,
    away_id: str,
    kickoff_date: date,
    competition_code: str,
) -> str:
    return f"{kickoff_date.strftime('%Y%m%d')}_{home_id}_{away_id}_{competition_code.lower()}"
