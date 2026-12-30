"""Club crest, jersey color, stadium, and matchday visual metadata helpers for the local Web UI.

Strictly read-only / presentation-layer helpers: zero extra network calls, reading only
from already-cached ESPN payloads in SQLite plus curated European club fallbacks.
"""

from __future__ import annotations

import math
from typing import Any

from football_predictor.adapters.football_api import ESPN_LEAGUE_SLUGS
from football_predictor.domain.schemas import CanonicalMatchContext, CompetitionType, TeamContext
from football_predictor.domain.team_resolver import (
    TeamIdentity,
    TeamResolver,
    score_team_name_match,
    team_name_matches,
)
from football_predictor.interfaces.web.tactical_preview import build_tactical_preview
from football_predictor.storage.sqlite_repo import SQLiteRepository

# Curated fallback (espn_id, primary_hex, alt_hex, abbr, home_stadium)
KNOWN_CLUB_VISUALS: dict[str, tuple[int, str, str, str, str]] = {
    # Premier League
    "arsenal": (359, "#D61F26", "#1F2E4D", "ARS", "酋长球场 · Emirates Stadium"),
    "tottenham_hotspur": (367, "#1C2E4A", "#33547D", "TOT", "托特纳姆热刺球场"),
    "liverpool": (364, "#B81D24", "#184E3C", "LIV", "安菲尔德球场 · Anfield"),
    "manchester_city": (382, "#3A86C8", "#1C2C5B", "MCI", "伊蒂哈德球场 · Etihad Stadium"),
    "manchester_united": (360, "#C71D23", "#232528", "MUN", "老特拉福德球场 · Old Trafford"),
    "chelsea": (363, "#144992", "#1B3459", "CHE", "斯坦福桥球场 · Stamford Bridge"),
    "newcastle_united": (361, "#24272A", "#1C5C47", "NEW", "圣詹姆斯公园球场"),
    "aston_villa": (362, "#670E36", "#3E79A8", "AVL", "维拉公园球场"),
    "brighton": (331, "#0057B8", "#1C3F6E", "BHA", "美国运通社区球场"),
    "west_ham": (371, "#7A263A", "#2C6B9E", "WHU", "伦敦体育场"),
    "everton": (368, "#164694", "#27476E", "EVE", "希尔迪金森球场"),
    "fulham": (370, "#24272A", "#9E2A2B", "FUL", "克拉文农场球场"),
    "brentford": (337, "#C81E24", "#2B3238", "BRE", "格泰社区球场"),
    "crystal_palace": (384, "#1B458F", "#C4122E", "CRY", "塞尔赫斯特公园球场"),
    "nottingham_forest": (393, "#C81E2B", "#1F3B5C", "NFO", "城市球场"),
    "bournemouth": (349, "#B51923", "#22252A", "BOU", "活力球场"),
    "wolves": (380, "#C98916", "#232528", "WOL", "莫利纽克斯球场"),
    "leicester_city": (375, "#15479E", "#2C3E50", "LEI", "王权球场"),
    "ipswich_town": (373, "#1D4D9A", "#263859", "IPS", "波特曼路球场"),
    "southampton": (376, "#C81F26", "#232528", "SOU", "圣玛丽球场"),
    "leeds_united": (357, "#1D428A", "#B58E22", "LEE", "埃兰路球场"),
    "sunderland": (366, "#C71D23", "#24272A", "SUN", "光明球场"),
    "burnley": (379, "#6C1D45", "#4383B3", "BUR", "特夫摩尔球场"),
    # Bundesliga & 2. Bundesliga
    "bayern_munich": (132, "#C8162E", "#1A335C", "BAY", "安联球场 · Allianz Arena"),
    "borussia_dortmund": (124, "#C99610", "#222422", "BVB", "西格纳尔伊杜纳公园球场"),
    "schalke_04": (133, "#1A5AA6", "#16355E", "S04", "费尔廷斯竞技场 · Veltins-Arena"),
    "bayer_leverkusen": (131, "#C71E26", "#232528", "B04", "拜耳竞技场"),
    "rb_leipzig": (11420, "#B81C3A", "#1C2E52", "RBL", "红牛竞技场"),
    "eintracht_frankfurt": (125, "#B81F24", "#232528", "SGE", "德意志银行公园球场"),
    "stuttgart": (134, "#C71E26", "#2A343D", "VFB", "MHP 竞技场"),
    "borussia_monchengladbach": (268, "#1F5E3B", "#232528", "BMG", "普鲁士公园球场"),
    "wolfsburg": (138, "#2C7D34", "#1B4A27", "WOB", "大众汽车竞技场"),
    "freiburg": (126, "#B81F24", "#232528", "SCF", "欧洲公园球场"),
    "werder_bremen": (137, "#1D7347", "#14492F", "SVW", "威悉球场"),
    "union_berlin": (598, "#C71D23", "#2B3238", "FCU", "老林务所畔球场"),
    "mainz_05": (2950, "#B81F29", "#243746", "M05", "美瓦竞技场"),
    "hoffenheim": (7911, "#1859A8", "#17375E", "TSG", "普里泽罗竞技场"),
    "augsburg": (3841, "#B8242A", "#1C6342", "FCA", "WWK 竞技场"),
    "hamburger_sv": (127, "#1859A8", "#1C355E", "HSV", "人民公园球场"),
    "fc_koln": (122, "#C81E26", "#2B3238", "KOE", "莱茵能源球场"),
    # La Liga
    "real_madrid": (86, "#1E3566", "#A88424", "RMA", "伯纳乌球场 · Santiago Bernabéu"),
    "fc_barcelona": (83, "#A31942", "#174285", "BAR", "诺坎普球场 · Spotify Camp Nou"),
    "barcelona": (83, "#A31942", "#174285", "BAR", "诺坎普球场 · Spotify Camp Nou"),
    "atletico_madrid": (1068, "#C5222C", "#1F3768", "ATM", "大都会球场"),
    "rayo_vallecano": (101, "#C81E26", "#232528", "RAY", "巴列卡斯球场"),
    "athletic_bilbao": (93, "#C81E26", "#232528", "ATH", "圣马梅斯球场"),
    "real_sociedad": (89, "#155799", "#1B3A5C", "RSO", "阿诺埃塔球场"),
    "villarreal": (102, "#C49514", "#1A4273", "VIL", "陶瓷球场"),
    "real_betis": (244, "#1C7A49", "#165032", "BET", "比利亚马林球场"),
    "sevilla": (243, "#C42029", "#2A323A", "SEV", "皮斯胡安球场"),
    "valencia": (94, "#C76D18", "#232528", "VAL", "梅斯塔利亚球场"),
    "girona": (9812, "#C62129", "#1C3A5E", "GIR", "蒙蒂利维球场"),
    # Serie A
    "inter_milan": (110, "#12428C", "#1B263B", "INT", "梅阿查球场 · San Siro"),
    "ac_milan": (103, "#B81C22", "#232528", "MIL", "圣西罗球场 · San Siro"),
    "juventus": (111, "#232528", "#8F7732", "JUV", "安联竞技场 · 都灵"),
    "napoli": (114, "#1D74B8", "#16446E", "NAP", "马拉多纳球场"),
    "roma": (104, "#8E1F2F", "#C48A1D", "ROM", "罗马奥林匹克球场"),
    "lazio": (112, "#3E86B8", "#1E4266", "LAZ", "罗马奥林匹克球场"),
    "atalanta": (105, "#1B4B8A", "#22252A", "ATA", "盖维斯球场"),
    "fiorentina": (109, "#542C85", "#362054", "FIO", "弗兰基球场"),
    "bologna": (107, "#9E1B32", "#1A325C", "BOL", "达拉拉球场"),
    # Ligue 1 & Others
    "psg": (160, "#133663", "#C5202E", "PSG", "王子公园球场 · Parc des Princes"),
    "marseille": (176, "#2A80B9", "#1B4469", "OM", "韦洛德罗姆球场"),
    "monaco": (174, "#C71D23", "#8E702B", "MON", "路易二世球场"),
    "lyon": (167, "#1C468A", "#B8222B", "OL", "安盟球场"),
    "lille": (166, "#C71E26", "#1D365C", "LIL", "皮埃尔莫鲁瓦球场"),
    "nice": (2502, "#B81F24", "#232528", "NIC", "安联里维埃拉球场"),
    "ajax": (139, "#C71D23", "#1C355E", "AJA", "约翰克鲁伊夫竞技场"),
    "psv": (148, "#C71D23", "#232528", "PSV", "飞利浦球场"),
    "feyenoord": (142, "#C71D23", "#1E4C3A", "FEY", "德奎普球场"),
    "benfica": (1929, "#C81D25", "#232528", "SLB", "光明球场 · 里斯本"),
    "porto": (437, "#144B96", "#1B3459", "FCP", "巨龙球场"),
    "sporting_cp": (2250, "#166E43", "#11472C", "SCP", "阿尔瓦拉德球场"),
    "celtic": (256, "#166E43", "#11472C", "CEL", "凯尔特人公园球场"),
    "rangers": (257, "#164A96", "#B8222B", "RAN", "埃布罗克斯球场"),
}

DEFAULT_HOME_COLOR = "#1A5E3E"
DEFAULT_AWAY_COLOR = "#1F436E"


def _normalize_hex(raw: str | None) -> str | None:
    if not raw:
        return None
    s = raw.strip().lstrip("#")
    if len(s) == 3 and all(c in "0123456789abcdefABCDEF" for c in s):
        s = "".join(c * 2 for c in s)
    if len(s) != 6 or not all(c in "0123456789abcdefABCDEF" for c in s):
        return None
    return "#" + s.upper()


def _hex_to_rgb(hex_color: str) -> tuple[int, int, int]:
    s = hex_color.lstrip("#")
    return int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16)


def _luminance(hex_color: str) -> float:
    r, g, b = _hex_to_rgb(hex_color)
    return (0.299 * r + 0.587 * g + 0.114 * b) / 255.0


def _color_distance(hex_a: str, hex_b: str) -> float:
    r1, g1, b1 = _hex_to_rgb(hex_a)
    r2, g2, b2 = _hex_to_rgb(hex_b)
    return math.sqrt((r1 - r2) ** 2 + (g1 - g2) ** 2 + (b1 - b2) ** 2)


def pick_readable_club_color(
    primary_hex: str | None,
    alt_hex: str | None,
    fallback: str,
) -> str:
    """Pick a rich club color that isn't near-white/washed out on white or split stadium boards."""
    p = _normalize_hex(primary_hex)
    a = _normalize_hex(alt_hex)
    if p and _luminance(p) <= 0.78:
        return p
    if a and _luminance(a) <= 0.78:
        return a
    return fallback


def ensure_distinct_pair_colors(
    home_hex: str,
    away_hex: str,
    away_alt_hex: str | None = None,
) -> tuple[str, str]:
    """Ensure home & away primary kit colors have clear contrast on the diagonal split board."""
    if _color_distance(home_hex, away_hex) >= 95.0:
        return home_hex, away_hex

    alt = _normalize_hex(away_alt_hex)
    if alt and _luminance(alt) <= 0.78 and _color_distance(home_hex, alt) >= 95.0:
        return home_hex, alt

    # Pick a tasteful football-kit away contrast color (deep navy or stadium pine)
    candidates = ["#1C3357", "#19523B", "#7A263A", "#2B323A"]
    best = max(candidates, key=lambda c: _color_distance(home_hex, c))
    return home_hex, best


def _espn_logo_url(espn_id: int | str) -> str:
    return f"https://a.espncdn.com/combiner/i?img=/i/teamlogos/soccer/500/{espn_id}.png&w=120&h=120"


def _find_cached_espn_team(
    repo: SQLiteRepository | None,
    identity: TeamIdentity,
    league_code: str,
) -> dict[str, Any] | None:
    """Zero-latency lookup in already-cached espn:teams_list SQLite entries (accent-safe & collision-proof)."""
    if repo is None:
        return None
    slug = ESPN_LEAGUE_SLUGS.get(league_code)
    slugs = [slug] if slug else ["eng.1", "esp.1", "ita.1", "ger.1", "fra.1"]
    for s in slugs:
        if not s:
            continue
        data = repo.cache_get(f"espn:teams_list:{s}", allow_stale=True)
        if not isinstance(data, dict):
            continue
        best_score = 0
        best_tm: dict[str, Any] | None = None
        for sp in data.get("sports") or []:
            for lg in sp.get("leagues") or []:
                for item in lg.get("teams") or []:
                    tm = item.get("team") or {}
                    cands = [
                        str(tm.get("displayName", "")),
                        str(tm.get("shortDisplayName", "")),
                        str(tm.get("name", "")),
                    ]
                    sc = score_team_name_match(cands, identity)
                    if sc > best_score:
                        best_score = sc
                        best_tm = tm
        if best_tm is not None and best_score >= 75:
            return best_tm
    return None


def _find_cached_upcoming_event(
    repo: SQLiteRepository | None,
    home: TeamIdentity,
    away: TeamIdentity,
    competition_code: str,
) -> dict[str, Any] | None:
    """Check cached espn:upcoming_raw_events for venue, kickoff time, and live logos."""
    if repo is None:
        return None
    slug = ESPN_LEAGUE_SLUGS.get(competition_code)
    slugs = [slug] if slug else ["eng.1", "esp.1", "ita.1", "ger.1", "fra.1", "uefa.champions"]
    for s in slugs:
        if not s:
            continue
        events = repo.cache_get(f"espn:upcoming_raw_events:{s}", allow_stale=True)
        if not isinstance(events, list):
            continue
        for ev in events:
            comps = ev.get("competitions") or []
            if not comps:
                continue
            competitors = comps[0].get("competitors") or []
            if len(competitors) != 2:
                continue
            hc = next((c for c in competitors if c.get("homeAway") == "home"), None)
            ac = next((c for c in competitors if c.get("homeAway") == "away"), None)
            if not hc or not ac:
                continue
            hn = str(hc.get("team", {}).get("displayName", ""))
            an = str(ac.get("team", {}).get("displayName", ""))
            if team_name_matches(hn, home) and team_name_matches(an, away):
                return ev
    return None


def resolve_team_visual(
    team_id: str,
    display_en: str,
    league_code: str = "UNKNOWN",
    repo: SQLiteRepository | None = None,
    live_logo: str | None = None,
    live_color: str | None = None,
    live_alt_color: str | None = None,
    is_home: bool = True,
    identity: TeamIdentity | None = None,
) -> dict[str, str | None]:
    """Return logo URL, primary kit color, alt color, short abbr, and home stadium."""
    known = KNOWN_CLUB_VISUALS.get(team_id)
    ident = identity or TeamIdentity(
        team_id=team_id,
        display_zh=display_en,
        display_en=display_en,
        clubelo_name=display_en,
        league_code=league_code,
    )
    cached_tm = None if (live_logo and live_color) else _find_cached_espn_team(repo, ident, league_code)

    logo = live_logo
    if not logo and cached_tm:
        logos = cached_tm.get("logos") or []
        if logos and isinstance(logos[0], dict):
            logo = logos[0].get("href")
        elif cached_tm.get("logo"):
            logo = str(cached_tm["logo"])
        elif cached_tm.get("id"):
            logo = _espn_logo_url(cached_tm["id"])
    if not logo and known:
        logo = _espn_logo_url(known[0])

    raw_color = live_color or (cached_tm.get("color") if cached_tm else None) or (known[1] if known else None)
    raw_alt = live_alt_color or (cached_tm.get("alternateColor") if cached_tm else None) or (known[2] if known else None)
    fallback_col = DEFAULT_HOME_COLOR if is_home else DEFAULT_AWAY_COLOR
    color = pick_readable_club_color(raw_color, raw_alt, fallback_col)
    alt = _normalize_hex(raw_alt)

    abbr = (
        (str(cached_tm.get("abbreviation", "")).upper() if cached_tm else "")
        or (known[3] if known else "")
        or "".join(ch for ch in display_en.upper() if ch.isalnum())[:3]
        or "FC"
    )
    stadium = known[4] if known else None
    return {
        "logo": logo,
        "color": color,
        "alt_color": alt,
        "abbr": abbr[:4],
        "stadium": stadium,
    }


def _extract_recent_form(team: TeamContext) -> list[dict[str, Any]]:
    """Extract latest 5 completed official matches as W/D/L dots with compact tooltip info."""
    comp_zh = {
        CompetitionType.LEAGUE_TIER1: "联赛",
        CompetitionType.LEAGUE_TIER2: "次级联赛",
        CompetitionType.UCL: "欧冠",
        CompetitionType.UEL_UECL: "欧战",
        CompetitionType.DOMESTIC_CUP_LATE: "杯赛",
        CompetitionType.DOMESTIC_CUP_EARLY: "杯赛",
    }
    out: list[dict[str, Any]] = []
    for m in team.recent_matches[:5]:
        if m.goals_for > m.goals_against:
            res = "W"
            res_zh = "胜"
        elif m.goals_for == m.goals_against:
            res = "D"
            res_zh = "平"
        else:
            res = "L"
            res_zh = "负"
        out.append(
            {
                "result": res,
                "label": res_zh,
                "score": f"{m.goals_for}-{m.goals_against}",
                "opponent": m.opponent_name,
                "date": m.date.isoformat(),
                "is_home": m.is_home,
                "competition": comp_zh.get(m.competition_type, "正式赛"),
            }
        )
    return out


def _extract_players(team: TeamContext) -> list[dict[str, Any]]:
    role_zh = {"ATTACK": "前锋", "MIDFIELD": "中场", "DEFENSE": "后防"}
    return [
        {
            "name": p.player_name,
            "role": p.role_group.value,
            "role_zh": role_zh.get(p.role_group.value, "主力"),
            "availability": p.availability.value,
            "importance": round(p.importance_weight, 2),
            "recent5_ga": p.recent5_ga,
        }
        for p in team.key_players[:5]
    ]


def _build_h2h_summary(ctx: CanonicalMatchContext) -> str:
    meetings = [m for m in ctx.h2h_and_rivalry.recent_5y_meetings if not m.is_friendly]
    if not meetings:
        return "近 5 年暂无正式交手记录"
    hw = dw = aw = 0
    for m in meetings:
        if m.home_goals == m.away_goals:
            dw += 1
        elif (m.home_team_id == ctx.home.team_id and m.home_goals > m.away_goals) or (
            m.away_team_id == ctx.home.team_id and m.away_goals > m.home_goals
        ):
            hw += 1
        else:
            aw += 1
    return f"近 {len(meetings)} 次正式交锋：{ctx.home.display_name} {hw} 胜 {dw} 平 {aw} 负"


def build_match_visual_meta(
    ctx: CanonicalMatchContext,
    repo: SQLiteRepository | None,
    resolver: TeamResolver,
) -> dict[str, Any]:
    """Assemble lightweight football visual metadata from CanonicalMatchContext + cached ESPN data."""
    h_ident: TeamIdentity = resolver.resolve(ctx.home.team_id)
    if h_ident.league_code == "UNKNOWN":
        h_ident = resolver.resolve(ctx.home.display_name)
    a_ident: TeamIdentity = resolver.resolve(ctx.away.team_id)
    if a_ident.league_code == "UNKNOWN":
        a_ident = resolver.resolve(ctx.away.display_name)

    ev = _find_cached_upcoming_event(repo, h_ident, a_ident, ctx.competition.code)
    h_live_logo = a_live_logo = h_live_col = a_live_col = h_live_alt = a_live_alt = None
    venue = None
    kickoff_utc = None
    if isinstance(ev, dict):
        kickoff_utc = ev.get("date")
        comp0 = (ev.get("competitions") or [{}])[0]
        venue_obj = comp0.get("venue") or {}
        v_name = venue_obj.get("fullName")
        v_city = (venue_obj.get("address") or {}).get("city")
        if v_name:
            venue = f"{v_name} · {v_city}" if v_city else str(v_name)
        for c in comp0.get("competitors") or []:
            tm = c.get("team") or {}
            if c.get("homeAway") == "home":
                h_live_logo = tm.get("logo")
                h_live_col = tm.get("color")
                h_live_alt = tm.get("alternateColor")
            elif c.get("homeAway") == "away":
                a_live_logo = tm.get("logo")
                a_live_col = tm.get("color")
                a_live_alt = tm.get("alternateColor")

    h_vis = resolve_team_visual(
        ctx.home.team_id,
        h_ident.display_en,
        h_ident.league_code,
        repo=repo,
        live_logo=h_live_logo,
        live_color=h_live_col,
        live_alt_color=h_live_alt,
        is_home=True,
        identity=h_ident,
    )
    a_vis = resolve_team_visual(
        ctx.away.team_id,
        a_ident.display_en,
        a_ident.league_code,
        repo=repo,
        live_logo=a_live_logo,
        live_color=a_live_col,
        live_alt_color=a_live_alt,
        is_home=False,
        identity=a_ident,
    )
    h_col, a_col = ensure_distinct_pair_colors(
        str(h_vis["color"] or DEFAULT_HOME_COLOR),
        str(a_vis["color"] or DEFAULT_AWAY_COLOR),
        away_alt_hex=a_vis.get("alt_color"),
    )

    odds = ctx.market_odds
    return {
        "home_logo": h_vis["logo"],
        "away_logo": a_vis["logo"],
        "home_color": h_col,
        "away_color": a_col,
        "home_en": h_ident.display_en.replace("_", " ").upper(),
        "away_en": a_ident.display_en.replace("_", " ").upper(),
        "home_abbr": h_vis["abbr"],
        "away_abbr": a_vis["abbr"],
        "home_elo": round(ctx.home.club_elo),
        "away_elo": round(ctx.away.club_elo),
        "home_rest_days": ctx.home.schedule_fitness.rest_days if ctx.home.schedule_fitness.data_available else None,
        "away_rest_days": ctx.away.schedule_fitness.rest_days if ctx.away.schedule_fitness.data_available else None,
        "home_recent_form": _extract_recent_form(ctx.home),
        "away_recent_form": _extract_recent_form(ctx.away),
        "home_players": _extract_players(ctx.home),
        "away_players": _extract_players(ctx.away),
        "venue": venue or h_vis["stadium"] or ("中立场" if ctx.neutral_venue else f"{ctx.home.display_name} 主场"),
        "kickoff_utc": kickoff_utc,
        "derby_name": ctx.h2h_and_rivalry.derby_name,
        "derby_tier": ctx.h2h_and_rivalry.derby_tier,
        "h2h_summary": _build_h2h_summary(ctx),
        "odds": {
            "available": odds.available,
            "bookmaker": odds.bookmaker,
            "home_win": odds.home_win,
            "draw": odds.draw,
            "away_win": odds.away_win,
            "over_2_5": odds.over_2_5,
            "under_2_5": odds.under_2_5,
        },
        "tactical_preview": build_tactical_preview(ctx, repo),
    }
