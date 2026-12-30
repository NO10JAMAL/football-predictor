"""30-Day Predicted Starting XI, Tactical Matchups, and Core Player 6-Axis Radar Builder.

Strictly presentation-layer analytics over already-cached ESPN match lineups & squad stats
in SQLite (zero extra HTTP requests). Uses exact ESPN formationPlace + tactical role/flank
matching over the last 30 days, automatically switches to official confirmed XI when released
~60m pre-kickoff, promotes healthy backups for injured regulars, and degrades transparently
to season-starts projection when recent 30d lineups are unavailable.
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from datetime import date
from typing import Any

import numpy as np
from scipy.optimize import linear_sum_assignment

from football_predictor.domain.schemas import CanonicalMatchContext, PlayerAvailability, TeamContext
from football_predictor.domain.team_resolver import strip_accents
from football_predictor.storage.sqlite_repo import SQLiteRepository

RADAR_AXES = [
    {"key": "scoring", "label": "进球火力"},
    {"key": "creating", "label": "助攻创造"},
    {"key": "shooting", "label": "射门威胁"},
    {"key": "dribbling", "label": "突破牵制"},
    {"key": "duels", "label": "对抗防守"},
    {"key": "stability", "label": "出勤稳定"},
]

POS_ZH_MAP: dict[str, str] = {
    "G": "门将",
    "GK": "门将",
    "LB": "左后卫",
    "RB": "右后卫",
    "LWB": "左边翼卫",
    "RWB": "右边翼卫",
    "CD": "中卫",
    "CB": "中卫",
    "CD-L": "左中卫",
    "CD-R": "右中卫",
    "LCB": "左中卫",
    "RCB": "右中卫",
    "D": "后卫",
    "DF": "后卫",
    "CDM": "后腰",
    "DM": "后腰",
    "CM": "中前卫",
    "CM-L": "左中场",
    "CM-R": "右中场",
    "LM": "左前卫",
    "RM": "右前卫",
    "CAM": "前腰",
    "AM": "前腰",
    "AM-L": "左前腰",
    "AM-R": "右前腰",
    "M": "中场",
    "MF": "中场",
    "LW": "左边锋",
    "RW": "右边锋",
    "LF": "左前锋",
    "RF": "右前锋",
    "CF": "中锋",
    "CF-L": "左影锋",
    "CF-R": "右影锋",
    "F": "中锋",
    "FW": "前锋",
    "ST": "中锋",
}


def _norm_player_key(name: str) -> str:
    return "".join(ch for ch in strip_accents(name).lower() if ch.isalnum())


def _classify_pos_group(pos_abbr: str, pos_name: str = "") -> str:
    """Broad role group: GK | DEF | MID | FWD."""
    p = pos_abbr.upper().strip()
    n = pos_name.lower()
    if p in ("G", "GK") or "goalkeeper" in n:
        return "GK"
    if (
        p in ("D", "DF", "CB", "CD", "CD-L", "CD-R", "LCB", "RCB", "LB", "RB", "LWB", "RWB")
        or "defender" in n
        or "back" in n
    ):
        return "DEF"
    if (
        p in ("F", "FW", "ST", "CF", "CF-L", "CF-R", "LW", "RW", "LF", "RF")
        or "forward" in n
        or "striker" in n
        or "winger" in n
    ):
        return "FWD"
    return "MID"


def _classify_fine_role(pos_abbr: str, pos_name: str = "") -> str:
    """Fine tactical role: GK | CB | FB | WB | CM | AM | WINGER | ST."""
    p = pos_abbr.upper().strip()
    n = pos_name.lower()
    if p in ("G", "GK") or "goalkeeper" in n:
        return "GK"
    if p in ("CD", "CB", "CD-L", "CD-R", "LCB", "RCB") or "center defender" in n or "center back" in n:
        return "CB"
    if p in ("LWB", "RWB"):
        return "WB"
    if p in ("LB", "RB") or "left back" in n or "right back" in n:
        return "FB"
    if p in ("D", "DF") or "defender" in n:
        return "CB"
    if p in ("LM", "RM"):
        return "WB"
    if p in ("CF-L", "CF-R", "AM", "AM-L", "AM-R", "CAM"):
        return "AM"
    if p in ("LW", "RW", "LF", "RF") or "winger" in n:
        return "WINGER"
    if p in ("F", "FW", "ST", "CF") or "forward" in n or "striker" in n:
        return "ST"
    return "CM"


def _classify_flank(pos_abbr: str, pos_name: str = "") -> str:
    p = pos_abbr.upper().strip()
    n = pos_name.lower()
    if p in ("LB", "LWB", "CD-L", "LCB", "LM", "CM-L", "AM-L", "LW", "LF", "CF-L") or "left" in n:
        return "LEFT"
    if p in ("RB", "RWB", "CD-R", "RCB", "RM", "CM-R", "AM-R", "RW", "RF", "CF-R") or "right" in n:
        return "RIGHT"
    return "CENTER"


def _parse_formation_lines(formation: str) -> tuple[str, list[int]]:
    raw = str(formation or "").strip()
    parts = [p for p in raw.split("-") if p.isdigit()]
    nums = [int(p) for p in parts]
    if nums and sum(nums) == 10 and 2 <= len(nums) <= 4 and all(1 <= x <= 5 for x in nums):
        return "-".join(str(x) for x in nums), nums
    return "4-3-3", [4, 3, 3]


def _build_formation_slots(formation: str, is_home: bool) -> tuple[str, list[dict[str, Any]]]:
    """Generate 11 tactical pitch slots with horizontal (x, y in 0..100%), fine-role, and flank metadata.

    Horizontal Full-Pitch Geometry:
      - Home attacks Left -> Right: x in [5%..45%], Home Left flank at TOP (y~16%), Right flank at BOTTOM (y~84%).
      - Away attacks Right -> Left: x in [95%..55%], Away Right flank at TOP (y~16%), Left flank at BOTTOM (y~84%).
    """
    clean_form, lines = _parse_formation_lines(formation)
    k = len(lines)
    if k == 2:
        depths = [0.34, 0.74]
    elif k == 3:
        depths = [0.28, 0.56, 0.82]
    else:
        depths = [0.26, 0.46, 0.66, 0.85]

    width_presets: dict[int, list[tuple[float, str]]] = {
        1: [(0.50, "CENTER")],
        2: [(0.33, "LEFT"), (0.67, "RIGHT")],
        3: [(0.19, "LEFT"), (0.50, "CENTER"), (0.81, "RIGHT")],
        4: [(0.13, "LEFT"), (0.37, "CENTER"), (0.63, "CENTER"), (0.87, "RIGHT")],
        5: [(0.10, "LEFT"), (0.29, "LEFT"), (0.50, "CENTER"), (0.71, "RIGHT"), (0.90, "RIGHT")],
    }

    slots: list[dict[str, Any]] = []

    def _to_pitch_xy(d_val: float, w_val: float) -> tuple[float, float]:
        if is_home:
            px = round(4.5 + d_val * 43.0, 2)
            py = round(8.0 + w_val * 84.0, 2)
        else:
            px = round(95.5 - d_val * 43.0, 2)
            py = round(8.0 + (1.0 - w_val) * 84.0, 2)
        return px, py

    gk_x, gk_y = _to_pitch_xy(0.08, 0.50)
    slots.append(
        {
            "slot_idx": 0,
            "line_idx": 0,
            "role": "GK",
            "fine_role": "GK",
            "flank": "CENTER",
            "slot_pos_zh": "门将",
            "x": gk_x,
            "y": gk_y,
        }
    )

    is_back3 = lines[0] == 3
    slot_idx = 1
    for li, count in enumerate(lines):
        if li == 0:
            role = "DEF"
        elif li == k - 1:
            role = "FWD"
        else:
            role = "MID"
        d_val = depths[li]
        w_list = width_presets.get(count, [(0.50, "CENTER")] * count)
        for pos_i, (w_val, flank) in enumerate(w_list):
            px, py = _to_pitch_xy(d_val, w_val)
            if role == "DEF":
                if count >= 4 and pos_i == 0:
                    s_zh, f_role = "左后卫", "FB"
                elif count >= 4 and pos_i == count - 1:
                    s_zh, f_role = "右后卫", "FB"
                elif count == 3 and pos_i == 0:
                    s_zh, f_role = "左中卫", "CB"
                elif count == 3 and pos_i == 2:
                    s_zh, f_role = "右中卫", "CB"
                else:
                    s_zh, f_role = "中卫", "CB"
            elif role == "FWD":
                if count == 1:
                    s_zh, f_role = "中锋", "ST"
                elif count == 2:
                    s_zh, f_role = ("左前锋" if pos_i == 0 else "右前锋"), "ST"
                elif pos_i == 0:
                    s_zh, f_role = "左边锋", "WINGER"
                elif pos_i == count - 1:
                    s_zh, f_role = "右边锋", "WINGER"
                else:
                    s_zh, f_role = "中锋", "ST"
            else:
                # 4-line formation attacking mid line (e.g. '3' in 4-2-3-1 or '2' in 3-4-2-1)
                if k == 4 and li == 2:
                    if count == 2:
                        s_zh, f_role = ("左影锋" if pos_i == 0 else "右影锋"), "AM"
                    elif count == 3 and pos_i == 0:
                        s_zh, f_role = "左边锋", "WINGER"
                    elif count == 3 and pos_i == 2:
                        s_zh, f_role = "右边锋", "WINGER"
                    else:
                        s_zh, f_role = "前腰", "AM"
                elif is_back3 and li == 1 and count >= 4 and pos_i in (0, count - 1):
                    s_zh, f_role = ("左边翼卫" if pos_i == 0 else "右边翼卫"), "WB"
                elif count >= 4 and pos_i == 0:
                    s_zh, f_role = "左前卫", "WB"
                elif count >= 4 and pos_i == count - 1:
                    s_zh, f_role = "右前卫", "WB"
                elif k == 4 and li == 1:
                    s_zh, f_role = "后腰", "CM"
                else:
                    s_zh, f_role = "中前卫", "CM"

            slots.append(
                {
                    "slot_idx": slot_idx,
                    "line_idx": li + 1,
                    "role": role,
                    "fine_role": f_role,
                    "flank": flank,
                    "slot_pos_zh": s_zh,
                    "x": px,
                    "y": py,
                }
            )
            slot_idx += 1

    return clean_form, slots


_FINE_ROLE_COMPAT: dict[str, dict[str, float]] = {
    "GK": {"GK": 120.0},
    "CB": {"CB": 115.0, "FB": 55.0, "WB": 35.0, "CM": 20.0},
    "FB": {"FB": 115.0, "WB": 95.0, "CB": 60.0, "CM": 25.0},
    "WB": {"WB": 115.0, "FB": 100.0, "WINGER": 65.0, "CM": 55.0, "AM": 40.0, "CB": 25.0},
    "CM": {"CM": 115.0, "WB": 88.0, "AM": 48.0, "CB": 30.0, "FB": 25.0, "WINGER": 20.0},
    "AM": {"AM": 115.0, "WINGER": 96.0, "ST": 78.0, "CM": 60.0, "WB": 35.0},
    "WINGER": {"WINGER": 115.0, "AM": 108.0, "ST": 76.0, "WB": 52.0, "CM": 25.0},
    "ST": {"ST": 115.0, "WINGER": 85.0, "AM": 82.0, "CM": 25.0},
}


def _compute_player_radar(
    role: str,
    season: dict[str, int],
    recent: dict[str, int],
    starts_30d: int,
    matches_30d: int,
) -> tuple[dict[str, int], float]:
    """Compute honest 6-axis radar scores (18..99) strictly from real ESPN season + 30-day statistics."""
    s_apps = max(0, int(season.get("apps", 0)))
    s_starts = max(0, int(season.get("starts", 0)))
    r_apps = max(0, int(recent.get("apps", 0)))

    def _blended_rate(key: str) -> float:
        s_val = float(season.get(key, 0)) / max(1, s_apps) if s_apps > 0 else 0.0
        r_val = float(recent.get(key, 0)) / max(1, r_apps) if r_apps > 0 else s_val
        if s_apps > 0 and r_apps > 0:
            return 0.62 * s_val + 0.38 * r_val
        return r_val if r_apps > 0 else s_val

    g_rate = _blended_rate("goals")
    a_rate = _blended_rate("assists")
    shots_rate = _blended_rate("shots")
    sot_rate = _blended_rate("sot")
    fs_rate = _blended_rate("fouls_suffered")
    fc_rate = _blended_rate("fouls_committed")
    saves_rate = _blended_rate("saves")
    gc_rate = _blended_rate("goals_conceded")

    def _exp_scale(val: float, ref: float, floor: float = 20.0) -> int:
        if val <= 0:
            return int(floor)
        score = floor + (99.0 - floor) * (1.0 - math.exp(-val / max(ref, 1e-4)))
        return int(round(max(floor, min(99.0, score))))

    scoring = _exp_scale(g_rate, 0.36, floor=18.0)
    creating = _exp_scale(a_rate, 0.25, floor=18.0)
    shooting = _exp_scale(shots_rate + 1.6 * sot_rate, 2.6, floor=18.0)
    dribbling = _exp_scale(fs_rate, 1.35, floor=20.0)

    if role == "GK":
        def_idx = saves_rate * 0.65 + max(0.0, 2.2 - gc_rate) * 0.9
        duels = _exp_scale(def_idx, 1.8, floor=30.0)
    elif role == "DEF":
        def_idx = fc_rate * 0.60 + max(0.0, 2.0 - gc_rate) * 0.85 + (0.45 if s_starts >= 8 else 0.20)
        duels = _exp_scale(def_idx, 1.35, floor=28.0)
    else:
        duels = _exp_scale(fc_rate + 0.35 * fs_rate, 1.25, floor=22.0)

    rate_30d = (starts_30d / max(1, matches_30d)) if matches_30d > 0 else 0.65
    season_ratio = (s_starts / max(1, s_apps)) if s_apps > 0 else rate_30d
    vol_bonus = min(1.0, s_starts / 12.0) if s_apps > 0 else rate_30d
    stab_raw = 0.55 * rate_30d + 0.25 * season_ratio + 0.20 * vol_bonus
    stability = int(round(max(24.0, min(99.0, 24.0 + 75.0 * stab_raw))))

    radar = {
        "scoring": scoring,
        "creating": creating,
        "shooting": shooting,
        "dribbling": dribbling,
        "duels": duels,
        "stability": stability,
    }
    if role == "FWD":
        overall = 0.30 * scoring + 0.16 * creating + 0.24 * shooting + 0.14 * dribbling + 0.04 * duels + 0.12 * stability
    elif role == "MID":
        overall = 0.16 * scoring + 0.24 * creating + 0.16 * shooting + 0.16 * dribbling + 0.14 * duels + 0.14 * stability
    elif role == "DEF":
        overall = 0.06 * scoring + 0.12 * creating + 0.08 * shooting + 0.10 * dribbling + 0.40 * duels + 0.24 * stability
    else:
        overall = 0.04 * scoring + 0.04 * creating + 0.04 * shooting + 0.08 * dribbling + 0.48 * duels + 0.32 * stability

    return radar, round(overall, 1)


def _predict_team_lineup(
    team_ctx: TeamContext,
    kickoff_date: date,
    is_home: bool,
    repo: SQLiteRepository | None,
    confirmed_block: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Predict a team's starting XI, formation, injury replacements, and per-player radar stats."""
    tactical_blob = repo.cache_get(f"espn:tactical_team_v1:{team_ctx.team_id}", allow_stale=True) if repo else None
    espn_tid = str((tactical_blob or {}).get("espn_team_id") or "")
    squad_list = list((tactical_blob or {}).get("squad") or [])
    recent_events = list((tactical_blob or {}).get("recent_events") or [])

    squad_by_key: dict[str, dict[str, Any]] = {_norm_player_key(sq["name"]): sq for sq in squad_list}
    ctx_avail_by_key: dict[str, str] = {
        _norm_player_key(kp.player_name): kp.availability.value for kp in team_ctx.key_players
    }

    all_lineup_samples: list[tuple[int, str, dict[str, Any]]] = []
    if repo and espn_tid:
        for ev_meta in recent_events:
            eid = str(ev_meta.get("event_id") or "")
            d_str = str(ev_meta.get("date") or "")
            if not eid or not d_str:
                continue
            try:
                days_ago = (kickoff_date - date.fromisoformat(d_str)).days
            except ValueError:
                days_ago = 15
            if days_ago <= 0:
                continue
            ev_lineups = repo.cache_get(f"espn:lineup_ev_v1:{eid}", allow_stale=True)
            if isinstance(ev_lineups, dict) and espn_tid in ev_lineups:
                all_lineup_samples.append((days_ago, d_str, ev_lineups[espn_tid]))

    all_lineup_samples.sort(key=lambda item: item[0])
    window_30d = [item for item in all_lineup_samples if item[0] <= 35]
    samples = window_30d if len(window_30d) >= 2 else all_lineup_samples[:5]
    is_30d_window = len(window_30d) >= 2

    player_agg: dict[str, dict[str, Any]] = {}
    formation_weights: Counter[str] = Counter()

    def _ensure_player(name: str, pid: str = "", jersey: str = "", pos_abbr: str = "", pos_name: str = "") -> dict[str, Any]:
        nk = _norm_player_key(name)
        if nk not in player_agg:
            sq = squad_by_key.get(nk) or {}
            p_abbr = pos_abbr or sq.get("pos_abbr") or ""
            p_name = pos_name or sq.get("pos_name") or ""
            avail = ctx_avail_by_key.get(nk) or sq.get("availability") or PlayerAvailability.PROBABLE.value
            player_agg[nk] = {
                "key": nk,
                "id": pid or sq.get("id") or nk,
                "name": sq.get("name") or name,
                "jersey": jersey or sq.get("jersey") or "",
                "photo": sq.get("headshot") or "",
                "pos_counts": Counter(),
                "flank_counts": Counter(),
                "fine_role_counts": Counter(),
                "fp_counts": Counter(),
                "default_pos_abbr": p_abbr,
                "default_pos_name": p_name,
                "starts_30d": 0,
                "apps_30d": 0,
                "recency_score": 0.0,
                "availability": avail,
                "injury_note": sq.get("injury_note") or "",
                "season": dict(sq.get("season") or {}),
                "recent": defaultdict(int),
            }
        rec = player_agg[nk]
        if jersey and not rec["jersey"]:
            rec["jersey"] = jersey
        return rec

    for sq in squad_list:
        rec = _ensure_player(sq["name"], sq.get("id", ""), sq.get("jersey", ""), sq.get("pos_abbr", ""), sq.get("pos_name", ""))
        rec["fine_role_counts"][_classify_fine_role(sq.get("pos_abbr", ""), sq.get("pos_name", ""))] += 0.20

    # Track per-formationPlace tactical metadata (e.g. what fine_role & flank each fp played in the chosen formation)
    fp_role_meta: dict[int, tuple[Counter[str], Counter[str]]] = defaultdict(lambda: (Counter(), Counter()))

    for idx, (_days_ago, _d_str, blk) in enumerate(samples):
        w_rec = 0.86 ** idx
        form = str(blk.get("formation") or "").strip()
        if form:
            formation_weights[form] += w_rec

        for p in blk.get("starters") or []:
            rec = _ensure_player(p["name"], p.get("id", ""), p.get("jersey", ""), p.get("pos_abbr", ""), p.get("pos_name", ""))
            rec["starts_30d"] += 1
            rec["apps_30d"] += 1
            rec["recency_score"] += w_rec
            p_abbr = p.get("pos_abbr") or rec["default_pos_abbr"]
            p_name = p.get("pos_name") or rec["default_pos_name"]
            f_role = _classify_fine_role(p_abbr, p_name)
            flank = _classify_flank(p_abbr, p_name)
            if p_abbr:
                rec["pos_counts"][p_abbr] += w_rec
            rec["flank_counts"][flank] += w_rec
            rec["fine_role_counts"][f_role] += w_rec
            fp = p.get("formation_place")
            if isinstance(fp, int) and 1 <= fp <= 11:
                rec["fp_counts"][fp] += w_rec
                fp_role_meta[fp][0][f_role] += w_rec
                fp_role_meta[fp][1][flank] += w_rec

            st = p.get("stats") or {}
            rec["recent"]["apps"] += 1
            for sk in ("goals", "assists", "shots", "sot", "fouls_committed", "fouls_suffered", "yellow_cards", "saves", "goals_conceded"):
                rec["recent"][sk] += int(st.get(sk, 0))

        for p in blk.get("bench") or []:
            if not p.get("subbed_in"):
                continue
            rec = _ensure_player(p["name"], p.get("id", ""), p.get("jersey", ""), p.get("pos_abbr", ""), p.get("pos_name", ""))
            rec["apps_30d"] += 1
            rec["recency_score"] += w_rec * 0.22
            st = p.get("stats") or {}
            rec["recent"]["apps"] += 1
            for sk in ("goals", "assists", "shots", "sot", "fouls_committed", "fouls_suffered", "yellow_cards", "saves", "goals_conceded"):
                rec["recent"][sk] += int(st.get(sk, 0))

    if len(player_agg) < 5:
        return {
            "available": False,
            "formation": "4-3-3",
            "is_confirmed": False,
            "basis_label": "暂缺近 30 天首发阵容数据",
            "sample_matches": 0,
            "starters": [],
            "absent_starters": [],
        }

    is_confirmed = False
    if confirmed_block and len(confirmed_block.get("starters") or []) >= 11:
        is_confirmed = True
        raw_form = str(confirmed_block.get("formation") or "").strip() or (
            formation_weights.most_common(1)[0][0] if formation_weights else "4-3-3"
        )
        basis_label = "已同步官方首发 11 人"
    elif formation_weights:
        raw_form = formation_weights.most_common(1)[0][0]
        basis_label = f"基于近 30 天 {len(samples)} 场正式赛预测" if is_30d_window else f"基于近 {len(samples)} 场正式赛预测"
    else:
        raw_form = "4-3-3"
        basis_label = "基于本季主力出勤推演"

    clean_form, slots = _build_formation_slots(raw_form, is_home=is_home)
    n_samples = len(samples)
    flank_order = {"LEFT": 0, "CENTER": 1, "RIGHT": 2}

    def _rec_fine_role(rec: dict[str, Any], override_pos: str = "") -> str:
        if override_pos:
            return _classify_fine_role(override_pos, rec.get("default_pos_name", ""))
        if rec["fine_role_counts"]:
            return rec["fine_role_counts"].most_common(1)[0][0]
        return _classify_fine_role(rec.get("default_pos_abbr", ""), rec.get("default_pos_name", ""))

    def _rec_flank(rec: dict[str, Any], override_pos: str = "") -> str:
        if override_pos:
            return _classify_flank(override_pos, rec.get("default_pos_name", ""))
        if rec["flank_counts"]:
            return rec["flank_counts"].most_common(1)[0][0]
        return _classify_flank(rec.get("default_pos_abbr", ""), rec.get("default_pos_name", ""))

    def _base_priority(rec: dict[str, Any]) -> float:
        season_starts = int(rec["season"].get("starts", 0))
        season_apps = int(rec["season"].get("apps", 0))
        sc = rec["recency_score"] * 12.0 + season_starts * 0.45 + season_apps * 0.10
        if rec["availability"] == PlayerAvailability.DOUBTFUL.value:
            sc *= 0.85
        return sc

    # Map each formation slot to its best-matching ESPN formationPlace (1..11) if available
    slot_to_fp: dict[int, int] = {}
    if fp_role_meta:
        unused_fps = set(fp_role_meta.keys())
        for slot in slots:
            best_fp = None
            best_s = -1.0
            for fp in list(unused_fps):
                rc, fc = fp_role_meta[fp]
                fp_role = rc.most_common(1)[0][0] if rc else "CM"
                fp_flank = fc.most_common(1)[0][0] if fc else "CENTER"
                compat = _FINE_ROLE_COMPAT.get(slot["fine_role"], {}).get(fp_role, 0.0)
                if fp == 1 and slot["fine_role"] == "GK":
                    compat += 50.0
                if fp == 9 and slot["fine_role"] == "ST":
                    compat += 30.0
                flank_bonus = 25.0 if fp_flank == slot["flank"] else (8.0 if abs(flank_order[fp_flank] - flank_order[slot["flank"]]) == 1 else 0.0)
                if compat + flank_bonus > best_s:
                    best_s = compat + flank_bonus
                    best_fp = fp
            if best_fp is not None and best_s >= 50.0:
                slot_to_fp[slot["slot_idx"]] = best_fp
                unused_fps.discard(best_fp)

    absent_starters: list[dict[str, Any]] = []
    placed_starters: list[dict[str, Any]] = []

    if is_confirmed and confirmed_block:
        # Globally optimal assignment of the 11 official confirmed starters onto the 11 formation slots
        conf_pool = []
        for p in (confirmed_block.get("starters") or [])[:11]:
            rec = _ensure_player(p["name"], p.get("id", ""), p.get("jersey", ""), p.get("pos_abbr", ""), p.get("pos_name", ""))
            rec["availability"] = PlayerAvailability.CONFIRMED_XI.value
            conf_pool.append((rec, p.get("pos_abbr") or rec["default_pos_abbr"], p.get("formation_place")))

        n_s = len(slots)
        n_p = len(conf_pool)
        cost = np.zeros((n_s, n_p), dtype=np.float64)
        for si, slot in enumerate(slots):
            target_fp = slot_to_fp.get(slot["slot_idx"])
            for pi, (rec, pos_abbr, fp) in enumerate(conf_pool):
                fr = _rec_fine_role(rec, pos_abbr)
                fl = _rec_flank(rec, pos_abbr)
                sc = _FINE_ROLE_COMPAT.get(slot["fine_role"], {}).get(fr, -40.0)
                if slot["fine_role"] == "GK" and fr != "GK":
                    sc = -500.0
                elif slot["fine_role"] != "GK" and fr == "GK":
                    sc = -500.0
                if target_fp is not None and fp == target_fp:
                    sc += 65.0
                if fl == slot["flank"]:
                    sc += 24.0
                elif abs(flank_order[fl] - flank_order[slot["flank"]]) == 1:
                    sc += 8.0
                cost[si, pi] = -sc

        row_ind, col_ind = linear_sum_assignment(cost)
        assigned_map = {
            slots[ri]["slot_idx"]: (slots[ri], conf_pool[ci][0], conf_pool[ci][1], "")
            for ri, ci in zip(row_ind, col_ind)
        }
        slot_assignments = [assigned_map[s["slot_idx"]] for s in slots if s["slot_idx"] in assigned_map]
    else:
        # Globally optimal 11-slot assignment via Hungarian algorithm (prevents wingers stealing ST or CDMs at RW!)
        seen_absent: set[str] = set()
        all_recs = list(player_agg.values())
        healthy_recs = [
            r for r in all_recs if r["availability"] not in (PlayerAvailability.OUT.value, PlayerAvailability.BENCHED.value)
        ]
        unavailable_recs = [
            r
            for r in all_recs
            if r["availability"] in (PlayerAvailability.OUT.value, PlayerAvailability.BENCHED.value)
            and (r["starts_30d"] >= 1 or int(r["season"].get("starts", 0)) >= 4)
        ]

        def _slot_fit_score(slot: dict[str, Any], rec: dict[str, Any]) -> float:
            fr = _rec_fine_role(rec)
            fl = _rec_flank(rec)
            if slot["fine_role"] == "GK" and fr != "GK":
                return -800.0
            if slot["fine_role"] != "GK" and fr == "GK":
                return -800.0
            compat = _FINE_ROLE_COMPAT.get(slot["fine_role"], {}).get(fr, -60.0)
            flank_bonus = (
                26.0
                if fl == slot["flank"]
                else (8.0 if abs(flank_order[fl] - flank_order[slot["flank"]]) == 1 else 0.0)
            )
            fp_bonus = 0.0
            target_fp = slot_to_fp.get(slot["slot_idx"])
            if target_fp is not None and rec["fp_counts"].get(target_fp, 0.0) > 0:
                fp_bonus = 36.0 + rec["fp_counts"][target_fp] * 14.0
            return compat + flank_bonus + fp_bonus + _base_priority(rec) * 1.45

        if not healthy_recs:
            slot_assignments = []
        else:
            n_s = len(slots)
            n_p = len(healthy_recs)
            cost = np.zeros((n_s, n_p), dtype=np.float64)
            for si, slot in enumerate(slots):
                for pi, rec in enumerate(healthy_recs):
                    cost[si, pi] = -_slot_fit_score(slot, rec)

            row_ind, col_ind = linear_sum_assignment(cost)
            used_unavail_keys: set[str] = set()
            assignments_by_idx: dict[int, tuple[dict[str, Any], dict[str, Any], str, str]] = {}

            for ri, ci in zip(row_ind, col_ind):
                slot = slots[ri]
                best_rec = healthy_recs[ci]
                best_score = -float(cost[ri, ci])

                # Detect if an injured/unavailable regular would have beaten best_rec for this exact slot
                rep_for = ""
                best_unavail = None
                best_u_sc = best_score
                for urec in unavailable_recs:
                    if urec["key"] in used_unavail_keys:
                        continue
                    u_sc = _slot_fit_score(slot, urec)
                    if u_sc > best_u_sc and _base_priority(urec) > _base_priority(best_rec):
                        best_u_sc = u_sc
                        best_unavail = urec
                if best_unavail is not None:
                    used_unavail_keys.add(best_unavail["key"])
                    rep_for = best_unavail["name"]
                    if best_unavail["key"] not in seen_absent:
                        seen_absent.add(best_unavail["key"])
                        absent_starters.append(
                            {
                                "name": best_unavail["name"],
                                "role": slot["role"],
                                "pos_zh": slot["slot_pos_zh"],
                                "availability": best_unavail["availability"],
                                "reason": best_unavail["injury_note"]
                                or ("轮休/替补" if best_unavail["availability"] == "BENCHED" else "伤停缺阵"),
                            }
                        )

                best_pos = best_rec["pos_counts"].most_common(1)[0][0] if best_rec["pos_counts"] else best_rec["default_pos_abbr"]
                assignments_by_idx[slot["slot_idx"]] = (slot, best_rec, best_pos, rep_for)

            # Include any other notable injured regulars even if not paired to one slot
            for urec in sorted(unavailable_recs, key=_base_priority, reverse=True):
                if urec["key"] not in seen_absent:
                    seen_absent.add(urec["key"])
                    absent_starters.append(
                        {
                            "name": urec["name"],
                            "role": _classify_pos_group(urec["default_pos_abbr"], urec["default_pos_name"]),
                            "pos_zh": POS_ZH_MAP.get(urec["default_pos_abbr"], "主力"),
                            "availability": urec["availability"],
                            "reason": urec["injury_note"]
                            or ("轮休/替补" if urec["availability"] == "BENCHED" else "伤停缺阵"),
                        }
                    )

            slot_assignments = [assignments_by_idx[s["slot_idx"]] for s in slots if s["slot_idx"] in assignments_by_idx]

    for slot, rec, pos_abbr, rep_for in slot_assignments:
        radar, overall = _compute_player_radar(
            role=slot["role"],
            season=rec["season"],
            recent=dict(rec["recent"]),
            starts_30d=rec["starts_30d"],
            matches_30d=n_samples,
        )
        short_name = rec["name"].split()[-1] if len(rec["name"]) > 12 else rec["name"]
        placed_starters.append(
            {
                "id": f"{'h' if is_home else 'a'}_{rec['id']}",
                "raw_id": rec["id"],
                "name": rec["name"],
                "short_name": short_name,
                "jersey": rec["jersey"] or "-",
                "photo": rec.get("photo") or "",
                "role": slot["role"],
                "fine_role": slot["fine_role"],
                "flank": slot["flank"],
                "pos_abbr": pos_abbr or slot["role"],
                "pos_zh": slot["slot_pos_zh"],
                "slot_pos_zh": slot["slot_pos_zh"],
                "x": slot["x"],
                "y": slot["y"],
                "starts_30d": rec["starts_30d"],
                "matches_30d": n_samples,
                "availability": rec["availability"],
                "replaced_for": rep_for,
                "overall": overall,
                "radar": radar,
                "season": {
                    "apps": int(rec["season"].get("apps", 0)),
                    "starts": int(rec["season"].get("starts", 0)),
                    "goals": int(rec["season"].get("goals", 0)),
                    "assists": int(rec["season"].get("assists", 0)),
                    "shots": int(rec["season"].get("shots", 0)),
                    "sot": int(rec["season"].get("sot", 0)),
                    "fouls_suffered": int(rec["season"].get("fouls_suffered", 0)),
                    "fouls_committed": int(rec["season"].get("fouls_committed", 0)),
                    "yellow_cards": int(rec["season"].get("yellow_cards", 0)),
                    "saves": int(rec["season"].get("saves", 0)),
                },
                "recent_30d": {
                    "apps": int(rec["recent"].get("apps", 0)),
                    "starts": rec["starts_30d"],
                    "goals": int(rec["recent"].get("goals", 0)),
                    "assists": int(rec["recent"].get("assists", 0)),
                    "shots": int(rec["recent"].get("shots", 0)),
                    "sot": int(rec["recent"].get("sot", 0)),
                    "fouls_suffered": int(rec["recent"].get("fouls_suffered", 0)),
                    "fouls_committed": int(rec["recent"].get("fouls_committed", 0)),
                },
            }
        )

    return {
        "available": len(placed_starters) >= 5,
        "formation": clean_form,
        "is_confirmed": is_confirmed,
        "basis_label": basis_label,
        "sample_matches": n_samples,
        "starters": placed_starters,
        "absent_starters": absent_starters[:4],
    }


def _pick_best_player(
    starters: list[dict[str, Any]],
    predicate: Any,
    used_ids: set[str] | None = None,
    sort_key: Any = None,
) -> dict[str, Any] | None:
    pool = [p for p in starters if predicate(p)]
    if used_ids:
        fresh = [p for p in pool if p["id"] not in used_ids]
        if fresh:
            pool = fresh
    if not pool:
        return None
    if sort_key is not None:
        pool.sort(key=sort_key, reverse=True)
    else:
        pool.sort(key=lambda p: (p["overall"], p["season"]["goals"] + p["season"]["assists"], p["starts_30d"]), reverse=True)
    return pool[0]


def _player_brief_stat(p: dict[str, Any]) -> str:
    r30 = p["recent_30d"]
    sea = p["season"]
    if p["role"] == "GK":
        return f"本季 {sea['saves']} 扑救 · 近月首发 {p['starts_30d']} 场"
    if p["role"] == "DEF":
        extra = f" · {sea['goals']}球{sea['assists']}助" if (sea["goals"] + sea["assists"]) > 0 else ""
        return f"近月首发 {p['starts_30d']} 场 · 对抗分 {p['radar']['duels']}{extra}"
    r_ga = f"近月 {r30['goals']}球{r30['assists']}助" if r30["apps"] > 0 else f"近月首发 {p['starts_30d']}场"
    return f"{r_ga} · 本季 {sea['goals']}球{sea['assists']}助"


def _build_tactical_matchups(
    home_name: str,
    away_name: str,
    home_starters: list[dict[str, Any]],
    away_starters: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[str]]:
    """Build 4 concrete tactical head-to-head duels and select the default core-star radar pair."""
    if not home_starters or not away_starters:
        return [], []

    used_h: set[str] = set()
    used_a: set[str] = set()
    matchups: list[dict[str, Any]] = []

    def _add_matchup(
        mid: str,
        zone_title: str,
        zone_sub: str,
        hp: dict[str, Any] | None,
        ap: dict[str, Any] | None,
        focus_h: str,
        focus_a: str,
    ) -> None:
        if not hp or not ap:
            return
        used_h.add(hp["id"])
        used_a.add(ap["id"])

        h_power = hp["radar"].get(focus_h, hp["overall"]) * 0.55 + hp["overall"] * 0.45
        a_power = ap["radar"].get(focus_a, ap["overall"]) * 0.55 + ap["overall"] * 0.45
        gap = h_power - a_power
        if gap >= 5.5:
            edge = "HOME"
            verdict = f"{home_name}占优"
        elif gap <= -5.5:
            edge = "AWAY"
            verdict = f"{away_name}占优"
        else:
            edge = "EVEN"
            verdict = "针锋相对"

        matchups.append(
            {
                "id": mid,
                "title": zone_title,
                "subtitle": zone_sub,
                "home_player_id": hp["id"],
                "away_player_id": ap["id"],
                "home_name": hp["name"],
                "home_pos": hp["pos_zh"],
                "home_jersey": hp["jersey"],
                "home_photo": hp.get("photo") or "",
                "home_stat": _player_brief_stat(hp),
                "away_name": ap["name"],
                "away_pos": ap["pos_zh"],
                "away_jersey": ap["jersey"],
                "away_photo": ap.get("photo") or "",
                "away_stat": _player_brief_stat(ap),
                "edge": edge,
                "verdict": verdict,
            }
        )

    # 1. Striker vs Center-Back (Central box clash)
    h_st = _pick_best_player(
        home_starters,
        lambda p: p["fine_role"] == "ST" or p["role"] == "FWD",
        sort_key=lambda p: (p["fine_role"] == "ST", p["radar"]["scoring"], p["overall"]),
    )
    a_cb = _pick_best_player(
        away_starters,
        lambda p: p["fine_role"] == "CB" or p["role"] == "DEF",
        sort_key=lambda p: (p["fine_role"] == "CB", p["radar"]["duels"], p["overall"]),
    )
    _add_matchup("box_duel", "锋卫焦点对决", f"{home_name}箭头 vs {away_name}防线核心", h_st, a_cb, "scoring", "duels")

    # 2. Left Flank Corridor (Home Left [top] vs Away Right [top])
    h_left = _pick_best_player(
        home_starters,
        lambda p: p["flank"] == "LEFT" and p["fine_role"] in ("WINGER", "AM", "WB"),
        used_h,
    ) or _pick_best_player(home_starters, lambda p: p["flank"] == "LEFT", used_h)
    a_right = _pick_best_player(
        away_starters,
        lambda p: p["flank"] == "RIGHT" and p["fine_role"] in ("FB", "WB", "CB"),
        used_a,
    ) or _pick_best_player(away_starters, lambda p: p["flank"] == "RIGHT", used_a)
    _add_matchup("left_flank", "左路走廊碰撞", f"{home_name}左翼 vs {away_name}右路", h_left, a_right, "dribbling", "duels")

    # 3. Right Flank Corridor (Home Right [bottom] vs Away Left [bottom])
    h_right = _pick_best_player(
        home_starters,
        lambda p: p["flank"] == "RIGHT" and p["fine_role"] in ("WINGER", "AM", "WB"),
        used_h,
    ) or _pick_best_player(home_starters, lambda p: p["flank"] == "RIGHT", used_h)
    a_left = _pick_best_player(
        away_starters,
        lambda p: p["flank"] == "LEFT" and p["fine_role"] in ("FB", "WB", "CB"),
        used_a,
    ) or _pick_best_player(away_starters, lambda p: p["flank"] == "LEFT", used_a)
    _add_matchup("right_flank", "右路走廊碰撞", f"{home_name}右翼 vs {away_name}左路", h_right, a_left, "dribbling", "duels")

    # 4. Midfield Engine Room (Central control)
    h_mid = _pick_best_player(
        home_starters,
        lambda p: p["fine_role"] in ("CM", "AM"),
        used_h,
        sort_key=lambda p: (p["fine_role"] == "CM", p["radar"]["creating"], p["overall"]),
    ) or _pick_best_player(home_starters, lambda p: p["role"] == "MID", used_h)
    a_mid = _pick_best_player(
        away_starters,
        lambda p: p["fine_role"] in ("CM", "AM"),
        used_a,
        sort_key=lambda p: (p["fine_role"] == "CM", p["radar"]["creating"], p["overall"]),
    ) or _pick_best_player(away_starters, lambda p: p["role"] == "MID", used_a)
    _add_matchup("midfield_hub", "中场枢纽博弈", "双方中路组织与节拍器对决", h_mid, a_mid, "creating", "creating")

    # Default radar pair: each side's #1 attacking/overall outfield star
    h_star = _pick_best_player(
        home_starters,
        lambda p: p["role"] in ("FWD", "MID"),
        sort_key=lambda p: (p["season"]["goals"] * 2 + p["season"]["assists"] * 1.5 + p["overall"] * 0.25),
    ) or home_starters[0]
    a_star = _pick_best_player(
        away_starters,
        lambda p: p["role"] in ("FWD", "MID"),
        sort_key=lambda p: (p["season"]["goals"] * 2 + p["season"]["assists"] * 1.5 + p["overall"] * 0.25),
    ) or away_starters[0]

    return matchups, [h_star["id"], a_star["id"]]


def build_tactical_preview(
    ctx: CanonicalMatchContext,
    repo: SQLiteRepository | None,
) -> dict[str, Any]:
    """Assemble predicted starting XIs, tactical matchups, and 6-axis core-player radar payload."""
    conf_blob = (
        repo.cache_get(
            f"espn:confirmed_xi_v1:{ctx.home.team_id}:{ctx.away.team_id}:{ctx.kickoff_date.isoformat()}",
            allow_stale=True,
        )
        if repo
        else None
    )
    home_conf = away_conf = None
    if isinstance(conf_blob, dict):
        for blk in conf_blob.values():
            if blk.get("homeAway") == "home":
                home_conf = blk
            elif blk.get("homeAway") == "away":
                away_conf = blk

    home_xi = _predict_team_lineup(ctx.home, ctx.kickoff_date, is_home=True, repo=repo, confirmed_block=home_conf)
    away_xi = _predict_team_lineup(ctx.away, ctx.kickoff_date, is_home=False, repo=repo, confirmed_block=away_conf)

    available = bool(home_xi["available"] and away_xi["available"])
    matchups, default_pair = (
        _build_tactical_matchups(
            ctx.home.display_name,
            ctx.away.display_name,
            home_xi["starters"],
            away_xi["starters"],
        )
        if available
        else ([], [])
    )

    return {
        "available": available,
        "radar_axes": RADAR_AXES,
        "home": home_xi,
        "away": away_xi,
        "matchups": matchups,
        "default_radar_pair": default_pair,
    }
