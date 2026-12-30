"""Zero-key official player season headshot cutout resolver with 30-day local SQLite caching.

Resolution priority:
  1. Cached SQLite portrait URL (0.00ms, 30-day TTL)
  2. Official Premier League FPL bootstrap-static bulk table (1 request caches all ~690 EPL cutouts for 24h)
  3. Open FotMob squad-member index -> official transparent season PNG cutout CDN (covers all Top-5 leagues & UCL)
"""

from __future__ import annotations

import asyncio
from typing import Any

from football_predictor.adapters.base import BaseAdapter
from football_predictor.domain.team_resolver import strip_accents
from football_predictor.storage.sqlite_repo import SQLiteRepository

FPL_CACHE_KEY = "photos:fpl_bootstrap_v2"
FPL_TTL_SECONDS = 24 * 3600
PLAYER_PHOTO_TTL_SECONDS = 30 * 24 * 3600


def _norm_person(name: str) -> str:
    return "".join(ch for ch in strip_accents(name).lower() if ch.isalnum())


def _norm_team_words(name: str) -> set[str]:
    cleaned = strip_accents(name).lower()
    words = "".join(ch if ch.isalnum() else " " for ch in cleaned).split()
    skip = {"fc", "cf", "ac", "as", "sc", "sv", "afc", "rc", "ud", "cd", "de", "la", "le", "the", "club"}
    return {w for w in words if len(w) >= 3 and w not in skip}


async def _load_fpl_headshots_map(adapter: BaseAdapter, repo: SQLiteRepository) -> dict[str, str]:
    """Fetch & cache all ~690 official Premier League season portrait cutouts in a single call."""
    cached = repo.cache_get(FPL_CACHE_KEY)
    if isinstance(cached, dict) and cached:
        return cached

    async def _fetch() -> dict[str, str]:
        data = await adapter._get_json(
            "https://fantasy.premierleague.com/api/bootstrap-static/",
            timeout_override=4.5,
            retries_override=0,
        )
        if not isinstance(data, dict):
            return {}
        out: dict[str, str] = {}
        for el in data.get("elements") or []:
            code = el.get("code")
            if not code:
                continue
            url = f"https://resources.premierleague.com/premierleague25/photos/players/110x140/{code}.png"
            first = str(el.get("first_name") or "").strip()
            second = str(el.get("second_name") or "").strip()
            web = str(el.get("web_name") or "").strip()
            full = f"{first} {second}".strip()
            cands = [full, web]
            f_toks = first.split()
            s_toks = second.split()
            if f_toks and s_toks:
                cands.append(f"{f_toks[0]} {s_toks[-1]}")
                if len(s_toks) >= 2:
                    cands.append(f"{f_toks[0]} {s_toks[0]}")
            for cand in cands:
                k = _norm_person(cand)
                if k and k not in out:
                    out[k] = url
        if out:
            repo.cache_set(FPL_CACHE_KEY, out, FPL_TTL_SECONDS)
        return out

    return await adapter._singleflight(FPL_CACHE_KEY, _fetch)


async def _lookup_fotmob_player_photo(
    adapter: BaseAdapter,
    repo: SQLiteRepository,
    player_name: str,
    team_en: str,
) -> str:
    """Resolve official transparent player cutout URL via open FotMob suggest index (cached 30d)."""
    p_key = _norm_person(player_name)
    if not p_key:
        return ""
    ck = f"photos:player_v1:{p_key}"
    cached = repo.cache_get(ck)
    if isinstance(cached, dict) and "url" in cached:
        return str(cached["url"] or "")

    async def _fetch() -> str:
        data = await adapter._get_json(
            "https://apigw.fotmob.com/searchapi/suggest",
            params={"term": player_name, "lang": "en"},
            timeout_override=3.2,
            retries_override=0,
        )
        if not isinstance(data, dict):
            return ""
        team_toks = _norm_team_words(team_en)
        candidates: list[tuple[int, str]] = []
        for grp in data.get("squadMemberSuggest") or []:
            for opt in grp.get("options") or []:
                pl = opt.get("payload") or {}
                pid = pl.get("id")
                if not pid:
                    continue
                opt_text = str(opt.get("text") or "")
                opt_name = opt_text.split("|")[0].strip() if "|" in opt_text else opt_text
                t_name = str(pl.get("teamName") or "")
                score = 0
                if _norm_person(opt_name) == p_key:
                    score += 50
                elif p_key in _norm_person(opt_name) or _norm_person(opt_name) in p_key:
                    score += 25
                if team_toks and (_norm_team_words(t_name) & team_toks):
                    score += 40
                candidates.append((score, str(pid)))
        if not candidates:
            repo.cache_set(ck, {"url": ""}, 24 * 3600)
            return ""
        candidates.sort(key=lambda x: x[0], reverse=True)
        best_pid = candidates[0][1]
        url = f"https://images.fotmob.com/image_resources/playerimages/{best_pid}.png"
        repo.cache_set(ck, {"url": url}, PLAYER_PHOTO_TTL_SECONDS)
        return url

    return await adapter._singleflight(ck, _fetch)


async def enrich_match_player_headshots(
    match_meta: dict[str, Any],
    adapter: BaseAdapter,
    repo: SQLiteRepository | None,
    league_code: str = "UNKNOWN",
) -> None:
    """In-place attach official season headshot cutout URLs onto tactical_preview & key players."""
    if repo is None or not isinstance(match_meta, dict):
        return

    tp = match_meta.get("tactical_preview") or {}
    home_en = str(match_meta.get("home_en") or "")
    away_en = str(match_meta.get("away_en") or "")

    # Collect all distinct players needing a portrait: (norm_key, name, team_en)
    targets: dict[str, tuple[str, str]] = {}

    def _collect(players: list[dict[str, Any]], t_en: str) -> None:
        for p in players or []:
            nm = str(p.get("name") or "").strip()
            if not nm or p.get("photo"):
                continue
            k = _norm_person(nm)
            if k and k not in targets:
                targets[k] = (nm, t_en)

    if tp.get("available"):
        _collect((tp.get("home") or {}).get("starters") or [], home_en)
        _collect((tp.get("away") or {}).get("starters") or [], away_en)
    _collect(match_meta.get("home_players") or [], home_en)
    _collect(match_meta.get("away_players") or [], away_en)

    if not targets:
        return

    resolved: dict[str, str] = {}

    # 1. Check 30-day per-player SQLite cache first (0.00ms)
    missing_keys: list[str] = []
    for k in targets:
        hit = repo.cache_get(f"photos:player_v1:{k}")
        if isinstance(hit, dict) and hit.get("url"):
            resolved[k] = str(hit["url"])
        else:
            missing_keys.append(k)

    # 2. For EPL matches, resolve from single-call FPL official studio cutouts table (24h cached)
    if missing_keys and league_code.upper() == "EPL":
        fpl_map = await _load_fpl_headshots_map(adapter, repo)
        still_missing: list[str] = []
        for k in missing_keys:
            url = fpl_map.get(k)
            if not url:
                # Also try matching surname when unique in FPL
                parts = targets[k][0].strip().split()
                if len(parts) >= 2:
                    url = fpl_map.get(_norm_person(parts[-1]))
            if url:
                resolved[k] = url
                repo.cache_set(f"photos:player_v1:{k}", {"url": url}, PLAYER_PHOTO_TTL_SECONDS)
            else:
                still_missing.append(k)
        missing_keys = still_missing

    # 3. Resolve remaining players concurrently via open FotMob index (soft 4.0s total budget)
    if missing_keys:
        sem = asyncio.Semaphore(10)

        async def _one(k: str) -> tuple[str, str]:
            nm, t_en = targets[k]
            async with sem:
                try:
                    u = await _lookup_fotmob_player_photo(adapter, repo, nm, t_en)
                    return k, u
                except Exception:
                    return k, ""

        try:
            pairs = await asyncio.wait_for(
                asyncio.gather(*(_one(k) for k in missing_keys), return_exceptions=True),
                timeout=4.5,
            )
            for item in pairs:
                if isinstance(item, tuple) and item[1]:
                    resolved[item[0]] = item[1]
        except asyncio.TimeoutError:
            pass

    if not resolved:
        return

    # Attach resolved URLs to tactical starters, matchups, and key players
    def _apply(players: list[dict[str, Any]]) -> None:
        for p in players or []:
            if p.get("photo"):
                continue
            k = _norm_person(str(p.get("name") or ""))
            if k in resolved:
                p["photo"] = resolved[k]

    if tp.get("available"):
        _apply((tp.get("home") or {}).get("starters") or [])
        _apply((tp.get("away") or {}).get("starters") or [])
        for m in tp.get("matchups") or []:
            if not m.get("home_photo"):
                hk = _norm_person(str(m.get("home_name") or ""))
                if hk in resolved:
                    m["home_photo"] = resolved[hk]
            if not m.get("away_photo"):
                ak = _norm_person(str(m.get("away_name") or ""))
                if ak in resolved:
                    m["away_photo"] = resolved[ak]

    _apply(match_meta.get("home_players") or [])
    _apply(match_meta.get("away_players") or [])
