"""Real-time pre-match news & sentiment crawler (Tavily/Serper optional + zero-key Sports RSS & Google News RSS)."""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from typing import Any
from urllib.parse import quote_plus, urlparse

import feedparser

from football_predictor.adapters.base import BaseAdapter
from football_predictor.adapters.football_api import ESPN_LEAGUE_SLUGS
from football_predictor.domain.schemas import RawNewsArticle, SourceTier, TargetSide
from football_predictor.domain.team_resolver import TeamIdentity

NEWS_TTL_SECONDS = 2 * 3600
FEED_CACHE_TTL_SECONDS = 20 * 60
NEWS_SOFT_TIMEOUT_SECONDS = 3.2

TIER_A_DOMAINS = (
    "bbc.co.uk",
    "bbc.com",
    "skysports.com",
    "theathletic.com",
    "nytimes.com",
    "kicker.de",
    "lequipe.fr",
    "theguardian.com",
    "reuters.com",
    "apnews.com",
)
TIER_B_DOMAINS = (
    "espn.com",
    "espn.co.uk",
    "goal.com",
    "marca.com",
    "as.com",
    "gazzetta.it",
    "bild.de",
    "transfermarkt.com",
    "uefa.com",
    "premierleague.com",
    "bundesliga.com",
    "skysport.de",
)

FREE_SPORTS_RSS_FEEDS = [
    ("BBC Sport", "https://feeds.bbci.co.uk/sport/football/rss.xml", SourceTier.A),
    ("Sky Sports", "https://www.skysports.com/rss/12040", SourceTier.A),
    ("ESPN Football", "https://www.espn.com/espn/rss/soccer/news", SourceTier.B),
]


def classify_source_tier(url: str, source_name: str = "") -> SourceTier:
    host = (urlparse(url).netloc or "").lower()
    src_low = source_name.lower()
    if any(d in host for d in TIER_A_DOMAINS) or any(
        k in src_low for k in ("bbc", "sky sports", "the athletic", "kicker", "guardian", "reuters", "official")
    ):
        return SourceTier.A
    if any(d in host for d in TIER_B_DOMAINS) or any(
        k in src_low for k in ("espn", "goal", "marca", "gazzetta", "bild", "uefa", "bundesliga", "premier league")
    ):
        return SourceTier.B
    return SourceTier.C


def _parse_pub_date(raw: str | None) -> datetime:
    if not raw:
        return datetime.now(timezone.utc)
    try:
        dt = parsedate_to_datetime(raw)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    except Exception:
        try:
            dt = datetime.fromisoformat(raw.replace("Z", "+00:00"))
            return dt.astimezone(timezone.utc) if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
        except Exception:
            return datetime.now(timezone.utc)


class NewsSearchAdapter(BaseAdapter):
    """Fetch pre-match news articles via optional Tavily/Serper APIs and free zero-key Sports/Google RSS."""

    async def prewarm_feeds(self, competition_code: str = "EPL") -> None:
        """Warm league-level ESPN news + global sports RSS feeds in the background."""
        slug = ESPN_LEAGUE_SLUGS.get(competition_code, "eng.1")
        coros = [
            self._fetch_cached_espn_league_json(slug, force_refresh=False),
            *(
                self._fetch_cached_rss_entries(name, url, force_refresh=False)
                for name, url, _ in FREE_SPORTS_RSS_FEEDS
            ),
        ]
        await asyncio.gather(*coros, return_exceptions=True)

    async def fetch_match_news(
        self,
        home: TeamIdentity,
        away: TeamIdentity,
        competition_code: str = "EPL",
        max_articles: int = 15,
        lookback_days: int = 7,
        force_refresh: bool = False,
    ) -> list[RawNewsArticle]:
        cache_key = f"news_v2:{home.team_id}:{away.team_id}:{datetime.now(timezone.utc).strftime('%Y%m%d')}"
        cached = self._cache_get(cache_key, force_refresh=force_refresh)
        if isinstance(cached, list) and cached:
            return [RawNewsArticle.model_validate(item) for item in cached]

        queries = [
            (f'"{home.display_en}" injury OR lineup OR press conference OR protest', TargetSide.HOME),
            (f'"{away.display_en}" injury OR lineup OR press conference OR protest', TargetSide.AWAY),
            (f'"{home.display_en}" "{away.display_en}" preview OR derby OR rotation', TargetSide.BOTH),
        ]

        coros: list[Any] = [
            self._fetch_espn_league_news(home, away, competition_code, force_refresh=force_refresh),
            self._scan_sports_rss(home, away, force_refresh=force_refresh),
        ]
        if self.settings.tavily_api_key.strip():
            for q, side in queries:
                coros.append(self._search_tavily(q, side, lookback_days))
        elif self.settings.serper_api_key.strip():
            for q, side in queries:
                coros.append(self._search_serper(q, side))
        else:
            # Zero-key Google News RSS queries (fast-fail, bounded by overall soft timeout)
            for q, side in queries:
                coros.append(self._search_google_news_rss(q, side))

        # Run all news legs in parallel with a soft deadline so one sluggish RSS/Google feed
        # never delays the whole prediction while keeping all fast ESPN + BBC results intact.
        task_objs = [asyncio.create_task(c) for c in coros]
        done, pending = await asyncio.wait(task_objs, timeout=NEWS_SOFT_TIMEOUT_SECONDS)
        for p in pending:
            p.cancel()
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)

        results: list[Any] = []
        for t in done:
            try:
                results.append(t.result())
            except Exception:
                continue

        cutoff = datetime.now(timezone.utc) - timedelta(days=lookback_days)
        seen_urls: set[str] = set()
        seen_titles: set[str] = set()
        merged: list[RawNewsArticle] = []

        for chunk in results:
            if not isinstance(chunk, list):
                continue
            for art in chunk:
                if art.published_at_utc < cutoff:
                    continue
                u = art.url.strip()
                t = art.title.strip().lower()
                if not u or u in seen_urls or t in seen_titles:
                    continue
                seen_urls.add(u)
                seen_titles.add(t)
                merged.append(art)

        # Rank Tier A > Tier B > Tier C, then most recent first
        tier_order = {SourceTier.A: 0, SourceTier.B: 1, SourceTier.C: 2}
        merged.sort(key=lambda a: (tier_order[a.source_tier], -a.published_at_utc.timestamp()))
        final_list = merged[:max_articles]

        if final_list:
            self._cache_set(cache_key, [a.model_dump(mode="json") for a in final_list], NEWS_TTL_SECONDS)
            return final_list
        stale = self._cache_get(cache_key, force_refresh=False, allow_stale=True)
        if isinstance(stale, list) and stale:
            return [RawNewsArticle.model_validate(item) for item in stale]
        return final_list

    async def _fetch_cached_espn_league_json(
        self,
        slug: str,
        force_refresh: bool = False,
    ) -> dict[str, Any] | None:
        cache_key = f"espn:league_news:{slug}"
        cached = self._cache_get(cache_key, force_refresh=force_refresh)
        if isinstance(cached, dict):
            return cached

        async def _fetch() -> dict[str, Any] | None:
            data = await self._get_json(
                f"https://site.api.espn.com/apis/site/v2/sports/soccer/{slug}/news",
                params={"limit": 30},
                timeout_override=4.0,
                retries_override=0,
            )
            if isinstance(data, dict):
                self._cache_set(cache_key, data, FEED_CACHE_TTL_SECONDS)
                return data
            return None

        return await self._singleflight(cache_key, _fetch)

    async def _fetch_espn_league_news(
        self,
        home: TeamIdentity,
        away: TeamIdentity,
        competition_code: str,
        force_refresh: bool = False,
    ) -> list[RawNewsArticle]:
        """Fast zero-key ESPN JSON news API matching both team category tags and headline/description."""
        slugs = []
        for code in (competition_code, home.league_code, away.league_code):
            s = ESPN_LEAGUE_SLUGS.get(code)
            if s and s not in slugs:
                slugs.append(s)
        if not slugs:
            slugs = ["eng.1"]

        responses = await asyncio.gather(
            *(self._fetch_cached_espn_league_json(s, force_refresh=force_refresh) for s in slugs[:2]),
            return_exceptions=True,
        )

        h_terms = [t.lower() for t in (home.display_en, home.clubelo_name) if t]
        a_terms = [t.lower() for t in (away.display_en, away.clubelo_name) if t]

        articles: list[RawNewsArticle] = []
        for data in responses:
            if not isinstance(data, dict):
                continue
            for item in data.get("articles", []):
                headline = str(item.get("headline", "")).strip()
                desc = str(item.get("description", "")).strip()
                link = str((item.get("links") or {}).get("web", {}).get("href") or "").strip()
                if not headline or not link:
                    continue
                cat_teams = " ".join(
                    str(c.get("description", ""))
                    for c in (item.get("categories") or [])
                    if c.get("type") == "team"
                ).lower()
                blob = f"{headline} {desc} {cat_teams}".lower()
                hit_h = any(t in blob for t in h_terms)
                hit_a = any(t in blob for t in a_terms)
                if not (hit_h or hit_a):
                    continue
                target = TargetSide.BOTH if (hit_h and hit_a) else (TargetSide.HOME if hit_h else TargetSide.AWAY)
                articles.append(
                    RawNewsArticle(
                        title=headline,
                        source_name="ESPN Football",
                        source_tier=SourceTier.B,
                        url=link,
                        published_at_utc=_parse_pub_date(item.get("published")),
                        snippet=desc[:350],
                        target_hint=target,
                    )
                )
        return articles

    async def _search_tavily(self, query: str, target: TargetSide, days: int) -> list[RawNewsArticle]:
        data = await self._post_json(
            "https://api.tavily.com/search",
            json_body={
                "api_key": self.settings.tavily_api_key.strip(),
                "query": query,
                "topic": "news",
                "days": days,
                "max_results": 6,
            },
            timeout_override=4.0,
        )
        articles: list[RawNewsArticle] = []
        for item in (data or {}).get("results", []):
            url = str(item.get("url", "")).strip()
            title = str(item.get("title", "")).strip()
            if not url or not title:
                continue
            source = urlparse(url).netloc.replace("www.", "")
            articles.append(
                RawNewsArticle(
                    title=title,
                    source_name=source,
                    source_tier=classify_source_tier(url, source),
                    url=url,
                    published_at_utc=_parse_pub_date(item.get("published_date")),
                    snippet=str(item.get("content", ""))[:400],
                    target_hint=target,
                )
            )
        return articles

    async def _search_serper(self, query: str, target: TargetSide) -> list[RawNewsArticle]:
        data = await self._post_json(
            "https://google.serper.dev/news",
            json_body={"q": query, "tbs": "qdr:w", "num": 6},
            headers={"X-API-KEY": self.settings.serper_api_key.strip()},
            timeout_override=4.0,
        )
        articles: list[RawNewsArticle] = []
        for item in (data or {}).get("news", []):
            url = str(item.get("link", "")).strip()
            title = str(item.get("title", "")).strip()
            if not url or not title:
                continue
            source = str(item.get("source") or urlparse(url).netloc)
            articles.append(
                RawNewsArticle(
                    title=title,
                    source_name=source,
                    source_tier=classify_source_tier(url, source),
                    url=url,
                    published_at_utc=_parse_pub_date(item.get("date")),
                    snippet=str(item.get("snippet", ""))[:400],
                    target_hint=target,
                )
            )
        return articles

    async def _search_google_news_rss(self, query: str, target: TargetSide) -> list[RawNewsArticle]:
        url = f"https://news.google.com/rss/search?q={quote_plus(query)}+when:7d&hl=en-GB&gl=GB&ceid=GB:en"
        xml = await self._get_text(url, timeout_override=3.0, retries_override=0)
        if not xml:
            return []
        parsed = feedparser.parse(xml)
        articles: list[RawNewsArticle] = []
        for entry in parsed.entries[:6]:
            link = str(entry.get("link", "")).strip()
            title = str(entry.get("title", "")).strip()
            if not link or not title:
                continue
            source_name = ""
            if hasattr(entry, "source") and isinstance(entry.source, dict):
                source_name = str(entry.source.get("title", ""))
            if not source_name and " - " in title:
                source_name = title.rsplit(" - ", 1)[-1].strip()
            articles.append(
                RawNewsArticle(
                    title=title,
                    source_name=source_name or "Google News",
                    source_tier=classify_source_tier(link, source_name),
                    url=link,
                    published_at_utc=_parse_pub_date(entry.get("published")),
                    snippet=str(entry.get("summary", ""))[:350],
                    target_hint=target,
                )
            )
        return articles

    async def _fetch_cached_rss_entries(
        self,
        feed_name: str,
        feed_url: str,
        force_refresh: bool = False,
    ) -> list[dict[str, str]]:
        cache_key = f"rss_feed_entries:{feed_name.lower().replace(' ', '_')}"
        cached = self._cache_get(cache_key, force_refresh=force_refresh)
        if isinstance(cached, list):
            return cached

        async def _fetch() -> list[dict[str, str]]:
            xml = await self._get_text(feed_url, timeout_override=3.0, retries_override=0)
            if not xml:
                return []
            parsed = feedparser.parse(xml)
            entries: list[dict[str, str]] = []
            for entry in parsed.entries[:40]:
                title = str(entry.get("title", "")).strip()
                link = str(entry.get("link", "")).strip()
                if not title or not link:
                    continue
                entries.append(
                    {
                        "title": title,
                        "summary": str(entry.get("summary", "")).strip()[:350],
                        "link": link,
                        "published": str(entry.get("published", "")),
                    }
                )
            if entries:
                self._cache_set(cache_key, entries, FEED_CACHE_TTL_SECONDS)
            return entries

        return await self._singleflight(cache_key, _fetch)

    async def _scan_sports_rss(
        self,
        home: TeamIdentity,
        away: TeamIdentity,
        force_refresh: bool = False,
    ) -> list[RawNewsArticle]:
        h_terms = [t.lower() for t in (home.display_en, home.clubelo_name) if t]
        a_terms = [t.lower() for t in (away.display_en, away.clubelo_name) if t]

        feed_lists = await asyncio.gather(
            *(
                self._fetch_cached_rss_entries(feed_name, feed_url, force_refresh=force_refresh)
                for feed_name, feed_url, _ in FREE_SPORTS_RSS_FEEDS
            ),
            return_exceptions=True,
        )

        articles: list[RawNewsArticle] = []
        for (feed_name, _, feed_tier), entries in zip(FREE_SPORTS_RSS_FEEDS, feed_lists):
            if not isinstance(entries, list):
                continue
            for entry in entries:
                title = entry.get("title", "")
                summary = entry.get("summary", "")
                blob = f"{title} {summary}".lower()
                hit_h = any(t in blob for t in h_terms)
                hit_a = any(t in blob for t in a_terms)
                if not (hit_h or hit_a):
                    continue
                target = TargetSide.BOTH if (hit_h and hit_a) else (TargetSide.HOME if hit_h else TargetSide.AWAY)
                link = entry.get("link", "")
                if not link:
                    continue
                articles.append(
                    RawNewsArticle(
                        title=title,
                        source_name=feed_name,
                        source_tier=feed_tier,
                        url=link,
                        published_at_utc=_parse_pub_date(entry.get("published")),
                        snippet=summary,
                        target_hint=target,
                    )
                )
        return articles
