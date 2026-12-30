"""Base async HTTP adapter with shared keep-alive pool, single-flight dedup, and SQLite TTL cache."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from typing import Any, TypeVar

import httpx

from football_predictor.domain.config_loader import AppSettings
from football_predictor.storage.sqlite_repo import SQLiteRepository

T = TypeVar("T")

DEFAULT_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
    ),
    "Accept": "application/json, text/csv, application/xml, text/xml, */*",
    "Accept-Language": "en-US,en;q=0.9",
}


class SharedHttpPool:
    """Loop-aware persistent httpx.AsyncClient pool with single-flight in-flight deduplication."""

    def __init__(self, max_connections: int = 24, max_keepalive: int = 16) -> None:
        self._max_connections = max_connections
        self._max_keepalive = max_keepalive
        self._client: httpx.AsyncClient | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._inflight: dict[str, tuple[asyncio.AbstractEventLoop, asyncio.Task[Any]]] = {}

    def get_client(self) -> httpx.AsyncClient:
        loop = asyncio.get_running_loop()
        if self._client is None or self._client.is_closed or self._loop is not loop:
            self._client = httpx.AsyncClient(
                follow_redirects=True,
                limits=httpx.Limits(
                    max_connections=self._max_connections,
                    max_keepalive_connections=self._max_keepalive,
                    keepalive_expiry=60.0,
                ),
                timeout=httpx.Timeout(10.0, connect=4.0),
            )
            self._loop = loop
        return self._client

    async def singleflight(self, key: str, coro_factory: Callable[[], Awaitable[T]]) -> T:
        """Coalesce concurrent identical fetches into a single in-flight coroutine."""
        loop = asyncio.get_running_loop()
        entry = self._inflight.get(key)
        if entry is not None and entry[0] is loop and not entry[1].done():
            return await asyncio.shield(entry[1])

        task: asyncio.Task[T] = loop.create_task(coro_factory())
        self._inflight[key] = (loop, task)

        def _cleanup(_t: asyncio.Task[Any]) -> None:
            cur = self._inflight.get(key)
            if cur is not None and cur[1] is task:
                self._inflight.pop(key, None)

        task.add_done_callback(_cleanup)
        return await asyncio.shield(task)

    async def aclose(self) -> None:
        if self._client is not None and not self._client.is_closed:
            await self._client.aclose()
        self._client = None
        self._loop = None


class BaseAdapter:
    """Shared async HTTP + SQLite TTL caching helper with keep-alive pooling & fast-fail controls."""

    def __init__(
        self,
        repo: SQLiteRepository | None = None,
        settings: AppSettings | None = None,
        timeout: float = 8.0,
        client: httpx.AsyncClient | None = None,
        max_retries: int = 1,
        pool: SharedHttpPool | None = None,
    ) -> None:
        self.repo = repo
        self.settings = settings or AppSettings()
        self.timeout = timeout
        self._external_client = client
        self.max_retries = max_retries
        self._pool = pool if pool is not None else SharedHttpPool()

    def _get_client(self) -> httpx.AsyncClient:
        if self._external_client is not None:
            return self._external_client
        return self._pool.get_client()

    async def _singleflight(self, key: str, coro_factory: Callable[[], Awaitable[T]]) -> T:
        return await self._pool.singleflight(key, coro_factory)

    def _resolve_attempts(self, retries_override: int | None) -> int:
        if retries_override is not None:
            return 1 + max(0, retries_override)
        return 1 + (0 if self._external_client is not None else self.max_retries)

    async def _get_text(
        self,
        url: str,
        params: dict[str, Any] | None = None,
        headers: dict[str, str] | None = None,
        timeout_override: float | None = None,
        retries_override: int | None = None,
    ) -> str | None:
        merged_headers = {**DEFAULT_HEADERS, **(headers or {})}
        to = timeout_override if timeout_override is not None else self.timeout
        attempts = self._resolve_attempts(retries_override)
        client = self._get_client()
        for attempt in range(attempts):
            try:
                resp = await client.get(url, params=params, headers=merged_headers, timeout=to)
                if resp.status_code == 200:
                    return resp.text
                if resp.status_code in (400, 401, 403, 404):
                    return None
            except Exception:
                pass
            if attempt + 1 < attempts:
                await asyncio.sleep(0.2 * (attempt + 1))
        return None

    async def _get_json(
        self,
        url: str,
        params: dict[str, Any] | None = None,
        headers: dict[str, str] | None = None,
        timeout_override: float | None = None,
        retries_override: int | None = None,
    ) -> Any | None:
        merged_headers = {**DEFAULT_HEADERS, **(headers or {})}
        to = timeout_override if timeout_override is not None else self.timeout
        attempts = self._resolve_attempts(retries_override)
        client = self._get_client()
        for attempt in range(attempts):
            try:
                resp = await client.get(url, params=params, headers=merged_headers, timeout=to)
                if resp.status_code == 200:
                    return resp.json()
                if resp.status_code in (400, 401, 403, 404):
                    return None
            except Exception:
                pass
            if attempt + 1 < attempts:
                await asyncio.sleep(0.2 * (attempt + 1))
        return None

    async def _get_json_many(
        self,
        requests: list[tuple[str, dict[str, Any] | None]],
        headers: dict[str, str] | None = None,
        timeout_override: float | None = None,
        retries_override: int = 0,
        concurrency: int = 8,
    ) -> list[Any | None]:
        """Fetch multiple JSON endpoints concurrently over the shared pooled AsyncClient."""
        if not requests:
            return []
        merged_headers = {**DEFAULT_HEADERS, **(headers or {})}
        to = timeout_override if timeout_override is not None else self.timeout
        attempts = 1 + max(0, retries_override)
        sem = asyncio.Semaphore(max(1, concurrency))
        client = self._get_client()

        async def _one(url: str, params: dict[str, Any] | None) -> Any | None:
            async with sem:
                for attempt in range(attempts):
                    try:
                        resp = await client.get(url, params=params, headers=merged_headers, timeout=to)
                        if resp.status_code == 200:
                            return resp.json()
                        if resp.status_code in (400, 401, 403, 404):
                            return None
                    except Exception:
                        pass
                    if attempt + 1 < attempts:
                        await asyncio.sleep(0.2)
                return None

        return list(await asyncio.gather(*(_one(u, p) for u, p in requests)))

    async def _get_text_many(
        self,
        requests: list[tuple[str, dict[str, Any] | None]],
        headers: dict[str, str] | None = None,
        timeout_override: float | None = None,
        retries_override: int = 0,
        concurrency: int = 6,
    ) -> list[str | None]:
        """Fetch multiple text/XML endpoints concurrently over the shared pooled AsyncClient."""
        if not requests:
            return []
        merged_headers = {**DEFAULT_HEADERS, **(headers or {})}
        to = timeout_override if timeout_override is not None else self.timeout
        attempts = 1 + max(0, retries_override)
        sem = asyncio.Semaphore(max(1, concurrency))
        client = self._get_client()

        async def _one(url: str, params: dict[str, Any] | None) -> str | None:
            async with sem:
                for attempt in range(attempts):
                    try:
                        resp = await client.get(url, params=params, headers=merged_headers, timeout=to)
                        if resp.status_code == 200:
                            return resp.text
                        if resp.status_code in (400, 401, 403, 404):
                            return None
                    except Exception:
                        pass
                    if attempt + 1 < attempts:
                        await asyncio.sleep(0.2)
                return None

        return list(await asyncio.gather(*(_one(u, p) for u, p in requests)))

    async def _post_json(
        self,
        url: str,
        json_body: dict[str, Any],
        headers: dict[str, str] | None = None,
        timeout_override: float | None = None,
    ) -> Any | None:
        merged_headers = {**DEFAULT_HEADERS, "Content-Type": "application/json", **(headers or {})}
        to = timeout_override if timeout_override is not None else self.timeout
        client = self._get_client()
        try:
            resp = await client.post(url, json=json_body, headers=merged_headers, timeout=to)
            if resp.status_code == 200:
                return resp.json()
            return None
        except Exception:
            return None

    def _cache_get(self, key: str, force_refresh: bool = False, allow_stale: bool = False) -> Any | None:
        if (force_refresh and not allow_stale) or self.repo is None:
            return None
        return self.repo.cache_get(key, allow_stale=allow_stale)

    def _cache_set(self, key: str, payload: Any, ttl_seconds: int) -> None:
        if self.repo is not None:
            self.repo.cache_set(key, payload, ttl_seconds)
