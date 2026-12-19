"""Redis-backed sessions, fixed-window rate limits, and ACL-scoped semantic caching.

An in-memory fallback is permitted only in development and test environments.
"""

import hashlib
import json
import logging
import math
import time
from dataclasses import dataclass, field

from documind.config import get_settings

logger = logging.getLogger(__name__)


def _cosine(a: list[float], b: list[float]) -> float:
    if len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    norm = math.sqrt(sum(x * x for x in a) * sum(y * y for y in b))
    return dot / norm if norm else 0.0


def _acl_key(teams: list[str]) -> str:
    payload = json.dumps(sorted(set(teams)), separators=(",", ":"))
    return hashlib.sha256(payload.encode()).hexdigest()


@dataclass
class CacheHit:
    answer: str
    citations: list[dict]


class BaseCache:
    """Shared interface for Redis and the local fallback."""

    @property
    def settings(self):
        return get_settings()

    async def close(self):
        pass

    async def rate_limit_ok(self, user_id: str) -> bool:
        raise NotImplementedError

    async def get_history(self, thread_id: str) -> list[dict]:
        raise NotImplementedError

    async def append_history(self, thread_id: str, role: str, content: str, ttl: int = 86400):
        raise NotImplementedError

    async def semantic_get(self, embedding: list[float], teams: list[str]) -> CacheHit | None:
        raise NotImplementedError

    async def semantic_put(
        self, embedding: list[float], teams: list[str], answer: str, citations: list[dict]
    ) -> None:
        raise NotImplementedError


def _best_hit(entries: list[dict], embedding: list[float], threshold: float) -> CacheHit | None:
    best, similarity = None, 0.0
    for item in entries:
        if item["expires_at"] <= time.time():
            continue
        score = _cosine(embedding, item["embedding"])
        if score > similarity:
            best, similarity = item, score
    if best and similarity >= threshold:
        return CacheHit(answer=best["answer"], citations=best["citations"])
    return None


class RedisCache(BaseCache):
    def __init__(self, url: str | None = None):
        import redis.asyncio as aioredis

        self._redis = aioredis.from_url(url or self.settings.redis_url, decode_responses=True)

    async def ping(self) -> None:
        await self._redis.ping()

    async def close(self):
        await self._redis.aclose()

    async def rate_limit_ok(self, user_id: str) -> bool:
        key = f"documind:rl:{user_id}:{int(time.time()) // self.settings.rate_limit_window_seconds}"
        async with self._redis.pipeline(transaction=True) as pipeline:
            pipeline.incr(key)
            pipeline.expire(key, self.settings.rate_limit_window_seconds)
            count, _ = await pipeline.execute()
        return count <= self.settings.rate_limit_requests

    async def get_history(self, thread_id: str) -> list[dict]:
        raw = await self._redis.get(f"documind:session:{thread_id}")
        return json.loads(raw) if raw else []

    async def append_history(self, thread_id: str, role: str, content: str, ttl: int = 86400):
        history = await self.get_history(thread_id)
        history.append({"role": role, "content": content})
        await self._redis.set(f"documind:session:{thread_id}", json.dumps(history[-20:]), ex=ttl)

    async def semantic_get(self, embedding: list[float], teams: list[str]) -> CacheHit | None:
        if not self.settings.semantic_cache_enabled:
            return None
        entries = await self._redis.lrange(f"documind:scache:{_acl_key(teams)}", 0, 99)
        return _best_hit(
            [json.loads(entry) for entry in entries], embedding, self.settings.semantic_cache_threshold
        )

    async def semantic_put(
        self, embedding: list[float], teams: list[str], answer: str, citations: list[dict]
    ) -> None:
        if not self.settings.semantic_cache_enabled:
            return
        key = f"documind:scache:{_acl_key(teams)}"
        item = {
            "embedding": embedding,
            "answer": answer,
            "citations": citations,
            "expires_at": time.time() + self.settings.semantic_cache_ttl_seconds,
        }
        async with self._redis.pipeline(transaction=True) as pipeline:
            pipeline.lpush(key, json.dumps(item))
            pipeline.ltrim(key, 0, 99)
            pipeline.expire(key, self.settings.semantic_cache_ttl_seconds)
            await pipeline.execute()


@dataclass
class InMemoryCache(BaseCache):
    """Local fallback without persistence or cross-process coordination."""

    _rate: dict[str, tuple[int, int]] = field(default_factory=dict)
    _sessions: dict[str, tuple[float, list[dict]]] = field(default_factory=dict)
    _scache: dict[str, list[dict]] = field(default_factory=dict)

    async def rate_limit_ok(self, user_id: str) -> bool:
        window = int(time.time()) // self.settings.rate_limit_window_seconds
        previous, count = self._rate.get(user_id, (window, 0))
        count = count + 1 if previous == window else 1
        self._rate[user_id] = (window, count)
        return count <= self.settings.rate_limit_requests

    async def get_history(self, thread_id: str) -> list[dict]:
        expires, history = self._sessions.get(thread_id, (0, []))
        if expires <= time.time():
            self._sessions.pop(thread_id, None)
            return []
        return list(history)

    async def append_history(self, thread_id: str, role: str, content: str, ttl: int = 86400):
        history = await self.get_history(thread_id)
        history.append({"role": role, "content": content})
        self._sessions[thread_id] = (time.time() + ttl, history[-20:])

    async def semantic_get(self, embedding: list[float], teams: list[str]) -> CacheHit | None:
        if not self.settings.semantic_cache_enabled:
            return None
        return _best_hit(
            self._scache.get(_acl_key(teams), []), embedding, self.settings.semantic_cache_threshold
        )

    async def semantic_put(
        self, embedding: list[float], teams: list[str], answer: str, citations: list[dict]
    ) -> None:
        if not self.settings.semantic_cache_enabled:
            return
        entries = self._scache.setdefault(_acl_key(teams), [])
        entries.insert(
            0,
            {
                "embedding": embedding,
                "answer": answer,
                "citations": citations,
                "expires_at": time.time() + self.settings.semantic_cache_ttl_seconds,
            },
        )
        self._scache[_acl_key(teams)] = entries[:100]


_cache: BaseCache | None = None


async def get_cache() -> BaseCache:
    """Require Redis in production; permit local fallback elsewhere."""
    global _cache
    if _cache is not None:
        return _cache
    cache = RedisCache()
    try:
        await cache.ping()
    except Exception:
        await cache.close()
        if get_settings().environment == "production":
            raise
        logger.warning("Redis unavailable; using a process-local development cache")
        _cache = InMemoryCache()
    else:
        _cache = cache
    return _cache
