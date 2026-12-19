from unittest.mock import AsyncMock

import pytest

from documind.config import get_settings
from documind.data import cache as module
from documind.data.cache import InMemoryCache, _acl_key, _cosine


def test_acl_key_is_canonical_and_unambiguous():
    assert _acl_key(["eng", "platform", "eng"]) == _acl_key(["platform", "eng"])
    assert _acl_key(["a|b", "c"]) != _acl_key(["a", "b|c"])


def test_cosine_rejects_dimension_mismatch():
    assert _cosine([1, 0], [1, 0]) == 1.0
    assert _cosine([1], [1, 0]) == 0.0
    assert _cosine([0], [1]) == 0.0


async def test_rate_limit_keeps_rejecting_after_limit(monkeypatch):
    monkeypatch.setattr(get_settings(), "rate_limit_requests", 2)
    cache = InMemoryCache()
    assert await cache.rate_limit_ok("user")
    assert await cache.rate_limit_ok("user")
    for _ in range(10):
        assert not await cache.rate_limit_ok("user")


async def test_semantic_cache_is_acl_scoped_and_expires(monkeypatch):
    clock = [100.0]
    monkeypatch.setattr(module.time, "time", lambda: clock[0])
    monkeypatch.setattr(get_settings(), "semantic_cache_enabled", True)
    monkeypatch.setattr(get_settings(), "semantic_cache_ttl_seconds", 10)
    cache = InMemoryCache()
    await cache.semantic_put([1, 0], ["platform"], "answer", [])
    assert (await cache.semantic_get([1, 0], ["platform"])).answer == "answer"
    assert await cache.semantic_get([1, 0], ["legal"]) is None
    clock[0] += 11
    assert await cache.semantic_get([1, 0], ["platform"]) is None


async def test_history_expires(monkeypatch):
    clock = [100.0]
    monkeypatch.setattr(module.time, "time", lambda: clock[0])
    cache = InMemoryCache()
    await cache.append_history("thread", "user", "question", ttl=1)
    assert (await cache.get_history("thread"))[0]["content"] == "question"
    clock[0] += 2
    assert await cache.get_history("thread") == []


async def test_production_redis_failure_does_not_fall_back(monkeypatch):
    monkeypatch.setattr(module, "_cache", None)
    monkeypatch.setattr(get_settings(), "environment", "production")
    monkeypatch.setattr(module.RedisCache, "ping", AsyncMock(side_effect=ConnectionError))
    monkeypatch.setattr(module.RedisCache, "close", AsyncMock())
    with pytest.raises(ConnectionError):
        await module.get_cache()


async def test_development_redis_failure_uses_memory(monkeypatch):
    monkeypatch.setattr(module, "_cache", None)
    monkeypatch.setattr(module.RedisCache, "ping", AsyncMock(side_effect=ConnectionError))
    monkeypatch.setattr(module.RedisCache, "close", AsyncMock())
    assert isinstance(await module.get_cache(), InMemoryCache)
