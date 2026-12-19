import asyncio
import json
import os
import uuid
from pathlib import Path
from unittest.mock import AsyncMock

import pytest

from documind.config import get_settings
from documind.data.cache import RedisCache
from documind.data.db import Database
from documind.mcp_pkg import server
from documind.rag.models import SearchFilters
from documind.rag.retriever import Retriever

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(
        os.environ.get("DOCUMIND_INTEGRATION") != "1", reason="Requires dedicated integration services"
    ),
]


async def test_real_hybrid_search_and_document_reads_enforce_acl(monkeypatch):
    db = Database(os.environ["TEST_DATABASE_URL"])
    await db.connect()
    document_id = f"integration-{uuid.uuid4()}.md"
    embedding = [1.0] + [0.0] * 767
    try:
        schema = await asyncio.to_thread(Path("scripts/init.sql").read_text, encoding="utf-8")
        await db.execute(schema)
        await db.execute(
            "INSERT INTO documents (doc_id, path, title, team, acl, content_hash) VALUES ($1,$1,$1,$2,$3,$4)",
            document_id,
            "platform",
            ["platform"],
            "integration-hash",
        )
        await db.execute(
            "INSERT INTO chunks (chunk_id,doc_id,position,text,embedding,acl) "
            "VALUES ($1,$2,0,$3,$4::vector,$5)",
            document_id + "#c0",
            document_id,
            "Payments rollback procedure",
            json.dumps(embedding),
            ["platform"],
        )
        llm = AsyncMock()
        llm.embed_one.return_value = embedding
        retriever = Retriever(db, llm, rerank=False)
        allowed = await retriever.search("rollback", filters=SearchFilters(teams=["platform"]))
        assert document_id in [hit.doc_id for hit in allowed]
        assert not await retriever.search("rollback", filters=SearchFilters(teams=["legal"]))
        assert not await retriever.search("rollback", filters=SearchFilters(teams=[]))
        monkeypatch.setattr(server, "_state", {"db": db})
        assert "content" in await server.get_document(document_id, ["platform"])
        assert "error" in await server.get_document(document_id, ["legal"])
    finally:
        await db.execute("DELETE FROM documents WHERE doc_id=$1", document_id)
        await db.close()


async def test_real_redis_cache_and_rate_limits(monkeypatch):
    monkeypatch.setattr(get_settings(), "rate_limit_requests", 2)
    monkeypatch.setattr(get_settings(), "semantic_cache_enabled", True)
    cache = RedisCache(os.environ["TEST_REDIS_URL"])
    scope = f"integration-{uuid.uuid4()}"
    try:
        await cache.ping()
        await cache.append_history(scope, "user", "question", ttl=5)
        assert (await cache.get_history(scope))[0]["content"] == "question"
        assert await cache.rate_limit_ok(scope)
        assert await cache.rate_limit_ok(scope)
        assert not await cache.rate_limit_ok(scope)
        await cache.semantic_put([1, 0], [scope], "scoped answer", [])
        assert (await cache.semantic_get([1, 0], [scope])).answer == "scoped answer"
        assert await cache.semantic_get([1, 0], [scope + "-other"]) is None
    finally:
        await cache.close()
