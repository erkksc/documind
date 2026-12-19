"""MCP argument contracts and access-control propagation with fake storage."""

from datetime import UTC, datetime
from unittest.mock import AsyncMock

import pytest
from pydantic import ValidationError

from documind.mcp_pkg import server
from documind.mcp_pkg.server import SearchArgs


def test_valid_search_args():
    args = SearchArgs(query="payments rollback", top_k=5, filters={"teams": ["platform"]})
    assert args.filters.teams == ["platform"]


@pytest.mark.parametrize("top_k", [0, 21, 100])
def test_top_k_is_bounded(top_k):
    with pytest.raises(ValidationError):
        SearchArgs(query="query", top_k=top_k)


def test_optional_filters():
    args = SearchArgs(query="query")
    assert args.filters is None and args.top_k == 8


async def test_search_without_teams_does_not_touch_storage(monkeypatch):
    retriever = AsyncMock()
    monkeypatch.setattr(server, "_retriever", retriever)
    assert await server.search_docs("query") == {"chunks": []}
    retriever.assert_not_called()


async def test_get_document_applies_acl_to_metadata_and_chunks(monkeypatch):
    db = AsyncMock()
    db.fetchrow.return_value = {
        "doc_id": "document.md",
        "title": "Document",
        "team": "platform",
        "acl": ["platform"],
        "updated_at": datetime.now(UTC),
    }
    db.fetch.return_value = [{"text": "Document\n\nAuthorized content"}]
    monkeypatch.setattr(server, "_state", {"db": db})
    result = await server.get_document("document.md", ["platform"])
    assert result["content"] == "Authorized content"
    assert "acl && $2" in db.fetchrow.call_args.args[0]
    assert "acl && $2" in db.fetch.call_args.args[0]
    assert db.fetch.call_args.args[-1] == ["platform"]


async def test_get_document_denies_without_fetching_chunks(monkeypatch):
    db = AsyncMock()
    db.fetchrow.return_value = None
    monkeypatch.setattr(server, "_state", {"db": db})
    assert "error" in await server.get_document("private.md", ["legal"])
    db.fetch.assert_not_called()
    db.reset_mock()
    assert "error" in await server.get_document("private.md", [])
    db.fetchrow.assert_not_called()
