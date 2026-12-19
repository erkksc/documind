from datetime import UTC, datetime
from unittest.mock import AsyncMock

from documind.rag.models import SearchFilters
from documind.rag.retriever import RerankScore, Retriever


def make_rows():
    return [
        {
            "chunk_id": str(index),
            "doc_id": "document.md",
            "title": "Document",
            "section": "Section",
            "text": f"Excerpt {index}",
            "acl": ["platform"],
            "updated_at": datetime.now(UTC),
            "score": 0.01,
        }
        for index in range(2)
    ]


async def test_retrieval_propagates_acl_and_uses_english_search():
    db, llm = AsyncMock(), AsyncMock()
    db.fetch.return_value = make_rows()
    llm.embed_one.return_value = [1.0, 0.0]
    llm.generate_structured.return_value = RerankScore(scores=[1.0, 9.0])
    hits = await Retriever(db, llm).search("query", top_k=1, filters=SearchFilters(teams=["platform"]))
    assert hits[0].chunk_id == "1"
    sql, _, teams, *_ = db.fetch.call_args.args
    assert teams == ["platform"]
    assert sql.count("acl && $2::text[]") == 2
    assert "plainto_tsquery('english'" in sql


async def test_invalid_reranker_scores_preserve_rrf():
    db, llm = AsyncMock(), AsyncMock()
    db.fetch.return_value = make_rows()
    llm.embed_one.return_value = [1.0, 0.0]
    llm.generate_structured.return_value = RerankScore(scores=[10.0])
    hits = await Retriever(db, llm).search("query", top_k=1)
    assert hits[0].chunk_id == "0"
