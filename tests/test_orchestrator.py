from unittest.mock import AsyncMock

import pytest

from documind.config import get_settings
from documind.guardrails.output_guard import OutputGuard
from documind.orchestrator.graph import build_graph
from documind.orchestrator.nodes import IntentOut, NodeDeps, RewriteOut, VerifyOut


@pytest.mark.parametrize("intent,status", [("ambiguous", "clarify"), ("out_of_domain", "refused")])
async def test_terminal_routes_do_not_retrieve(intent, status):
    llm, mcp = AsyncMock(), AsyncMock()
    llm.generate_structured.return_value = IntentOut(intent=intent)
    graph = build_graph(NodeDeps(llm, mcp, OutputGuard(), get_settings()))
    final = await graph.ainvoke({"question": "question", "user": {"user_id": "user", "teams": []}})
    assert final["status"] == status
    mcp.call_tool.assert_not_called()


async def test_empty_retrieval_abstains_without_synthesis():
    llm, mcp = AsyncMock(), AsyncMock()
    llm.generate_structured.side_effect = [IntentOut(intent="question"), RewriteOut(query="search")]
    mcp.call_tool.return_value = {"chunks": []}
    graph = build_graph(NodeDeps(llm, mcp, OutputGuard(), get_settings()))
    final = await graph.ainvoke({"question": "question", "user": {"user_id": "user", "teams": []}})
    assert final["status"] == "no_answer"
    llm.generate_text.assert_not_called()


@pytest.mark.parametrize("grounded", [True, False])
async def test_evidence_verification_and_bounded_retry(grounded):
    llm, mcp = AsyncMock(), AsyncMock()
    llm.generate_text.return_value = "The answer [1]."
    sequence = [IntentOut(intent="question"), RewriteOut(query="search"), VerifyOut(grounded=grounded)]
    if not grounded:
        sequence += [RewriteOut(query="improved search"), VerifyOut(grounded=False)]
    llm.generate_structured.side_effect = sequence
    mcp.call_tool.return_value = {
        "chunks": [{"chunk_id": "c", "doc_id": "doc.md", "text": "evidence", "title": "Document"}]
    }
    graph = build_graph(NodeDeps(llm, mcp, OutputGuard(), get_settings()))
    final = await graph.ainvoke(
        {"question": "question", "user": {"user_id": "user", "teams": ["platform"]}},
        config={"recursion_limit": 12},
    )
    assert final["status"] == ("ok" if grounded else "no_answer")
    assert mcp.call_tool.call_count == (1 if grounded else 2)
    assert mcp.call_tool.call_args.args[1]["filters"]["teams"] == ["platform"]
    if grounded:
        assert final["citations"][0]["doc_id"] == "doc.md"
