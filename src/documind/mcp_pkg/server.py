"""Local docs-search MCP server over stdio.

Team scopes must be supplied by a trusted host, not by model-generated arguments.
The server is an internal integration boundary, not an authentication service.
"""

import logging

from mcp.server.fastmcp import FastMCP
from pydantic import BaseModel, Field

from documind.data.db import Database
from documind.llm.client import GeminiClient
from documind.rag.models import SearchFilters
from documind.rag.retriever import Retriever

logger = logging.getLogger(__name__)
mcp = FastMCP("docs-search", instructions="Search internal technical documentation")
_state: dict = {}


async def _retriever() -> Retriever:
    if "retriever" not in _state:
        db = Database()
        await db.connect()
        _state["db"] = db
        _state["retriever"] = Retriever(db, GeminiClient())
    return _state["retriever"]


class SearchArgs(BaseModel):
    query: str = Field(min_length=1, max_length=4000, description="A technical documentation search query")
    top_k: int = Field(default=8, le=20, ge=1)
    filters: SearchFilters | None = None


@mcp.tool()
async def search_docs(query: str, top_k: int = 8, filters: dict | None = None) -> dict:
    """Return relevant excerpts; absent or empty team scopes return no content."""
    args = SearchArgs(query=query, top_k=top_k, filters=filters)
    if not args.filters or not args.filters.teams:
        return {"chunks": []}
    retriever = await _retriever()
    hits = await retriever.search(args.query, args.top_k, args.filters)
    return {
        "chunks": [
            {
                "chunk_id": hit.chunk_id,
                "doc_id": hit.doc_id,
                "title": hit.title,
                "section": hit.section,
                "text": hit.text,
                "score": hit.score,
                "updated_at": hit.updated_at.isoformat() if hit.updated_at else None,
            }
            for hit in hits
        ]
    }


@mcp.tool()
async def get_document(doc_id: str, teams: list[str]) -> dict:
    """Return a document only when its ACL overlaps the trusted caller's team scope."""
    if not teams:
        return {"error": "Document not found or access denied"}
    if "db" not in _state:
        await _retriever()
    row = await _state["db"].fetchrow(
        "SELECT doc_id, path, title, team, acl, updated_at FROM documents"
        " WHERE doc_id = $1 AND acl && $2::text[]",
        doc_id,
        teams,
    )
    if row is None:
        return {"error": "Document not found or access denied"}
    chunks = await _state["db"].fetch(
        "SELECT text FROM chunks WHERE doc_id = $1 AND acl && $2::text[] ORDER BY position", doc_id, teams
    )
    body = "\n".join(
        chunk["text"].split("\n\n", 1)[-1] if "\n\n" in chunk["text"] else chunk["text"] for chunk in chunks
    )
    return {
        "doc_id": row["doc_id"],
        "title": row["title"],
        "team": row["team"],
        "acl": list(row["acl"]),
        "updated_at": row["updated_at"].isoformat(),
        "content": body,
    }


@mcp.resource("doc://{team}/{doc_id}")
async def read_doc(team: str, doc_id: str) -> str:
    """Read Markdown within a team scope supplied by the trusted local host."""
    result = await get_document(doc_id, teams=[team])
    return result.get("content") or result.get("error", "")


def main() -> None:
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
