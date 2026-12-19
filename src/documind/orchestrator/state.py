"""Typed state shared by the LangGraph workflow."""

from typing import Literal, TypedDict

from documind.rag.models import ChunkHit


class UserCtx(TypedDict):
    user_id: str
    teams: list[str]


class AgentState(TypedDict, total=False):
    user: UserCtx
    question: str  # Sanitized question
    intent: Literal["question", "summarize", "compare", "ambiguous", "out_of_domain"]
    query: str  # Rewritten retrieval query
    chunks: list[ChunkHit]
    answer: str | None
    citations: list[dict]
    iterations: int  # Retrieval verification cycles
    grounded: bool
    missing: str
    steps: int  # Total executed nodes
    warnings: list[str]
    status: Literal["ok", "refused", "clarify", "no_answer", "error"]
