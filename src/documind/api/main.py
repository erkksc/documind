"""Documind API: authentication, rate limiting, guarded retrieval, and cited answers."""

import hashlib
import json
import logging
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

import uvicorn
from fastapi import Depends, FastAPI, HTTPException
from fastapi.responses import FileResponse
from langgraph.errors import GraphRecursionError
from sse_starlette.sse import EventSourceResponse

from documind.api.auth import current_user, issue_dev_token
from documind.api.schemas import ChatRequest, ChatResponse, Citation, FeedbackRequest
from documind.config import get_settings
from documind.data.cache import get_cache
from documind.data.db import get_db
from documind.guardrails.input_guard import Action, InputGuard
from documind.guardrails.output_guard import OutputGuard
from documind.llm.client import GeminiClient, LLMError
from documind.mcp_pkg.client import DocsSearchClient, MCPClientError
from documind.orchestrator.graph import build_graph
from documind.orchestrator.nodes import NodeDeps
from documind.orchestrator.state import UserCtx

logging.basicConfig(level=get_settings().log_level)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.llm = GeminiClient()
    app.state.input_guard = InputGuard(app.state.llm)
    app.state.output_guard = OutputGuard()
    db = await get_db()
    cache = await get_cache()
    try:
        yield
    finally:
        await app.state.llm.close()
        await cache.close()
        await db.close()


app = FastAPI(title="Documind", version="0.1.0", lifespan=lifespan)


@app.get("/health")
async def health():
    return {"status": "ok"}


_WEB_DIR = Path(__file__).parent.parent / "web"


@app.get("/", include_in_schema=False)
async def web_ui():
    return FileResponse(_WEB_DIR / "index.html")


@app.post("/dev-token")
async def dev_token(user_id: str = "dev", teams: str = "general"):
    """Issue a token only when ENVIRONMENT=development."""
    return {"token": issue_dev_token(user_id, teams.split(","))}


def _session_scope(user: UserCtx, thread_id: str) -> str:
    identity = json.dumps([user["user_id"], sorted(set(user["teams"])), thread_id])
    return hashlib.sha256(identity.encode()).hexdigest()


async def run_agent(message: str, user: UserCtx, thread_id: str | None) -> ChatResponse:
    """Execute one guarded request with identity-scoped conversation storage."""
    settings = get_settings()
    trace_id = str(uuid.uuid4())
    llm: GeminiClient = app.state.llm
    cache = await get_cache()
    verdict = await app.state.input_guard.check(message)
    if verdict.action == Action.BLOCK:
        return ChatResponse(
            answer="I cannot process that request.", status="refused", trace_id=trace_id, thread_id=thread_id
        )
    question = verdict.sanitized_text
    q_embedding = None
    if settings.semantic_cache_enabled:
        q_embedding = await llm.embed_one(question, task_type="RETRIEVAL_QUERY")
        hit = await cache.semantic_get(q_embedding, user["teams"])
        if hit:
            return ChatResponse(
                answer=hit.answer,
                status="ok",
                citations=[Citation(**c) for c in hit.citations],
                warnings=["cached"],
                trace_id=trace_id,
                thread_id=thread_id,
            )
    initial = {"user": user, "question": question, "iterations": 0, "steps": 0, "warnings": []}
    try:
        async with DocsSearchClient() as mcp:
            deps = NodeDeps(llm=llm, mcp=mcp, output_guard=app.state.output_guard, settings=settings)
            final = await build_graph(deps).ainvoke(initial, config={"recursion_limit": settings.max_steps})
    except GraphRecursionError:
        return ChatResponse(
            answer="The request exceeded its execution limit. Please narrow your question.",
            status="no_answer",
            trace_id=trace_id,
            thread_id=thread_id,
        )
    response = ChatResponse(
        answer=final.get("answer") or "An internal error occurred.",
        status=final.get("status", "error"),
        citations=[Citation(**c) for c in final.get("citations", [])],
        warnings=final.get("warnings", []),
        trace_id=trace_id,
        thread_id=thread_id,
    )
    if response.status == "ok" and q_embedding is not None and not response.warnings:
        await cache.semantic_put(
            q_embedding, user["teams"], response.answer, [c.model_dump() for c in response.citations]
        )
    if thread_id:
        scope = _session_scope(user, thread_id)
        await cache.append_history(scope, "user", question)
        await cache.append_history(scope, "assistant", response.answer)
    return response


@app.post("/chat", response_model=ChatResponse)
async def chat(req: ChatRequest, user: UserCtx = Depends(current_user)):  # noqa: B008
    cache = await get_cache()
    if not await cache.rate_limit_ok(user["user_id"]):
        raise HTTPException(429, "Rate limit exceeded")
    try:
        return await run_agent(req.message, user, req.thread_id)
    except (LLMError, MCPClientError, TimeoutError) as exc:
        logger.exception("Chat dependency failed")
        raise HTTPException(503, "A required service is temporarily unavailable") from exc


@app.post("/chat/stream")
async def chat_stream(req: ChatRequest, user: UserCtx = Depends(current_user)):  # noqa: B008
    """Send the completed response as one SSE event, not a token stream."""
    cache = await get_cache()
    if not await cache.rate_limit_ok(user["user_id"]):
        raise HTTPException(429, "Rate limit exceeded")

    async def events():
        try:
            response = await run_agent(req.message, user, req.thread_id)
            yield {"event": "answer", "data": response.model_dump_json()}
        except Exception:
            logger.exception("Streaming request failed")
            yield {"event": "error", "data": json.dumps({"error": "The request could not be completed"})}

    return EventSourceResponse(events())


@app.post("/feedback")
async def feedback(req: FeedbackRequest, user: UserCtx = Depends(current_user)):  # noqa: B008
    db = await get_db()
    await db.execute(
        "INSERT INTO feedback (trace_id, user_id, rating, comment) VALUES ($1,$2,$3,$4)",
        req.trace_id,
        user["user_id"],
        req.rating,
        req.comment,
    )
    return {"status": "ok"}


def main() -> None:
    uvicorn.run("documind.api.main:app", host="0.0.0.0", port=8000)


if __name__ == "__main__":
    main()
