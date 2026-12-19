from unittest.mock import AsyncMock

import httpx
import pytest
from pydantic import ValidationError

from documind.api import main
from documind.api.auth import issue_dev_token
from documind.api.schemas import FeedbackRequest
from documind.config import Settings, get_settings
from documind.guardrails.input_guard import Action, InputVerdict


async def test_health_ui_and_authentication():
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=main.app), base_url="http://test"
    ) as client:
        assert (await client.get("/health")).json() == {"status": "ok"}
        page = await client.get("/")
        assert "Documind" in page.text and 'lang="en"' in page.text
        assert (await client.post("/chat", json={"message": "question"})).status_code in (401, 403)


async def test_production_dev_endpoint_is_disabled(monkeypatch):
    monkeypatch.setattr(get_settings(), "environment", "production")
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=main.app), base_url="http://test"
    ) as client:
        assert (await client.post("/dev-token")).status_code == 404


async def test_rate_limit_is_enforced(monkeypatch):
    cache = AsyncMock()
    cache.rate_limit_ok.return_value = False
    monkeypatch.setattr(main, "get_cache", AsyncMock(return_value=cache))
    token = issue_dev_token("user", ["platform"])
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=main.app), base_url="http://test"
    ) as client:
        response = await client.post(
            "/chat", json={"message": "question"}, headers={"Authorization": f"Bearer {token}"}
        )
        assert response.status_code == 429


async def test_input_refusal_does_not_call_embeddings(monkeypatch):
    llm, guard = AsyncMock(), AsyncMock()
    guard.check.return_value = InputVerdict(action=Action.BLOCK, sanitized_text="attack")
    monkeypatch.setattr(main.app.state, "llm", llm, raising=False)
    monkeypatch.setattr(main.app.state, "input_guard", guard, raising=False)
    monkeypatch.setattr(main, "get_cache", AsyncMock())
    response = await main.run_agent("attack", {"user_id": "user", "teams": []}, None)
    assert response.status == "refused"
    llm.embed_one.assert_not_called()


def test_session_keys_include_identity_and_permissions():
    scope = main._session_scope({"user_id": "a", "teams": ["platform"]}, "thread")
    assert scope != main._session_scope({"user_id": "b", "teams": ["platform"]}, "thread")
    assert scope != main._session_scope({"user_id": "a", "teams": ["legal"]}, "thread")


def test_feedback_rejects_neutral_rating():
    with pytest.raises(ValidationError):
        FeedbackRequest(trace_id="id", rating=0)


def test_production_requires_a_strong_secret():
    with pytest.raises(ValidationError):
        Settings(_env_file=None, environment="production", jwt_secret="short")
