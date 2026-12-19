from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from pydantic import BaseModel

from documind.config import get_settings
from documind.llm.client import GeminiClient, LLMError


class Result(BaseModel):
    value: str


def client_with_models(monkeypatch):
    client = GeminiClient(api_key="", settings=get_settings())
    models = SimpleNamespace(generate_content=AsyncMock(), embed_content=AsyncMock())
    monkeypatch.setattr(
        client, "_client", SimpleNamespace(aio=SimpleNamespace(models=models, aclose=AsyncMock()))
    )
    return client, models


async def test_generation_and_structured_output(monkeypatch):
    client, models = client_with_models(monkeypatch)
    models.generate_content.return_value = SimpleNamespace(text='{"value":"answer"}')
    assert await client.generate_text("question") == '{"value":"answer"}'
    assert (await client.generate_structured("question", Result)).value == "answer"
    await client.close()


async def test_embeddings_use_document_task_and_dimension(monkeypatch):
    client, models = client_with_models(monkeypatch)
    models.embed_content.return_value = SimpleNamespace(embeddings=[SimpleNamespace(values=[1.0, 0.0])])
    assert await client.embed_one("document", "RETRIEVAL_DOCUMENT") == [1.0, 0.0]
    config = models.embed_content.call_args.kwargs["config"]
    assert config.task_type == "RETRIEVAL_DOCUMENT"
    assert config.output_dimensionality == 768


async def test_timeout_is_wrapped_and_bounded(monkeypatch):
    client, _ = client_with_models(monkeypatch)
    request = AsyncMock(side_effect=TimeoutError)
    monkeypatch.setattr("documind.llm.client.asyncio.sleep", AsyncMock())
    with pytest.raises(LLMError):
        await client._call_with_retry(request, timeout=0.01, retries=2)
    assert request.call_count == 2


async def test_nonretryable_provider_error_is_wrapped(monkeypatch):
    client, _ = client_with_models(monkeypatch)
    request = AsyncMock(side_effect=ValueError("provider failure"))
    with pytest.raises(LLMError):
        await client._call_with_retry(request, timeout=1)
    assert request.call_count == 1


async def test_missing_key_fails_without_network():
    with pytest.raises(LLMError, match="not configured"):
        await GeminiClient().generate_text("question")


async def test_explicit_fallback_helper(monkeypatch):
    client, _ = client_with_models(monkeypatch)
    generate = AsyncMock(side_effect=[LLMError("unavailable"), Result(value="fallback")])
    monkeypatch.setattr(client, "generate_structured", generate)
    assert (await client.generate_with_fallback("question", Result)).value == "fallback"
    assert generate.call_count == 2
