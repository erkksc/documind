"""Gemini generation, structured output, embeddings, retries, and optional model fallback."""

import asyncio
import logging
from typing import TypeVar

from google import genai
from google.genai import types
from pydantic import BaseModel

from documind.config import get_settings

logger = logging.getLogger(__name__)
T = TypeVar("T", bound=BaseModel)
_RETRYABLE = (429, 500, 502, 503, 504)


class LLMError(Exception):
    pass


class GeminiClient:
    def __init__(self, api_key: str | None = None, settings=None):
        self.settings = settings or get_settings()
        api_key = api_key or self.settings.google_api_key
        self._client = genai.Client(api_key=api_key) if api_key else None

    def _require_client(self):
        if self._client is None:
            raise LLMError("GOOGLE_API_KEY is not configured")
        return self._client

    async def _call_with_retry(self, coro_factory, timeout: float, retries: int = 3):  # noqa: ASYNC109
        """Retry transient failures with exponential backoff and a per-attempt timeout."""
        last_error: Exception | None = None
        for attempt in range(retries):
            try:
                return await asyncio.wait_for(coro_factory(), timeout=timeout)
            except TimeoutError as exc:
                last_error = exc
            except Exception as exc:
                status = getattr(exc, "code", None) or getattr(exc, "status_code", None)
                if status not in _RETRYABLE:
                    raise LLMError("The model request failed") from exc
                last_error = exc
            if attempt + 1 < retries:
                await asyncio.sleep(2**attempt + 0.1 * attempt)
        raise LLMError("The model request exhausted its retries") from last_error

    async def generate_text(
        self,
        prompt: str,
        *,
        model: str | None = None,
        temperature: float = 0.2,
        system: str | None = None,
        timeout: float | None = None,  # noqa: ASYNC109
    ) -> str:
        client = self._require_client()
        model = model or self.settings.model_fast
        config = types.GenerateContentConfig(temperature=temperature, system_instruction=system or None)
        response = await self._call_with_retry(
            lambda: client.aio.models.generate_content(model=model, contents=prompt, config=config),
            timeout or self.settings.llm_timeout_seconds,
        )
        return response.text or ""

    async def generate_structured(
        self,
        prompt: str,
        schema: type[T],
        *,
        model: str | None = None,
        temperature: float = 0.0,
        system: str | None = None,
        timeout: float | None = None,  # noqa: ASYNC109
    ) -> T:
        """Generate JSON and validate it against the supplied Pydantic schema."""
        client = self._require_client()
        model = model or self.settings.model_fast
        config = types.GenerateContentConfig(
            temperature=temperature,
            response_mime_type="application/json",
            response_schema=schema.model_json_schema(),
            system_instruction=system or None,
        )
        response = await self._call_with_retry(
            lambda: client.aio.models.generate_content(model=model, contents=prompt, config=config),
            timeout or self.settings.llm_timeout_seconds,
        )
        return schema.model_validate_json(response.text)

    async def generate_with_fallback(
        self, prompt: str, schema: type[T], *, temperature: float = 0.2, system: str | None = None
    ) -> T:
        """Try the reasoning model, then the fast model on a provider failure."""
        try:
            return await self.generate_structured(
                prompt, schema, model=self.settings.model_reasoning, temperature=temperature, system=system
            )
        except LLMError:
            logger.warning(
                "Falling back from %s to %s", self.settings.model_reasoning, self.settings.model_fast
            )
            return await self.generate_structured(
                prompt, schema, model=self.settings.model_fast, temperature=temperature, system=system
            )

    async def embed(self, texts: list[str], task_type: str = "RETRIEVAL_QUERY") -> list[list[float]]:
        client = self._require_client()
        response = await self._call_with_retry(
            lambda: client.aio.models.embed_content(
                model=self.settings.model_embedding,
                contents=texts,
                config=types.EmbedContentConfig(
                    task_type=task_type, output_dimensionality=self.settings.embedding_dim
                ),
            ),
            timeout=self.settings.llm_timeout_seconds,
        )
        return [list(embedding.values) for embedding in response.embeddings]

    async def embed_one(self, text: str, task_type: str = "RETRIEVAL_QUERY") -> list[float]:
        return (await self.embed([text], task_type=task_type))[0]

    async def close(self):
        if self._client:
            await self._client.aio.aclose()
