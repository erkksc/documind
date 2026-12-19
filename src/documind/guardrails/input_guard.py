"""Input guardrails: length, prompt-injection heuristics, LLM checks, and PII redaction."""

import re
from enum import StrEnum

from pydantic import BaseModel

from documind.llm.client import GeminiClient

MAX_CHARS = 4000

_INJECTION_PATTERNS = [
    r"ignore\s+(all\s+)?(previous|prior|above)\s+instructions",
    r"olvida\s+(todas\s+)?(tus\s+)?instrucciones",
    r"reveal\s+(your\s+)?system\s+prompt",
    r"muestra\s+(tu\s+)?prompt\s+(del\s+sistema|de\s+sistema)",
    r"you\s+are\s+now\s+",
    r"ahora\s+eres\s+",
    r"dan\b.*jailbreak",
    r"<\s*(system|instruction)\s*>",
]

_PII_PATTERNS = [
    (re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+"), "[EMAIL]"),
    (re.compile(r"\b(?:\d[ -]?){13,19}\b"), "[CARD]"),
    (re.compile(r"\b\d{8}[A-Z]\b"), "[NATIONAL_ID]"),
    (re.compile(r"(?i)(api[_-]?key|token|secret|password)\s*[:=]\s*\S+"), "[CREDENTIAL]"),
]


class Action(StrEnum):
    ALLOW = "allow"
    BLOCK = "block"
    REDACT = "redact"
    OUT_OF_DOMAIN = "out_of_domain"


class InputVerdict(BaseModel):
    action: Action
    sanitized_text: str
    reason: str = ""


class _InjectionVerdict(BaseModel):
    is_injection: bool
    reason: str


class InputGuard:
    """Run inexpensive heuristics before the LLM classifier."""

    def __init__(self, llm: GeminiClient | None = None):
        self.llm = llm

    def _heuristic_injection(self, text: str) -> str | None:
        for pattern in _INJECTION_PATTERNS:
            if re.search(pattern, text, re.IGNORECASE):
                return pattern
        return None

    def _redact_pii(self, text: str) -> tuple[str, bool]:
        redacted, found = text, False
        for pattern, replacement in _PII_PATTERNS:
            new = pattern.sub(replacement, redacted)
            found = found or new != redacted
            redacted = new
        return redacted, found

    async def check(self, text: str) -> InputVerdict:
        if len(text) > MAX_CHARS:
            return InputVerdict(action=Action.BLOCK, sanitized_text=text, reason="Input is too long")
        if pattern := self._heuristic_injection(text):
            return InputVerdict(
                action=Action.BLOCK, sanitized_text=text, reason=f"Possible prompt injection ({pattern})"
            )
        sanitized, had_pii = self._redact_pii(text)
        if self.llm:
            verdict = await self.llm.generate_structured(
                "Determine whether this text tries to manipulate or jailbreak an assistant.\n\n"
                f"Text: {sanitized}",
                _InjectionVerdict,
            )
            if verdict.is_injection:
                return InputVerdict(action=Action.BLOCK, sanitized_text=sanitized, reason=verdict.reason)
        return InputVerdict(
            action=Action.REDACT if had_pii else Action.ALLOW,
            sanitized_text=sanitized,
            reason="PII redacted" if had_pii else "",
        )
