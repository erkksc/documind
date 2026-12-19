"""Output guardrails: citation validation, secret redaction, and context delimiters."""

import re
from xml.sax.saxutils import escape, quoteattr

from documind.rag.models import ChunkHit

_CITATION_RE = re.compile(r"\[(\d+)\]")

_SECRET_PATTERNS = [
    (re.compile(r"AKIA[0-9A-Z]{16}"), "[REDACTED]"),
    (
        re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----[^-]*-----END [A-Z ]*PRIVATE KEY-----", re.DOTALL),
        "[REDACTED KEY]",
    ),
    (re.compile(r"(?i)(api[_-]?key|token|secret|password)\s*[:=]\s*\S+"), r"\1=[REDACTED]"),
    (re.compile(r"eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}"), "[REDACTED JWT]"),
]


def wrap_chunks_for_prompt(chunks: list[ChunkHit]) -> str:
    """Delimit retrieved content as untrusted data, escaping embedded delimiters."""
    parts = []
    for i, chunk in enumerate(chunks, start=1):
        parts.append(
            f'<doc index="{i}" source={quoteattr(chunk.doc_id)} section={quoteattr(chunk.section)}>\n'
            f"{escape(chunk.text)}\n</doc>"
        )
    return "\n\n".join(parts)


class OutputGuard:
    def validate_citations(self, answer: str, chunks: list[ChunkHit]) -> tuple[bool, list[str]]:
        """Each citation [n] must reference a retrieved chunk."""
        used = {int(n) for n in _CITATION_RE.findall(answer)}
        invalid = used - set(range(1, len(chunks) + 1))
        if invalid:
            return False, [f"Invalid citations: {sorted(invalid)}"]
        if not used and chunks:
            return False, ["The answer does not contain citations"]
        return True, []

    def redact_secrets(self, text: str) -> tuple[str, bool]:
        redacted, found = text, False
        for pattern, replacement in _SECRET_PATTERNS:
            new = pattern.sub(replacement, redacted)
            found = found or new != redacted
            redacted = new
        return redacted, found

    def apply(self, answer: str, chunks: list[ChunkHit]) -> tuple[str, list[str]]:
        warnings: list[str] = []
        ok, issues = self.validate_citations(answer, chunks)
        if not ok:
            warnings.extend(issues)
        answer, leaked = self.redact_secrets(answer)
        if leaked:
            warnings.append("Potential secrets were redacted from the answer")
        return answer, warnings
