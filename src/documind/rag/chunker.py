"""Split Markdown by headings and size, preserving a title/section context prefix.

Sizes use characters rather than model-specific tokens.
"""

import re
from dataclasses import dataclass, field

_HEADER_RE = re.compile(r"^(#{1,3})\s+(.*)$")


@dataclass
class RawChunk:
    section: str
    text: str
    position: int = field(default=0)


def _split_recursive(text: str, max_chars: int, overlap: int) -> list[str]:
    """Split paragraphs, then oversized blocks, with overlap on oversized blocks."""
    if len(text) <= max_chars:
        return [text.strip()] if text.strip() else []
    parts: list[str] = []
    current = ""
    for piece in re.split(r"(\n\n+)", text):
        if len(current) + len(piece) <= max_chars:
            current += piece
        else:
            if current.strip():
                parts.append(current.strip())
            current = piece
            while len(current) > max_chars:
                parts.append(current[:max_chars].strip())
                current = current[max_chars - overlap :]
    if current.strip():
        parts.append(current.strip())
    return [part for part in parts if part]


def chunk_markdown(text: str, title: str = "", max_chars: int = 2400, overlap: int = 240) -> list[RawChunk]:
    """Split H1-H3 sections and bound each resulting chunk by character count."""
    if max_chars <= 0 or overlap < 0 or overlap >= max_chars:
        raise ValueError("Chunk size must be positive and overlap must be smaller than chunk size")
    sections: list[tuple[str, str]] = []  # (section_title, body)
    current_title, buffer = "", []
    for line in text.splitlines(keepends=True):
        match = _HEADER_RE.match(line.rstrip("\n"))
        if match:
            if buffer:
                sections.append((current_title, "".join(buffer)))
            current_title, buffer = match.group(2).strip(), []
        else:
            buffer.append(line)
    if buffer:
        sections.append((current_title, "".join(buffer)))
    chunks: list[RawChunk] = []
    for section, body in sections:
        prefix = f"{title} > {section}\n\n" if title and section else (f"{title}\n\n" if title else "")
        prefix = prefix[: max_chars // 4]
        available = max_chars - len(prefix)
        for part in _split_recursive(body, available, min(overlap, available - 1)):
            chunks.append(RawChunk(section=section, text=prefix + part))
    for index, chunk in enumerate(chunks):
        chunk.position = index
    return chunks
