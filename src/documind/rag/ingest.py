"""Incremental Markdown ingestion with metadata-aware hashes and atomic document updates.

Usage: documind-ingest docs/sample_documents --team platform --acl platform,eng
Optional frontmatter uses scalar title/team/acl values; ACL is comma-separated.
"""

import argparse
import asyncio
import hashlib
import json
import logging
import re
import sys
from pathlib import Path

from documind.data.db import Database
from documind.llm.client import GeminiClient
from documind.rag.chunker import chunk_markdown

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)
_FRONTMATTER_RE = re.compile(r"^---\n(.*?)\n---\n", re.DOTALL)


def _parse_frontmatter(text: str) -> tuple[dict, str]:
    match = _FRONTMATTER_RE.match(text)
    if not match:
        return {}, text
    metadata = {}
    for line in match.group(1).splitlines():
        if ":" in line:
            key, value = line.split(":", 1)
            metadata[key.strip()] = value.strip().strip('"').strip("'")
    return metadata, text[match.end() :]


def doc_id_from_path(path: Path, root: Path) -> str:
    return path.relative_to(root).as_posix()


def document_hash(body: str, title: str, team: str, acl: list[str]) -> str:
    payload = json.dumps([body, title, team, sorted(set(acl))], ensure_ascii=False)
    return hashlib.sha256(payload.encode()).hexdigest()


async def ingest_directory(root: Path, default_team: str, default_acl: list[str]) -> dict:
    db = Database()
    await db.connect()
    llm = GeminiClient()
    stats = {"docs_new": 0, "docs_updated": 0, "docs_unchanged": 0, "chunks": 0}
    try:
        files = sorted(await asyncio.to_thread(lambda: list(root.rglob("*.md"))))
        for path in files:
            text = await asyncio.to_thread(path.read_text, encoding="utf-8")
            metadata, body = _parse_frontmatter(text)
            title = metadata.get("title") or path.stem
            team = metadata.get("team") or default_team
            acl = metadata["acl"].split(",") if metadata.get("acl") else default_acl
            acl = sorted({value.strip() for value in acl if value.strip()})
            if not acl:
                raise ValueError(f"Document requires a nonempty ACL: {path.name}")
            doc_id = doc_id_from_path(path, root)
            content_hash = document_hash(body, title, team, acl)
            existing = await db.fetchrow("SELECT content_hash FROM documents WHERE doc_id = $1", doc_id)
            if existing and existing["content_hash"] == content_hash:
                stats["docs_unchanged"] += 1
                continue
            chunks = chunk_markdown(body, title=title)
            embeddings = (
                await llm.embed([chunk.text for chunk in chunks], "RETRIEVAL_DOCUMENT") if chunks else []
            )
            async with db.transaction() as connection:
                await connection.execute(
                    """INSERT INTO documents (doc_id, path, title, team, acl, content_hash, updated_at)
                       VALUES ($1,$2,$3,$4,$5,$6,now())
                       ON CONFLICT (doc_id) DO UPDATE
                       SET path=$2, title=$3, team=$4, acl=$5, content_hash=$6, updated_at=now()""",
                    doc_id,
                    str(path),
                    title,
                    team,
                    acl,
                    content_hash,
                )
                await connection.execute("DELETE FROM chunks WHERE doc_id = $1", doc_id)
                for index, (chunk, embedding) in enumerate(zip(chunks, embeddings, strict=True)):
                    await connection.execute(
                        """INSERT INTO chunks (chunk_id, doc_id, section, position, text, embedding, acl)
                           VALUES ($1,$2,$3,$4,$5,$6::vector,$7)""",
                        f"{doc_id}#c{index}",
                        doc_id,
                        chunk.section,
                        index,
                        chunk.text,
                        json.dumps(embedding),
                        acl,
                    )
            stats["chunks"] += len(chunks)
            stats["docs_updated" if existing else "docs_new"] += 1
            logger.info("Ingested %s (%d chunks)", doc_id, len(chunks))
        # Missing files are not automatically deleted: an ingestion root may contain only part of the corpus.
    finally:
        await db.close()
        await llm.close()
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest Markdown documents into the Documind index")
    parser.add_argument("docs_dir", type=Path)
    parser.add_argument("--team", default="general")
    parser.add_argument("--acl", default="general", help="Comma-separated team scopes")
    args = parser.parse_args()
    if not args.docs_dir.is_dir():
        sys.exit(f"Directory not found: {args.docs_dir}")
    print(asyncio.run(ingest_directory(args.docs_dir, args.team, args.acl.split(","))))


if __name__ == "__main__":
    main()
