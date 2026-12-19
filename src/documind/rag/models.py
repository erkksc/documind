"""Data models for ingestion and retrieval."""

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field


class Chunk(BaseModel):
    chunk_id: str
    doc_id: str
    title: str = ""
    section: str = ""
    text: str
    acl: list[str] = Field(default_factory=list)
    updated_at: datetime | None = None


class ChunkHit(Chunk):
    score: float = 0.0


class SearchFilters(BaseModel):
    teams: list[str] = Field(default_factory=list, description="Trusted user team scopes (ACL)")
    doc_type: Literal["md", "pdf"] | None = None
    updated_after: datetime | None = None


class DocumentMeta(BaseModel):
    doc_id: str
    path: str
    title: str
    team: str
    acl: list[str]
    content_hash: str
    updated_at: datetime
