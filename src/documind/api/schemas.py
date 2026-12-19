"""Validated API request and response models."""

import uuid
from typing import Literal

from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=4000)
    thread_id: str | None = None


class Citation(BaseModel):
    index: int
    doc_id: str
    title: str
    section: str


class ChatResponse(BaseModel):
    answer: str
    status: str
    citations: list[Citation] = []
    warnings: list[str] = []
    trace_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    thread_id: str | None = None


class FeedbackRequest(BaseModel):
    trace_id: str
    rating: Literal[-1, 1]  # -1 dislike, 1 like
    comment: str | None = None
