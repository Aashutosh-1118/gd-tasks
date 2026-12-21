"""Shared data shapes: scraped articles, chat I/O."""

from __future__ import annotations

from datetime import date
from typing import Literal

from pydantic import BaseModel, Field


class Filters(BaseModel):
    date_from: date | None = None
    date_to: date | None = None
    company: str | None = Field(default=None, max_length=80)

    @property
    def active(self) -> bool:
        return bool(self.date_from or self.date_to or (self.company or "").strip())


class ChatTurn(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(max_length=4000)


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=1000)
    history: list[ChatTurn] = Field(default_factory=list, max_length=20)
    filters: Filters = Field(default_factory=Filters)


class Source(BaseModel):
    id: int
    title: str
    url: str
    source: str
    published: str | None = None
    author: str | None = None
    snippet: str


class ChatResponse(BaseModel):
    answer: str
    grounded: bool  # False means the bot declined ("I don't know")
    sources: list[Source]
    standalone_question: str
    latency_ms: int
