from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class HistoryTurn(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(..., max_length=1000)


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=2, max_length=1000)
    session_id: str | None = Field(default=None, max_length=100)
    history: list[HistoryTurn] = Field(default_factory=list, max_length=10)


class ProductCard(BaseModel):
    slug: str
    url: str
    bank_slug: str | None = None
    category_slug: str | None = None
    title: str


class ChatResponse(BaseModel):
    reply: str
    needs_more_info: bool = False
    suggestions: list[str] = Field(default_factory=list)
    response_mode: Literal["agent_answer", "unavailable"] = "agent_answer"
    url: str | None = None
    category_slug: str | None = None
    products: list[ProductCard] = Field(default_factory=list)
    route: str | None = None
    grounded: bool = True
