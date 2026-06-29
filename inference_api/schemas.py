from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class UnifiedInput(BaseModel):
    query_id: str
    type: str
    query: str
    premises: list[str] = []
    options: list[str] = []


class UnifiedOutput(BaseModel):
    query_id: str
    answer: str
    unit: str
    explanation: str
    premises_used: list[int]
    reasoning: dict[str, Any] | None = None


Payload = dict[str, Any]


