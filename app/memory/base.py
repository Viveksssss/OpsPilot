from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any, Protocol
from uuid import uuid4


def memory_now() -> datetime:
    return datetime.now(UTC)


class MemoryType(StrEnum):
    FACT = "fact"
    PREFERENCE = "preference"
    EXPERIENCE = "experience"
    INCIDENT = "incident"  # 具体的事件或事故
    SUMMARY = "summary"  # 压缩摘要


@dataclass(slots=True)
class MemoryRecord:
    content: str
    tenant_id: str
    memory_type: MemoryType = MemoryType.FACT

    id: str = field(default_factory=lambda: str(uuid4()))
    session_id: str | None = None
    importance: float = 0.5
    metadata: dict[str, Any] = field(default_factory=dict)
    created_at: datetime = field(default_factory=memory_now)

    def __post_init__(self) -> None:
        if not self.content.strip():
            raise ValueError("Memory content cannot be empty")

        if not self.tenant_id.strip():
            raise ValueError("tenant_id cannot be empty")

        if not 0 <= self.importance <= 1:
            raise ValueError("importance must be between 0 and 1")


class MemoryStore(Protocol):
    async def add(self, memory: MemoryRecord) -> None: ...

    async def get(self, memory_id: str, *, tenant_id: str) -> MemoryRecord | None: ...

    async def list_by_session(
        self,
        session_id: str,
        *,
        tenant_id: str,
        limit: int = 100,
    ) -> list[MemoryRecord]: ...

    async def search(
        self,
        query: str,
        *,
        tenant_id: str,
        limit: int = 5,
    ) -> list[MemoryRecord]: ...

    async def delete(self, memory_id: str, *, tenant_id: str) -> bool: ...
