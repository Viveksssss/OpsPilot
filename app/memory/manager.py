from __future__ import annotations

from app.memory.base import MemoryRecord, MemoryStore
from app.memory.retrieval import MemoryRetriever
from app.memory.short_term import ShortTermMemory


class MemoryManager:
    """
    统一管理短期记忆和长期记忆。

    short_term:
        Session 内短期记忆。

    long_term:
        跨 Session 长期记忆。
    """

    def __init__(
        self,
        *,
        short_term: ShortTermMemory,
        long_term: MemoryStore,
    ) -> None:
        self.short_term = short_term
        self.long_term = long_term
        self.retriever = MemoryRetriever(long_term)

    async def add_short_term(self, memory: MemoryRecord) -> None:
        await self.short_term.add(memory)

    async def add_long_term(self, memory: MemoryRecord) -> None:
        await self.long_term.add(memory)

    async def get_short_term(
        self,
        session_id: str,
        *,
        tenant_id: str,
        limit: int = 100,
    ) -> list[MemoryRecord]:
        return await self.short_term.get_session(
            session_id,
            tenant_id=tenant_id,
            limit=limit,
        )

    async def retrieve_long_term(
        self,
        query: str,
        *,
        tenant_id: str,
        limit: int = 5,
    ) -> list[MemoryRecord]:
        result = await self.retriever.retrieve(
            query,
            tenant_id=tenant_id,
            limit=limit,
        )

        return result.memories

    async def remember(
        self,
        content: str,
        *,
        tenant_id: str,
        session_id: str | None = None,
        importance: float = 0.5,
    ) -> MemoryRecord:
        memory = MemoryRecord(
            content=content,
            tenant_id=tenant_id,
            session_id=session_id,
            importance=importance,
        )

        await self.add_long_term(memory)
        return memory