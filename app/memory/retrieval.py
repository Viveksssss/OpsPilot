from __future__ import annotations

from dataclasses import dataclass

from app.memory.base import MemoryRecord, MemoryStore


@dataclass(slots=True)
class MemorySearchResult:
    memories: list[MemoryRecord]
    query: str


class MemoryRetriever:
    def __init__(self, store: MemoryStore) -> None:
        self.store = store

    async def retrieve(
        self,
        query: str,
        *,
        tenant_id: str,
        limit: int = 5,
    ) -> MemorySearchResult:
        memories = await self.store.search(
            query,
            tenant_id=tenant_id,
            limit=limit,
        )

        return MemorySearchResult(
            memories=memories,
            query=query,
        )