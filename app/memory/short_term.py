from __future__ import annotations

from collections import defaultdict

from app.memory.base import MemoryRecord


class ShortTermMemory:
    """
    Session 级短期记忆。

    当前版本是进程内实现：
    - 不保证进程重启后保留。
    - 不保证多 Worker 之间共享。
    - 后续可以替换为 Redis。
    """

    def __init__(self, *, max_items_per_session: int = 100) -> None:
        if max_items_per_session <= 0:
            raise ValueError("max_items_per_session must be positive")

        self.max_items_per_session = max_items_per_session
        self._items: dict[
            tuple[str, str],
            list[MemoryRecord],
        ] = defaultdict(list)

    async def add(self, memory: MemoryRecord) -> None:
        if memory.session_id is None:
            raise ValueError(
                "Short-term memory requires session_id"
            )

        key = (memory.tenant_id, memory.session_id)
        items = self._items[key]

        items.append(memory)

        if len(items) > self.max_items_per_session:
            del items[:len(items) - self.max_items_per_session]

    async def get_session(
        self,
        session_id: str,
        *,
        tenant_id: str,
        limit: int = 100,
    ) -> list[MemoryRecord]:
        if limit <= 0:
            return []

        items = self._items.get((tenant_id, session_id), [])
        return list(items[-limit:])

    async def clear_session(
        self,
        session_id: str,
        *,
        tenant_id: str,
    ) -> None:
        self._items.pop((tenant_id, session_id), None)