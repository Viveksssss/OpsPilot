from __future__ import annotations

import re

from app.memory.base import MemoryRecord


class InMemoryLongTermStore:
    """
    长期记忆的内存实现。

    这是 MemoryStore 的开发阶段实现。
    后续可替换成 PostgreSQL + Elasticsearch/Milvus。
    """

    def __init__(self) -> None:
        self._records: dict[str, MemoryRecord] = {}

    async def add(self, memory: MemoryRecord) -> None:
        self._records[memory.id] = memory

    async def get(
        self,
        memory_id: str,
        *,
        tenant_id: str,
    ) -> MemoryRecord | None:
        record = self._records.get(memory_id)

        if record is None or record.tenant_id != tenant_id:
            return None

        return record

    async def list_by_session(
        self,
        session_id: str,
        *,
        tenant_id: str,
        limit: int = 100,
    ) -> list[MemoryRecord]:
        if limit <= 0:
            return []

        records = [
            record
            for record in self._records.values()
            if record.tenant_id == tenant_id
            and record.session_id == session_id
        ]

        records.sort(
            key=lambda item: item.created_at,
            reverse=True,
        )

        return records[:limit]

    @staticmethod
    def _tokenize(text: str) -> set[str]:
        """
        简单开发阶段分词。

        中文按字符 bigram 处理，英文按单词处理。
        这不是生产级中文检索算法，后续由 ES/Milvus 替换。
        """

        text = text.lower()
        words = set(re.findall(r"[a-z0-9_]+", text))

        cjk_chars = [
            char
            for char in text
            if "\u4e00" <= char <= "\u9fff"
        ]

        words.update(
            cjk_chars[index] + cjk_chars[index + 1]
            for index in range(len(cjk_chars) - 1)
        )

        words.update(cjk_chars)
        return words

    async def search(
        self,
        query: str,
        *,
        tenant_id: str,
        limit: int = 5,
    ) -> list[MemoryRecord]:
        if limit <= 0 or not query.strip():
            return []

        query_tokens = self._tokenize(query)

        if not query_tokens:
            return []

        scored: list[tuple[float, MemoryRecord]] = []

        for record in self._records.values():
            if record.tenant_id != tenant_id:
                continue

            content_tokens = self._tokenize(record.content)

            if not content_tokens:
                continue

            overlap = len(query_tokens & content_tokens)

            if overlap == 0:
                continue

            # 简单 Jaccard 相似度 + 重要性加权。
            union = len(query_tokens | content_tokens)
            similarity = overlap / union

            score = similarity * 0.8 + record.importance * 0.2
            scored.append((score, record))

        scored.sort(
            key=lambda item: item[0],
            reverse=True,
        )

        return [
            record
            for _, record in scored[:limit]
        ]

    async def delete(
        self,
        memory_id: str,
        *,
        tenant_id: str,
    ) -> bool:
        record = self._records.get(memory_id)

        if record is None or record.tenant_id != tenant_id:
            return False

        del self._records[memory_id]
        return True