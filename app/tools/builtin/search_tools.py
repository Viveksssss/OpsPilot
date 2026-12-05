from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

from app.tools.base import (
    BaseTool,
    ToolContext,
    ToolRisk,
)


class SearchKnowledgeParams(BaseModel):
    query: str = Field(
        min_length=1,
        max_length=500,
        description="知识库检索问题",
    )

    top_k: int = Field(
        default=5,
        ge=1,
        le=20,
        description="返回的知识片段数量",
    )


class SearchKnowledgeTool(BaseTool[SearchKnowledgeParams]):
    model_config = ConfigDict(extra="forbid")

    name = "search_knowledge"

    description = (
        "Search the operations knowledge base for "
        "troubleshooting guides, incident reports "
        "and known solutions."
    )

    args_schema = SearchKnowledgeParams

    risk_level = ToolRisk.READ_ONLY

    timeout_seconds = 10.0

    max_retries = 1

    async def execute(
        self,
        params: SearchKnowledgeParams,
        context: ToolContext,
    ) -> str:

        # 模拟知识库数据。
        # Part 7 将接入 Elasticsearch + Milvus 混合检索。

        documents = [
            {
                "title": "Database Connection Pool Exhaustion",
                "content": (
                    "When database connections are exhausted, "
                    "check connection pool size, slow queries "
                    "and connection leaks."
                ),
            },
            {
                "title": "API Gateway Upstream Timeout",
                "content": (
                    "Check upstream service latency, "
                    "network connectivity and timeout configuration."
                ),
            },
            {
                "title": "PostgreSQL Connection Troubleshooting",
                "content": (
                    "Inspect PostgreSQL max_connections, "
                    "active sessions and idle transactions."
                ),
            },
        ]

        query_words = set(params.query.lower().split())

        scored: list[tuple[int, dict[str, str]]] = []

        for document in documents:

            text = (document["title"] + " " + document["content"]).lower()

            score = sum(1 for word in query_words if word in text)

            if score > 0:
                scored.append((score, document))

        scored.sort(
            key=lambda item: item[0],
            reverse=True,
        )

        selected = scored[: params.top_k]

        if not selected:
            return "No relevant knowledge documents found."

        results = []

        for index, (_, document) in enumerate(
            selected,
            start=1,
        ):
            results.append(f"[{index}] {document['title']}\n" f"{document['content']}")

        return "\n\n".join(results)
