from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

from app.tools.base import (
    BaseTool,
    ToolContext,
    ToolRisk,
)


class SearchLogsParams(BaseModel):
    keyword: str = Field(
        min_length=1,
        max_length=200,
        description="日志搜索关键词",
    )

    limit: int = Field(
        default=20,
        ge=1,
        le=100,
        description="最多返回多少条日志",
    )


class SearchLogsTool(BaseTool[SearchLogsParams]):
    model_config = ConfigDict(extra="forbid")

    name = "search_logs"

    description = (
        "Search operational logs by keyword. "
        "Use this tool to investigate application errors, "
        "timeouts, exceptions and service failures."
    )

    args_schema = SearchLogsParams

    risk_level = ToolRisk.READ_ONLY

    timeout_seconds = 5.0

    max_retries = 1

    async def execute(
        self,
        params: SearchLogsParams,
        context: ToolContext,
    ) -> str:

        # 当前使用模拟日志。
        # Part 7 将替换成 Elasticsearch 查询。

        mock_logs = [
            {
                "timestamp": "2026-12-05T10:00:00",
                "level": "ERROR",
                "service": "api-gateway",
                "message": "database connection timeout",
            },
            {
                "timestamp": "2026-12-05T10:01:00",
                "level": "ERROR",
                "service": "order-service",
                "message": "database pool exhausted",
            },
            {
                "timestamp": "2026-12-05T10:02:00",
                "level": "WARN",
                "service": "api-gateway",
                "message": "upstream response slow",
            },
        ]

        matched = [
            item
            for item in mock_logs
            if params.keyword.lower() in item["message"].lower()
        ][: params.limit]

        if not matched:
            return f"No logs found for keyword: " f"{params.keyword}"

        lines = [
            (
                f"[{item['timestamp']}] "
                f"[{item['level']}] "
                f"[{item['service']}] "
                f"{item['message']}"
            )
            for item in matched
        ]

        return "\n".join(lines)
