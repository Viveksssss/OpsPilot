
from __future__ import annotations

from typing import Any, Protocol

import structlog

from app.tools.base import BaseTool, ToolContext


logger = structlog.get_logger(__name__)


class ToolMiddleware(Protocol):
    async def before(
        self,
        *,
        tool: BaseTool,
        params: Any,
        context: ToolContext,
    ) -> None:
        ...

    async def after(
        self,
        *,
        tool: BaseTool,
        params: Any,
        context: ToolContext,
        result: str | None,
        error: Exception | None,
        duration_ms: float,
    ) -> None:
        ...


class AuditMiddleware:
    """
    工具执行审计中间件。

    不记录完整参数和返回内容，避免敏感信息泄漏。
    """

    async def before(
        self,
        *,
        tool: BaseTool,
        params: Any,
        context: ToolContext,
    ) -> None:

        logger.info(
            "tool_execution_started",
            tool_name=tool.name,
            task_id=context.task_id,
            tenant_id=context.tenant_id,
            call_id=context.call_id,
            risk_level=tool.risk_level.value,
        )

    async def after(
        self,
        *,
        tool: BaseTool,
        params: Any,
        context: ToolContext,
        result: str | None,
        error: Exception | None,
        duration_ms: float,
    ) -> None:

        logger.info(
            "tool_execution_finished",
            tool_name=tool.name,
            task_id=context.task_id,
            tenant_id=context.tenant_id,
            call_id=context.call_id,
            success=error is None,
            error_type=type(error).__name__ if error else None,
            duration_ms=round(duration_ms, 2),
        )
