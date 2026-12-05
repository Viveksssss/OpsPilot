from __future__ import annotations

import asyncio
import time
from typing import Any

import structlog
from pydantic import ValidationError

from app.runtime.loop import ToolExecutionResult
from app.tools.base import BaseTool, ToolContext
from app.tools.exceptions import (
    ToolApprovalRequiredError,
    ToolExecutionRetryableError,
    ToolExecutionTimeoutError,
    ToolNotFoundError,
    ToolPermissionError,
    ToolValidationError,
)
from app.tools.middleware import ToolMiddleware
from app.tools.permissions import PermissionManager
from app.tools.registry import ToolRegistry
from app.providers.schemas import ToolCall

logger = structlog.get_logger(__name__)


class ToolExecutor:
    """
    统一工具执行器。

    与 Part 4 ToolExecutorProtocol 保持兼容。
    """

    def __init__(
        self,
        *,
        registry: ToolRegistry,
        permission_manager: PermissionManager,
        middlewares: list[ToolMiddleware] | None = None,
    ) -> None:

        self.registry = registry
        self.permission_manager = permission_manager
        self.middlewares = middlewares or []

        # 当前版本仅进程内幂等。
        self._results: dict[
            tuple[str | None, str, str],
            ToolExecutionResult,
        ] = {}

        self._locks: dict[
            tuple[str | None, str, str],
            asyncio.Lock,
        ] = {}

    async def execute(
        self,
        *,
        call: ToolCall,
        task_id: str,
        tenant_id: str | None = None,
    ) -> ToolExecutionResult:
        """
        执行工具。

        注意：这个方法的签名必须与 Part 4 一致。
        """

        idempotency_key = (
            tenant_id,
            task_id,
            call.id,
        )

        # 获取同一调用 ID 对应的锁。
        lock = self._locks.setdefault(
            idempotency_key,
            asyncio.Lock(),
        )

        async with lock:

            # 相同调用 ID 已经成功执行过，直接返回缓存结果。
            cached = self._results.get(idempotency_key)

            if cached is not None:
                logger.info(
                    "tool_idempotency_hit",
                    tool_name=call.name,
                    task_id=task_id,
                    call_id=call.id,
                )
                return cached

            try:
                result = await self._execute_once(
                    call=call,
                    task_id=task_id,
                    tenant_id=tenant_id,
                )
            
            except (
                ToolNotFoundError,
                ToolPermissionError,
                ToolValidationError,
            ) as exc:
            
                result = ToolExecutionResult(
                    success=False,
                    content=f"Tool rejected: {exc}",
                    error=str(exc),
                )

            # 只缓存成功结果。
            # 失败结果允许调用方在明确重试时重新执行。
            if result.success:
                self._results[idempotency_key] = result

            return result

    async def _execute_once(
        self,
        *,
        call: ToolCall,
        task_id: str,
        tenant_id: str | None,
    ) -> ToolExecutionResult:

        try:
            tool = self.registry.get(call.name)

        except KeyError:
            raise ToolNotFoundError(f"Unknown tool: {call.name}")

        # 权限检查必须在真正执行工具之前。
        self.permission_manager.enforce(
            tool=tool,
            tenant_id=tenant_id,
            call_id=call.id,
        )

        # 参数校验。
        try:
            params = tool.validate_arguments(call.arguments)

        except ValidationError as exc:
            raise ToolValidationError(f"Invalid arguments: {exc}") from exc

        except (TypeError, ValueError) as exc:
            raise ToolValidationError(f"Invalid arguments: {exc}") from exc

        context = ToolContext(
            task_id=task_id,
            tenant_id=tenant_id,
            call_id=call.id,
        )

        started_at = time.perf_counter()

        result: str | None = None
        execution_error: Exception | None = None

        try:
            for middleware in self.middlewares:
                await middleware.before(
                    tool=tool,
                    params=params,
                    context=context,
                )

            result = await self._run_with_retry(
                tool=tool,
                params=params,
                context=context,
            )

            return ToolExecutionResult(
                success=True,
                content=result,
            )

        except asyncio.CancelledError:
            # 任务取消不能被普通异常捕获吞掉。
            raise

        except Exception as exc:
            execution_error = exc

            logger.exception(
                "tool_execution_failed",
                tool_name=tool.name,
                task_id=task_id,
                call_id=call.id,
            )

            return ToolExecutionResult(
                success=False,
                content=f"Tool execution failed: {exc}",
                error=str(exc),
            )

        finally:
            duration_ms = (time.perf_counter() - started_at) * 1000

            for middleware in self.middlewares:
                try:
                    await middleware.after(
                        tool=tool,
                        params=params,
                        context=context,
                        result=result,
                        error=execution_error,
                        duration_ms=duration_ms,
                    )

                except Exception:
                    # 审计中间件异常不能覆盖工具本身的执行结果。
                    logger.exception(
                        "tool_middleware_after_failed",
                        tool_name=tool.name,
                        task_id=task_id,
                        call_id=call.id,
                    )

    async def _run_with_retry(
        self,
        *,
        tool: BaseTool[Any],
        params: Any,
        context: ToolContext,
    ) -> str:

        attempts = tool.max_retries + 1

        for attempt in range(attempts):

            try:
                async with asyncio.timeout(tool.timeout_seconds):
                    return await tool.execute(
                        params,
                        context,
                    )

            except TimeoutError as exc:
                raise ToolExecutionTimeoutError(
                    f"Tool timed out after " f"{tool.timeout_seconds} seconds"
                ) from exc

            except ToolExecutionRetryableError:

                if attempt + 1 >= attempts:
                    raise

                # 简单指数退避。
                await asyncio.sleep(min(0.5 * (2**attempt), 3.0))

        raise RuntimeError("Unexpected retry loop exit")
