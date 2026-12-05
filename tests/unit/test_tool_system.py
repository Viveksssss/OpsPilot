
import asyncio

import pytest
from pydantic import BaseModel, ConfigDict, Field

from app.providers.schemas import ToolCall
from app.runtime.loop import ToolExecutionResult
from app.tools.base import (
    BaseTool,
    ToolContext,
    ToolRisk,
)
from app.tools.builtin import register_builtin_tools
from app.tools.executor import ToolExecutor
from app.tools.exceptions import ToolExecutionRetryableError
from app.tools.permissions import (
    PermissionManager,
    TenantToolPolicy,
)
from app.tools.registry import ToolRegistry


TENANT_ID = "tenant-test"


class EchoParams(BaseModel):
    model_config = ConfigDict(extra="forbid")

    message: str = Field(min_length=1)


class EchoTool(BaseTool[EchoParams]):

    name = "echo"

    description = "Return the input message"

    args_schema = EchoParams

    risk_level = ToolRisk.READ_ONLY

    async def execute(
        self,
        params: EchoParams,
        context: ToolContext,
    ) -> str:

        return params.message


class SlowParams(BaseModel):
    model_config = ConfigDict(extra="forbid")


class SlowTool(BaseTool[SlowParams]):

    name = "slow"

    description = "A slow test tool"

    args_schema = SlowParams

    risk_level = ToolRisk.READ_ONLY

    timeout_seconds = 0.01

    async def execute(
        self,
        params: SlowParams,
        context: ToolContext,
    ) -> str:

        await asyncio.sleep(1)

        return "finished"


@pytest.fixture
def tool_system():

    registry = ToolRegistry()

    register_builtin_tools(registry)

    registry.register(EchoTool())
    registry.register(SlowTool())

    permission_manager = PermissionManager()

    permission_manager.set_tenant_policy(
        TENANT_ID,
        TenantToolPolicy(
            allowed_tools={
                "search_logs",
                "search_knowledge",
                "get_system_status",
                "echo",
                "slow",
            }
        ),
    )

    executor = ToolExecutor(
        registry=registry,
        permission_manager=permission_manager,
    )

    return registry, permission_manager, executor


@pytest.mark.asyncio
async def test_registry_register_and_get(tool_system):

    registry, _, _ = tool_system

    assert registry.has("search_logs")

    tool = registry.get("search_logs")

    assert tool.name == "search_logs"


@pytest.mark.asyncio
async def test_tool_execution_success(tool_system):

    _, _, executor = tool_system

    call = ToolCall(
        id="call-1",
        name="echo",
        arguments={
            "message": "hello OpsPilot",
        },
    )

    result = await executor.execute(
        call=call,
        task_id="task-1",
        tenant_id=TENANT_ID,
    )

    assert isinstance(result, ToolExecutionResult)
    assert result.success is True
    assert result.content == "hello OpsPilot"


@pytest.mark.asyncio
async def test_invalid_arguments_are_rejected(tool_system):

    _, _, executor = tool_system

    call = ToolCall(
        id="call-2",
        name="echo",
        arguments={
            "message": "hello",
            "unexpected": "value",
        },
    )

    result = await executor.execute(
        call=call,
        task_id="task-1",
        tenant_id=TENANT_ID,
    )

    assert result.success is False
    assert result.error is not None


@pytest.mark.asyncio
async def test_permission_denied(tool_system):

    _, permission_manager, executor = tool_system

    permission_manager.set_tenant_policy(
        TENANT_ID,
        TenantToolPolicy(
            allowed_tools={"search_logs"}
        ),
    )

    call = ToolCall(
        id="call-3",
        name="echo",
        arguments={
            "message": "hello",
        },
    )

    result = await executor.execute(
        call=call,
        task_id="task-1",
        tenant_id=TENANT_ID,
    )

    assert result.success is False
    assert "not allowed" in result.error.lower()


@pytest.mark.asyncio
async def test_tool_timeout(tool_system):

    _, _, executor = tool_system

    call = ToolCall(
        id="call-4",
        name="slow",
        arguments={},
    )

    result = await executor.execute(
        call=call,
        task_id="task-1",
        tenant_id=TENANT_ID,
    )

    assert result.success is False
    assert "timed out" in result.error.lower()


@pytest.mark.asyncio
async def test_idempotency(tool_system):

    _, _, executor = tool_system

    call = ToolCall(
        id="call-5",
        name="echo",
        arguments={
            "message": "idempotent",
        },
    )

    first = await executor.execute(
        call=call,
        task_id="task-1",
        tenant_id=TENANT_ID,
    )

    second = await executor.execute(
        call=call,
        task_id="task-1",
        tenant_id=TENANT_ID,
    )

    assert first.success is True
    assert second.success is True
    assert first.content == second.content
