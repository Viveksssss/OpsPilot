import asyncio
from dataclasses import asdict

from app.providers.schemas import ToolCall
from app.tools import (
    PermissionManager,
    TenantToolPolicy,
    ToolExecutor,
    ToolRegistry,
)
from app.tools.builtin import register_builtin_tools


async def main():

    registry = ToolRegistry()

    register_builtin_tools(registry)

    permissions = PermissionManager()

    permissions.set_tenant_policy(
        "demo-tenant",
        TenantToolPolicy(
            allowed_tools={
                "search_logs",
                "search_knowledge",
                "get_system_status",
            }
        ),
    )

    executor = ToolExecutor(
        registry=registry,
        permission_manager=permissions,
    )

    print("Registered tools:")
    for name in registry.list_names():
        print(f"- {name}")

    print("\nModel tool definitions:")

    for definition in registry.get_definitions():
        print(asdict(definition))

    print("\nExecuting search_logs:")

    call = ToolCall(
        id="demo-call-1",
        name="search_logs",
        arguments={
            "keyword": "database",
            "limit": 10,
        },
    )

    result = await executor.execute(
        call=call,
        task_id="demo-task-1",
        tenant_id="demo-tenant",
    )

    print("Success:", result.success)
    print("Content:")
    print(result.content)

    print("\nExecuting get_system_status:")

    call = ToolCall(
        id="demo-call-2",
        name="get_system_status",
        arguments={
            "service_name": "api-gateway",
        },
    )

    result = await executor.execute(
        call=call,
        task_id="demo-task-1",
        tenant_id="demo-tenant",
    )

    print("Success:", result.success)
    print("Content:")
    print(result.content)


if __name__ == "__main__":
    asyncio.run(main())
