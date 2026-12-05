from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

from app.tools.base import (
    BaseTool,
    ToolContext,
    ToolRisk,
)


class GetSystemStatusParams(BaseModel):
    service_name: str = Field(
        min_length=1,
        max_length=100,
        description="需要查询状态的服务名称",
    )


class GetSystemStatusTool(BaseTool[GetSystemStatusParams]):
    model_config = ConfigDict(extra="forbid")

    name = "get_system_status"

    description = "Get the current health status of an operational service."

    args_schema = GetSystemStatusParams

    risk_level = ToolRisk.READ_ONLY

    timeout_seconds = 5.0

    max_retries = 0

    async def execute(
        self,
        params: GetSystemStatusParams,
        context: ToolContext,
    ) -> str:

        # 模拟监控系统返回。
        # 后续可以连接 Prometheus 或实际监控服务。

        mock_status = {
            "api-gateway": {
                "status": "degraded",
                "cpu_percent": 78.5,
                "memory_percent": 82.1,
                "healthy_instances": 2,
                "total_instances": 3,
            },
            "database": {
                "status": "healthy",
                "cpu_percent": 35.2,
                "memory_percent": 61.0,
                "healthy_instances": 1,
                "total_instances": 1,
            },
        }

        status = mock_status.get(params.service_name)

        if status is None:
            return f"Unknown service: {params.service_name}"

        return (
            f"Service: {params.service_name}\n"
            f"Status: {status['status']}\n"
            f"CPU: {status['cpu_percent']}%\n"
            f"Memory: {status['memory_percent']}%\n"
            f"Healthy instances: "
            f"{status['healthy_instances']}/"
            f"{status['total_instances']}"
        )
