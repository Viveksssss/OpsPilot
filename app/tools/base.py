from __future__ import annotations

from abc import ABC, abstractmethod
from enum import StrEnum
from typing import Any, TypeVar

from pydantic import BaseModel

ParamsT = TypeVar("ParamsT", bound=BaseModel)


class ToolRisk(StrEnum):
    """
    工具风险等级。

    READ_ONLY:
        只读操作，例如查询日志、查询状态。

    WRITE:
        修改操作，例如修改配置、创建资源。

    DESTRUCTIVE:
        高风险操作，例如删除资源、重启生产服务。
    """

    READ_ONLY = "read_only"
    WRITE = "write"
    DESTRUCTIVE = "destructive"


class ToolContext(BaseModel):
    """
    工具执行上下文。

    不要把模型提供的参数当作可信上下文。
    task_id、tenant_id 等字段由 Runtime 注入。
    """

    task_id: str
    tenant_id: str | None = None
    call_id: str
    user_id: str | None = None


class BaseTool[ParamsT: BaseModel](ABC):
    """
    所有工具的基类。

    每个具体工具：
    1. 定义自己的 Pydantic 参数模型。
    2. 实现 execute。
    3. 声明工具元信息。
    """

    name: str
    description: str

    args_schema: type[ParamsT]

    risk_level: ToolRisk = ToolRisk.READ_ONLY

    timeout_seconds: float = 30.0

    max_retries: int = 3

    def __init__(self) -> None:
        if not getattr(self, "name", None):
            raise ValueError("Tool name cannot be empty")

        if not getattr(self, "description", None):
            raise ValueError("Tool description cannot be empty")

        if not getattr(self, "args_schema", None):
            raise ValueError(f"Tool {self.name} must define args_schema")

        if self.timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be positive")

        if self.max_retries < 0:
            raise ValueError("max_retries cannot be negative")

    def validate_arguments(
        self,
        arguments: dict[str, Any],
    ) -> ParamsT:
        """
        使用 Pydantic 校验模型生成的工具参数。
        """

        return self.args_schema.model_validate(arguments)

    def get_parameters_schema(self) -> dict[str, Any]:
        """
        获取 JSON Schema，交给 Model Provider。
        """

        return self.args_schema.model_json_schema()

    @abstractmethod
    async def execute(
        self,
        params: ParamsT,
        context: ToolContext,
    ) -> str:
        """
        执行工具。

        返回值统一为字符串，方便转换成模型可读取的 Tool Message。
        """

        raise NotImplementedError

    def to_definition(self) -> dict[str, Any]:
        """
        返回模型侧需要的工具定义。
        """

        return {
            "name": self.name,
            "description": self.description,
            "parameters": self.get_parameters_schema(),
        }
