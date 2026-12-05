
from __future__ import annotations

from typing import Any

from app.providers.schemas import ToolDefinition
from app.tools.base import BaseTool


class ToolRegistry:
    """
    工具注册中心。

    Registry 只负责工具的发现和管理，
    不负责权限校验和工具执行。
    """

    def __init__(self) -> None:
        self._tools: dict[str, BaseTool[Any]] = {}

    def register(self, tool: BaseTool[Any]) -> None:
        """
        注册工具。
        """

        if tool.name in self._tools:
            raise ValueError(
                f"Tool already registered: {tool.name}"
            )

        self._tools[tool.name] = tool

    def unregister(self, name: str) -> None:
        """
        注销工具。
        """

        if name not in self._tools:
            raise KeyError(f"Tool not found: {name}")

        del self._tools[name]

    def get(self, name: str) -> BaseTool[Any]:
        """
        根据名称获取工具。
        """

        tool = self._tools.get(name)

        if tool is None:
            raise KeyError(f"Tool not found: {name}")

        return tool

    def has(self, name: str) -> bool:
        return name in self._tools

    def list_tools(self) -> list[BaseTool[Any]]:
        return list(self._tools.values())

    def list_names(self) -> list[str]:
        return list(self._tools.keys())

    def get_definitions(
        self,
        allowed_names: set[str] | None = None,
    ) -> list[ToolDefinition]:
        """
        转换为 Part 3 Provider 统一使用的 ToolDefinition。

        allowed_names 用于限制暴露给模型的工具集合。
        """

        definitions: list[ToolDefinition] = []

        for tool in self._tools.values():

            if (
                allowed_names is not None
                and tool.name not in allowed_names
            ):
                continue

            definitions.append(
                ToolDefinition(
                    name=tool.name,
                    description=tool.description,
                    parameters=tool.get_parameters_schema(),
                )
            )

        return definitions

    def __len__(self) -> int:
        return len(self._tools)
