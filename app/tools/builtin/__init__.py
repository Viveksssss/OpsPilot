
from app.tools.builtin.log_tools import SearchLogsTool
from app.tools.builtin.search_tools import SearchKnowledgeTool
from app.tools.builtin.system_tools import GetSystemStatusTool
from app.tools.registry import ToolRegistry


def register_builtin_tools(
    registry: ToolRegistry,
) -> None:
    """
    注册 OpsPilot 内置工具。
    """

    registry.register(SearchLogsTool())
    registry.register(SearchKnowledgeTool())
    registry.register(GetSystemStatusTool())
