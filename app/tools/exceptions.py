
class ToolError(Exception):
    """工具系统基础异常。"""


class ToolNotFoundError(ToolError):
    """工具不存在。"""


class ToolValidationError(ToolError):
    """工具参数校验失败。"""


class ToolPermissionError(ToolError):
    """工具权限不足。"""


class ToolApprovalRequiredError(ToolPermissionError):
    """工具需要人工审批。"""


class ToolExecutionError(ToolError):
    """工具执行失败。"""


class ToolExecutionTimeoutError(ToolExecutionError):
    """工具执行超时。"""


class ToolExecutionRetryableError(ToolExecutionError):
    """
    可重试的工具执行异常。

    只有明确标记为可重试的异常才允许重试。
    """
