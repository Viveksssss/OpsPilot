from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class MessageRole(str, Enum):
    """Enumeration of message roles."""

    SYSTEM = "system"
    USER = "user"
    ASSISTANT = "assistant"
    TOOL = "tool"


class StopReason(str, Enum):
    """
    Enumeration of stop reasons.

    END_TURN:
        模型主动结束本轮对话。
    TOOL_USE:
            模型调用工具。
    MAX_TOKENS:         
        模型达到最大 token 限制。
    STOP_SEQUENCE:
        模型遇到停止序列。
    PAUSE_TURN:
        由于达到迭代上限,模型暂停本轮对话。
    REFUSAL:
        模型拒绝回答。
    CONTEXT_WINDOW_EXCEEDED:
        模型上下文窗口超出限制。
    UNKNOWN:
        模型停止原因未知。
    """

    END_TURN = "end_turn"
    TOOL_USE = "tool_use"
    MAX_TOKENS = "max_tokens"
    STOP_SEQUENCE = "stop_sequence"
    PAUSE_TURN = "pause_turn"      
    REFUSAL = "refusal"
    CONTEXT_WINDOW_EXCEEDED = "context_window_exceeded"
    UNKNOWN = "unknown"


@dataclass(slots=True)
class ToolCall:
    """
    统一工具调用结构。

    id:
        本次工具调用的唯一标识。

    name:
        工具名称。

    arguments:
        模型生成的工具参数。
    """

    id: str
    name: str
    arguments: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class ModelMessage:
    """"
    Agent 内部统一消息。
    
    role:
        消息角色。

    content:
        文本内容。

    tool_calls:
        Assistant 发起的工具调用。

    tool_call_id:
        Tool 消息对应的调用 ID。

    name:
        工具名称。
    """
    role: MessageRole
    content: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    tool_call_id: str | None = None
    name: str | None = None
    
@dataclass(slots=True)
class TokenUsage:
    """
    Token 使用情况。

    prompt_tokens:
        Prompt 消耗的 token 数量。

    completion_tokens:
        Completion 消耗的 token 数量。

    total_tokens:
        总消耗的 token 数量。
    """

    input_tokens: int = 0
    output_tokens: int = 0
    
    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens
    
    
@dataclass(slots=True)
class ModelResponse:
    """
    统一模型响应。
    
    content:
        模型生成的文本内容。
    tool_calls:
        模型发起的工具调用。
    stop_reason:
        模型停止的原因。
    usage:
        模型消耗的 token 使用情况。
    raw:
        厂商原始响应。
    has_tool_calls:
        是否包含工具调用。
    """

    content: str
    tool_calls: list[ToolCall]
    stop_reason: StopReason
    usage: TokenUsage

    # 保留厂商原始响应，便于调试和排查问题。
    raw: Any = None

    @property
    def has_tool_calls(self) -> bool:
        return bool(self.tool_calls)
    
@dataclass(slots=True)
class ToolDefinition:
    """
    统一工具定义。

    后续 Part 5 会把它和 Tool Registry 关联。
    """

    name: str
    description: str
    parameters: dict[str, Any]