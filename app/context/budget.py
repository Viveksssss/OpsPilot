from __future__ import annotations

from dataclasses import dataclass

'''

假设模型上下文窗口是 128,000 tokens，不能直接认为可以塞入 128,000 tokens 的历史消息。

还需要预留：
项目	示例预算
模型上下文窗口	128,000
最大输出 Token	8,000
安全余量	4,000
System Prompt	预留
Tools Schema	预留
Memory	预留
对话历史	使用剩余预算

B_input = W - O - S

W:模型上下文窗口
O:最大输出 Token
S:安全余量

'''


@dataclass(slots=True)
class ContextBudget:
    """一次模型请求的上下文预算。"""

    context_window: int
    max_output_tokens: int
    safety_margin: int = 1024

    system_tokens: int = 0
    tool_tokens: int = 0
    memory_tokens: int = 0
    history_tokens: int = 0

    @property
    def input_budget(self) -> int:
        return max(
            0,
            self.context_window - self.max_output_tokens - self.safety_margin,
        )

    @property
    def allocated_tokens(self) -> int:
        return (
            self.system_tokens
            + self.tool_tokens
            + self.memory_tokens
            + self.history_tokens
        )

    @property
    def remaining_tokens(self) -> int:
        return max(0, self.input_budget - self.allocated_tokens)

    @property
    def is_valid(self) -> bool:
        return self.allocated_tokens <= self.input_budget


class ContextBudgetManager:
    """
    负责分配一次模型请求的输入预算。

    注意：
    - 输出预算独立保留。
    - System Prompt 和 Tools 优先保障。
    - Memory 和 History 使用剩余预算。
    """

    def __init__(
        self,
        *,
        context_window: int,
        max_output_tokens: int,
        safety_margin: int = 1024,
        memory_ratio: float = 0.15,
    ) -> None:
        if context_window <= 0:
            raise ValueError("context_window must be positive")

        if max_output_tokens <= 0:
            raise ValueError("max_output_tokens must be positive")

        if safety_margin < 0:
            raise ValueError("safety_margin cannot be negative")

        if max_output_tokens + safety_margin >= context_window:
            raise ValueError(
                "Output tokens and safety margin must be smaller " "than context window"
            )

        if not 0 <= memory_ratio <= 1:
            raise ValueError("memory_ratio must be between 0 and 1")

        self.context_window = context_window
        self.max_output_tokens = max_output_tokens
        self.safety_margin = safety_margin
        self.memory_ratio = memory_ratio

    def allocate(
        self,
        *,
        system_tokens: int,
        tool_tokens: int,
        requested_memory_tokens: int | None = None,
    ) -> ContextBudget:
        input_budget = self.context_window - self.max_output_tokens - self.safety_margin

        if system_tokens < 0 or tool_tokens < 0:
            raise ValueError("Token counts cannot be negative")

        reserved = system_tokens + tool_tokens

        if reserved > input_budget:
            raise ValueError("System prompt and tools exceed input token budget")

        remaining = input_budget - reserved

        memory_limit = int(input_budget * self.memory_ratio)

        if requested_memory_tokens is not None:
            if requested_memory_tokens < 0:
                raise ValueError("requested_memory_tokens cannot be negative")
            memory_limit = min(
                memory_limit,
                requested_memory_tokens,
            )

        memory_tokens = min(remaining, memory_limit)
        history_tokens = remaining - memory_tokens

        return ContextBudget(
            context_window=self.context_window,
            max_output_tokens=self.max_output_tokens,
            safety_margin=self.safety_margin,
            system_tokens=system_tokens,
            tool_tokens=tool_tokens,
            memory_tokens=memory_tokens,
            history_tokens=history_tokens,
        )
