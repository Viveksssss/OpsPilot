from __future__ import annotations

import json
import math
from collections.abc import Sequence
from typing import Any

from app.providers.schemas import (
    ModelMessage,
    ToolDefinition,
)


class TokenCounter:
    """
    跨模型的 Token 数量估算器。

    注意：
    1. 这是估算器，不是真实 tokenizer。
    2. 不依赖 tiktoken 或特定模型厂商。
    3. 中文、英文、数字和标点采用不同估算规则。
    4. 消息结构、工具调用和工具定义也计入估算。
    """

    # 每个普通 ASCII 文本字符约对应 0.25 token。
    # 使用 ceil，避免短文本被低估得过于明显。
    ASCII_CHARS_PER_TOKEN = 4

    # 中文字符通常接近一个 token。
    CJK_CHARS_PER_TOKEN = 1

    # 消息结构带来的额外开销。
    MESSAGE_OVERHEAD = 4

    # 工具定义结构开销。
    TOOL_OVERHEAD = 8

    def count_text(self, text: str) -> int:
        """
        估算一段文本的 Token 数量。
        """

        if not text:
            return 0

        ascii_chars = 0
        cjk_chars = 0
        other_chars = 0

        for char in text:

            code = ord(char)

            # CJK Unified Ideographs 及常见扩展区。
            if (
                0x4E00 <= code <= 0x9FFF
                or 0x3400 <= code <= 0x4DBF
                or 0x20000 <= code <= 0x2A6DF
                or 0x2A700 <= code <= 0x2B73F
                or 0x2B740 <= code <= 0x2B81F
                or 0x2B820 <= code <= 0x2CEAF
                or 0xF900 <= code <= 0xFAFF
            ):
                cjk_chars += 1

            elif code < 128:
                ascii_chars += 1

            else:
                other_chars += 1

        ascii_tokens = math.ceil(ascii_chars / self.ASCII_CHARS_PER_TOKEN)

        cjk_tokens = math.ceil(cjk_chars / self.CJK_CHARS_PER_TOKEN)

        # 其他 Unicode 字符，例如部分特殊符号和非 CJK 文字。
        other_tokens = math.ceil(other_chars / 2)

        return ascii_tokens + cjk_tokens + other_tokens

    def count_json(self, value: Any) -> int:
        """
        估算 JSON 数据的 Token 数量。

        用于工具参数、工具定义等结构化内容。
        """

        serialized = json.dumps(
            value,
            ensure_ascii=False,
            separators=(",", ":"),
            default=str,
        )

        return self.count_text(serialized)

    def count_message(self, message: ModelMessage) -> int:
        """
        估算单条 ModelMessage 的 Token 数量。

        包括：
        - role
        - content
        - tool_calls
        - tool_call_id
        - name
        - 消息结构开销
        """

        tokens = self.MESSAGE_OVERHEAD

        tokens += self.count_text(message.role.value)
        tokens += self.count_text(message.content)

        if message.name:
            tokens += self.count_text(message.name)

        if message.tool_call_id:
            tokens += self.count_text(message.tool_call_id)

        for call in message.tool_calls:

            tokens += self.count_text(call.id)
            tokens += self.count_text(call.name)

            tokens += self.count_json(call.arguments)

        return tokens

    def count_messages(
        self,
        messages: Sequence[ModelMessage],
    ) -> int:
        """
        估算消息列表的 Token 总量。
        """

        return sum(self.count_message(message) for message in messages)

    def count_tool(
        self,
        tool: ToolDefinition,
    ) -> int:
        """
        估算单个工具定义的 Token 数量。
        """

        return (
            self.TOOL_OVERHEAD
            + self.count_text(tool.name)
            + self.count_text(tool.description)
            + self.count_json(tool.parameters)
        )

    def count_tools(
        self,
        tools: Sequence[ToolDefinition],
    ) -> int:
        """
        估算工具定义列表的 Token 总量。
        """

        return sum(self.count_tool(tool) for tool in tools)

    def estimate_request_tokens(
        self,
        *,
        messages: Sequence[ModelMessage],
        tools: Sequence[ToolDefinition] | None = None,
        system_prompt: str | None = None,
    ) -> int:
        """
        估算完整模型请求的输入 Token。

        包括：
        - System Prompt
        - Messages
        - Tool Definitions
        """

        total = 0

        if system_prompt:
            total += self.count_text(system_prompt)

        total += self.count_messages(messages)

        if tools:
            total += self.count_tools(tools)

        return total
