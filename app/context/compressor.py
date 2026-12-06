from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, Sequence

from app.context.token_counter import TokenCounter
from app.providers.schemas import MessageRole, ModelMessage


class SummaryGenerator(Protocol):
    async def summarize(
        self,
        messages: Sequence[ModelMessage],
        *,
        max_tokens: int,
    ) -> str: ...


@dataclass(slots=True)
class CompressionResult:
    """内容压缩结果。"""

    messages: list[ModelMessage]
    summary: str | None
    original_tokens: int
    final_tokens: int
    compressed: bool


class ContextCompressor:
    """
    对请求上下文进行压缩。

    不修改传入的原始消息。
    不修改 AgentState.messages。
    """

    def __init__(
        self,
        *,
        token_counter: TokenCounter,
        summary_generator: SummaryGenerator | None = None,
        summary_max_tokens: int = 1000,
    ) -> None:
        self.token_counter = token_counter
        self.summary_generator = summary_generator
        self.summary_max_tokens = summary_max_tokens

    def _group_messages(
        self,
        messages: Sequence[ModelMessage],
    ) -> list[list[ModelMessage]]:
        """
        将消息分组。

        一般情况下，每条消息是一个单元。

        如果 assistant 消息包含 tool_calls，
        则将其与后续 tool result 消息放在同一个单元。
        """

        groups: list[list[ModelMessage]] = []
        index = 0

        while index < len(messages):
            message = messages[index]
            group = [message]
            index += 1

            if message.role == MessageRole.ASSISTANT and message.tool_calls:
                expected_ids = {call.id for call in message.tool_calls}

                while index < len(messages) and expected_ids:
                    candidate = messages[index]

                    if candidate.role != MessageRole.TOOL:
                        break

                    if candidate.tool_call_id in expected_ids:
                        group.append(candidate)
                        expected_ids.remove(candidate.tool_call_id)
                        index += 1
                        continue

                    break

                # 如果工具调用没有完整结果，不把不完整单元
                # 当作可安全裁剪的历史单元。
                if expected_ids:
                    # 保留整个不完整单元，后续预算处理会决定是否能容纳。
                    pass

            groups.append(group)

        return groups

    def _count_group(self, group: Sequence[ModelMessage]) -> int:
        return self.token_counter.count_messages(group)

    def _select_recent_groups(
        self,
        groups: list[list[ModelMessage]],
        *,
        max_tokens: int,
    ) -> list[ModelMessage]:
        selected: list[list[ModelMessage]] = []
        used = 0

        for group in reversed(groups):
            group_tokens = self._count_group(group)

            if used + group_tokens > max_tokens:
                # 不跳过中间单元继续选择更早的消息，
                # 保持历史连续性。
                break

            selected.append(group)
            used += group_tokens

        selected.reverse()

        return [message for group in selected for message in group]

    async def compress(
        self,
        messages: Sequence[ModelMessage],
        *,
        max_tokens: int,
    ) -> CompressionResult:
        if max_tokens < 0:
            raise ValueError("max_tokens cannot be negative")

        original = list(messages)
        original_tokens = self.token_counter.count_messages(original)

        if original_tokens <= max_tokens:
            return CompressionResult(
                messages=original,
                summary=None,
                original_tokens=original_tokens,
                final_tokens=original_tokens,
                compressed=False,
            )

        groups = self._group_messages(original)

        # 先保留最近的完整消息单元。
        recent_messages: list[ModelMessage] = self._select_recent_groups(
            groups,
            max_tokens=max_tokens,
        )

        recent_tokens: int = self.token_counter.count_messages(recent_messages)

        summary: str | None = None

        # 如果有摘要生成器，尝试对被裁剪的旧历史生成摘要。
        if self.summary_generator is not None:
            retained_ids = {id(message) for message in recent_messages}

            old_messages = [
                message for message in original if id(message) not in retained_ids
            ]

            if old_messages:
                try:
                    summary = await self.summary_generator.summarize(
                        old_messages,
                        max_tokens=self.summary_max_tokens,
                    )
                except Exception:
                    # 摘要服务失败不能导致任务失败。
                    summary = None

        final_messages = list(recent_messages)
        summary: str | None = None

        if self.summary_generator is not None:
            retained_ids = {id(message) for message in recent_messages}

            old_messages = [
                message for message in original if id(message) not in retained_ids
            ]

            if old_messages:
                try:
                    summary = await self.summary_generator.summarize(
                        old_messages,
                        max_tokens=self.summary_max_tokens,
                    )
                except Exception:
                    summary = None

        summary_tokens = self.token_counter.count_text(summary) if summary else 0

        if summary_tokens > max_tokens:
            summary = None
            summary_tokens = 0

        # 摘要也占用历史预算，因此必要时继续裁剪最近历史。
        while (
            final_messages
            and self.token_counter.count_messages(final_messages) + summary_tokens
            > max_tokens
        ):
            current_groups = self._group_messages(final_messages)

            if not current_groups:
                break

            current_groups.pop(0)

            final_messages = [message for group in current_groups for message in group]

        final_tokens = (
            self.token_counter.count_messages(final_messages) + summary_tokens
        )

        # 如果摘要本身超出预算，放弃摘要。
        if summary_tokens > max_tokens:
            summary = None
            summary_tokens = 0

        return CompressionResult(
            messages=final_messages,
            summary=summary,
            original_tokens=original_tokens,
            final_tokens=(
                self.token_counter.count_messages(final_messages) + summary_tokens
            ),
            compressed=True,
        )
