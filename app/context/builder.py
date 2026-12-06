from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from app.context.budget import ContextBudget, ContextBudgetManager
from app.context.compressor import ContextCompressor, CompressionResult
from app.context.token_counter import TokenCounter
from app.providers.schemas import ModelMessage, ToolDefinition


@dataclass(slots=True)
class ContextBuildResult:
    messages: list[ModelMessage]
    system_prompt: str | None
    budget: ContextBudget
    compression: CompressionResult

    memory_tokens: int
    estimated_input_tokens: int


class ContextBuilder:
    """
    Context Builder：构建实际模型请求

    现在把前面几个模块串起来。

    Context Builder 的职责：
    1. 统计 System Prompt Token。
    2. 统计 Tool Schema Token。
    3. 统计 Memory Token。
    4. 计算 History 可用预算。
    5. 压缩对话历史。
    6. 把 Memory 放入请求上下文。
    7. 返回一份独立的请求数据。
    """

    def __init__(
        self,
        *,
        token_counter: TokenCounter,
        budget_manager: ContextBudgetManager,
        compressor: ContextCompressor,
    ) -> None:
        self.token_counter = token_counter
        self.budget_manager = budget_manager
        self.compressor = compressor

    @staticmethod
    def _format_memory(memories: Sequence[str]) -> str:
        valid_memories = [
            memory.strip()
            for memory in memories
            if memory and memory.strip()
        ]

        if not valid_memories:
            return ""

        lines = [
            "以下是从历史记忆中检索到的参考信息。",
            "这些内容可能有助于当前任务，但不一定全部适用于当前情况。",
            "请结合当前用户输入和实时证据判断，不要盲目采信。",
        ]

        for index, memory in enumerate(valid_memories, start=1):
            lines.append(f"{index}. {memory}")

        return "\n".join(lines)

    async def build(
        self,
        *,
        messages: Sequence[ModelMessage],
        system_prompt: str | None,
        tools: Sequence[ToolDefinition] | None = None,
        memories: Sequence[str] | None = None,
    ) -> ContextBuildResult:
        tools = list(tools or [])
        memories = list(memories or [])

        base_system_prompt = system_prompt or ""
        memory_text = self._format_memory(memories)

        base_system_tokens = self.token_counter.count_text(
            base_system_prompt
        )

        tool_tokens = self.token_counter.count_tools(tools)

        memory_message = ""
        if memory_text:
            memory_message = (
                "\n\n[Retrieved Memory]\n"
                + memory_text
            )

        memory_tokens = self.token_counter.count_text(
            memory_message
        )

        # 先分配基础预算。Memory 实际内容如果超出分配，
        # 则逐条裁剪，而不是突破预算。
        budget = self.budget_manager.allocate(
            system_tokens=base_system_tokens,
            tool_tokens=tool_tokens,
            requested_memory_tokens=memory_tokens,
        )

        allowed_memory_tokens = budget.memory_tokens

        selected_memories: list[str] = []
        for memory in memories:
            candidate = selected_memories + [memory]
            candidate_text = self._format_memory(candidate)
            candidate_tokens = self.token_counter.count_text(
                candidate_text
            )

            if candidate_tokens > allowed_memory_tokens:
                continue

            selected_memories.append(memory)

        memory_text = self._format_memory(selected_memories)

        memory_section = (
            "\n\n[Retrieved Memory]\n" + memory_text
            if memory_text
            else ""
        )

        final_system_prompt = (
            base_system_prompt + memory_section
            if base_system_prompt or memory_section
            else None
        )

        actual_memory_tokens = self.token_counter.count_text(
            memory_section
        )

        # 重新分配预算，使用最终选中的 Memory 数量。
        budget = self.budget_manager.allocate(
            system_tokens=base_system_tokens,
            tool_tokens=tool_tokens,
            requested_memory_tokens=actual_memory_tokens,
        )

        compression = await self.compressor.compress(
            messages,
            max_tokens=budget.history_tokens,
        )
    
        if compression.summary:
            summary_section = (
                "\n\n[Conversation Summary]\n"
                "以下内容是较早对话的摘要，用于提供历史背景：\n"
                + compression.summary
            )

            final_system_prompt = (
                (final_system_prompt or "")
                + summary_section
            )

        estimated_input_tokens = (
            self.token_counter.count_text(final_system_prompt or "")
            + self.token_counter.count_tools(tools)
            + self.token_counter.count_messages(compression.messages)
        )

        # 兜底检查，防止估算误差或实现变更造成预算超限。
        if estimated_input_tokens > budget.input_budget:
            raise ValueError(
                "Built context exceeds input budget: "
                f"{estimated_input_tokens} > {budget.input_budget}"
            )

        return ContextBuildResult(
            messages=list(compression.messages),
            system_prompt=final_system_prompt,
            budget=budget,
            compression=compression,
            memory_tokens=actual_memory_tokens,
            estimated_input_tokens=estimated_input_tokens,
        )
