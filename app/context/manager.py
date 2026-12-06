from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from app.context.builder import ContextBuildResult, ContextBuilder
from app.memory.manager import MemoryManager
from app.providers.schemas import ModelMessage, ToolDefinition


@dataclass(slots=True)
class ContextRequest:
    messages: Sequence[ModelMessage]
    system_prompt: str | None
    tools: Sequence[ToolDefinition] | None = None
    session_id: str | None = None
    tenant_id: str | None = None
    memory_query: str | None = None
    retrieve_memory: bool = True


class ContextManager:
    """
    Agent Runtime 的统一上下文管理入口。

    负责：
    1. 检索短期记忆。
    2. 检索长期记忆。
    3. 去重。
    4. 调用 ContextBuilder。
    
    
    现在把 Budget、Compressor、Builder、Memory Retrieval 组合起来。
    
    AgentLoop 不应该直接操作 TokenCounter，也不应该自己决定如何压缩历史。它只需要调用 ContextManager，拿到本次模型请求的上下文。
    """

    def __init__(
        self,
        *,
        builder: ContextBuilder,
        memory_manager: MemoryManager | None = None,
        memory_retrieval_limit: int = 5,
    ) -> None:
        self.builder = builder
        self.memory_manager = memory_manager
        self.memory_retrieval_limit = memory_retrieval_limit

    async def build(
        self,
        request: ContextRequest,
    ) -> ContextBuildResult:
        memories: list[str] = []

        if (
            self.memory_manager is not None
            and request.retrieve_memory
            and request.tenant_id
        ):
            # 当前 Session 的短期记忆。
            if request.session_id:
                short_term = await self.memory_manager.get_short_term(
                    request.session_id,
                    tenant_id=request.tenant_id,
                    limit=20,
                )

                memories.extend(
                    record.content for record in short_term
                )

            # 跨 Session 的长期记忆。
            if request.memory_query:
                long_term = (
                    await self.memory_manager.retrieve_long_term(
                        request.memory_query,
                        tenant_id=request.tenant_id,
                        limit=self.memory_retrieval_limit,
                    )
                )

                memories.extend(
                    record.content for record in long_term
                )

        # 去重，但保留首次出现的顺序。
        memories = list(dict.fromkeys(memories))

        return await self.builder.build(
            messages=request.messages,
            system_prompt=request.system_prompt,
            tools=request.tools,
            memories=memories,
        )