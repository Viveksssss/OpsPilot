from abc import ABC, abstractmethod

from app.providers.schemas import (
    ModelMessage,
    ModelResponse,
    ToolDefinition,
)


class BaseModelProvider(ABC):

    @abstractmethod
    async def complete(
        self,
        *,
        model: str,
        messages: list[ModelMessage],
        tools: list[ToolDefinition] | None = None,
        system_prompt: str | None = None,
        max_tokens: int = 4096,
        temperature: float | None = None,
    ) -> ModelResponse:
        """
        统一模型调用接口。
        """
        raise NotImplementedError

    @abstractmethod
    async def close(self) -> None:
        """
        释放 Provider 持有的资源。
        """
        raise NotImplementedError
