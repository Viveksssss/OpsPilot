import asyncio
import random

from app.core.config import get_settings
from app.providers.anthropic_provider import AnthropicProvider
from app.providers.base import BaseModelProvider
from app.providers.exceptions import ModelProviderError
from app.providers.openai_provider import OpenAIProvider
from app.providers.schemas import (
    ModelMessage,
    ModelResponse,
    ToolDefinition,
)

_PROVIDERS: dict[str, type[BaseModelProvider]] = {
    "anthropic": AnthropicProvider,
    "openai": OpenAIProvider,
}


class ModelGateway:
    def __init__(self):
        self.settings = get_settings()
        self._providers: dict[str, BaseModelProvider] = {}

    # def _get_provider(self, provider_name: str) -> BaseModelProvider:

    #     if provider_name in self._providers:
    #         return self._providers[provider_name]

    #     if provider_name == "anthropic":
    #         provider = AnthropicProvider()

    #     elif provider_name == "openai":
    #         provider = OpenAIProvider()

    #     else:
    #         raise ValueError(f"Unsupported model provider: {provider_name}")

    #     self._providers[provider_name] = provider

    #     return provider

    def _get_provider(self, name: str) -> BaseModelProvider:
        if name not in self._providers:
            cls = _PROVIDERS.get(name)
            if cls is None:
                raise ValueError(f"Unsupported model provider: {name}")
            self._providers[name] = cls()
        return self._providers[name]

    def _get_default_model(self, provider_name: str) -> str:

        if provider_name == "anthropic":
            return self.settings.anthropic_model

        if provider_name == "openai":
            return self.settings.openai_model

        raise ValueError(f"Unsupported model provider: {provider_name}")

    async def complete(
        self,
        *,
        messages: list[ModelMessage],
        model: str | None = None,
        provider: str | None = None,
        tools: list[ToolDefinition] | None = None,
        system_prompt: str | None = None,
        max_tokens: int = 4096,
        temperature: float | None = None,
    ) -> ModelResponse:

        provider_name = provider or self.settings.model_provider

        selected_model = model or self._get_default_model(provider_name)

        selected_provider = self._get_provider(provider_name)

        max_retries = self.settings.model_max_retries

        for attempt in range(max_retries + 1):

            try:
                return await selected_provider.complete(
                    model=selected_model,
                    messages=messages,
                    tools=tools,
                    system_prompt=system_prompt,
                    max_tokens=max_tokens,
                    temperature=temperature,
                )

            except ModelProviderError as exc:

                # 不可重试的异常，直接交给上层。
                if not exc.retryable:
                    raise

                # 最后一次请求失败，不再重试。
                if attempt >= max_retries:
                    raise

                # 指数退避 + 随机抖动。
                delay = min(2**attempt, 8)
                delay += random.uniform(0, 0.3)

                await asyncio.sleep(delay)

        raise RuntimeError("Unreachable model gateway state")

    async def close(self) -> None:

        providers = list(self._providers.values())

        if not providers:
            return

        results = await asyncio.gather(
            *(provider.close() for provider in providers),
            return_exceptions=True,
        )

        errors = [result for result in results if isinstance(result, Exception)]

        self._providers.clear()

        if errors:
            raise RuntimeError(
                f"Failed to close {len(errors)} model provider(s)"
            ) from errors[0]
