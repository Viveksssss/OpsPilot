import json
from typing import Any

from anthropic import (
    AsyncAnthropic,
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    AuthenticationError,
    BadRequestError,
    RateLimitError,
)

from app.core.config import get_settings
from app.providers.base import BaseModelProvider
from app.providers.exceptions import (
    ModelAuthenticationError,
    ModelBadRequestError,
    ModelProviderError,
    ModelRateLimitError,
    ModelTimeoutError,
    ModelUnavailableError,
    ModelResponseError,
)
from app.providers.schemas import (
    MessageRole,
    ModelMessage,
    ModelResponse,
    StopReason,
    TokenUsage,
    ToolCall,
    ToolDefinition,
)


class AnthropicProvider(BaseModelProvider):

    def __init__(self):
        settings = get_settings()

        if not settings.anthropic_api_key:
            raise ValueError(
                "OPSPILOT_ANTHROPIC_API_KEY is required " "when using AnthropicProvider"
            )

        client_options: dict[str, Any] = {
            "api_key": settings.anthropic_api_key,
            "timeout": settings.model_timeout,
            "max_retries": 0,
        }

        if settings.anthropic_base_url:
            client_options["base_url"] = settings.anthropic_base_url

        self.client = AsyncAnthropic(**client_options)

    @staticmethod
    def _convert_tools(
        tools: list[ToolDefinition] | None,
    ) -> list[dict[str, Any]] | None:

        if not tools:
            return None

        return [
            {
                "name": tool.name,
                "description": tool.description,
                "input_schema": tool.parameters,
            }
            for tool in tools
        ]

    @staticmethod
    def _convert_messages(
        messages: list[ModelMessage],
    ) -> tuple[str | None, list[dict[str, Any]]]:

        system_parts: list[str] = []
        result: list[dict[str, Any]] = []

        for message in messages:

            if message.role == MessageRole.SYSTEM:
                if message.content:
                    system_parts.append(message.content)
                continue

            if message.role == MessageRole.USER:
                result.append(
                    {
                        "role": "user",
                        "content": message.content,
                    }
                )
                continue

            if message.role == MessageRole.ASSISTANT:

                blocks: list[dict[str, Any]] = []

                if message.content:
                    blocks.append(
                        {
                            "type": "text",
                            "text": message.content,
                        }
                    )

                for call in message.tool_calls:
                    blocks.append(
                        {
                            "type": "tool_use",
                            "id": call.id,
                            "name": call.name,
                            "input": call.arguments,
                        }
                    )

                if blocks:
                    result.append(
                        {
                            "role": "assistant",
                            "content": blocks,
                        }
                    )

                continue

            if message.role == MessageRole.TOOL:

                if not message.tool_call_id:
                    raise ValueError("Tool message requires tool_call_id")

                # Anthropic 的 tool_result 必须放在 user message 中。
                tool_result = {
                    "type": "tool_result",
                    "tool_use_id": message.tool_call_id,
                    "content": message.content,
                }

                # 连续的工具结果合并到一个 user message。
                if (
                    result
                    and result[-1]["role"] == "user"
                    and isinstance(result[-1]["content"], list)
                    and all(
                        item.get("type") == "tool_result"
                        for item in result[-1]["content"]
                    )
                ):
                    result[-1]["content"].append(tool_result)
                else:
                    result.append(
                        {
                            "role": "user",
                            "content": [tool_result],
                        }
                    )

        system = "\n\n".join(system_parts) or None

        return system, result

    @staticmethod
    def _map_stop_reason(reason: str | None) -> StopReason:

        mapping = {
            "end_turn": StopReason.END_TURN,
            "tool_use": StopReason.TOOL_USE,
            "max_tokens": StopReason.MAX_TOKENS,
            "stop_sequence": StopReason.STOP_SEQUENCE,
            "pause_turn": StopReason.PAUSE_TURN,
            "refusal": StopReason.REFUSAL,
            "model_context_window_exceeded": StopReason.CONTEXT_WINDOW_EXCEEDED,
        }

        return mapping.get(reason or "", StopReason.UNKNOWN)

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

        system, converted_messages = self._convert_messages(messages)

        if system_prompt:
            system = f"{system}\n\n{system_prompt}" if system else system_prompt

        request: dict[str, Any] = {
            "model": model,
            "max_tokens": max_tokens,
            "messages": converted_messages,
        }

        if system:
            request["system"] = system

        converted_tools = self._convert_tools(tools)

        if converted_tools:
            request["tools"] = converted_tools

        if temperature is not None:
            request["temperature"] = temperature

        try:
            response = await self.client.messages.create(**request)

        except AuthenticationError as exc:
            raise ModelAuthenticationError(
                str(exc),
                provider="anthropic",
                status_code=exc.status_code,
            ) from exc

        except RateLimitError as exc:
            raise ModelRateLimitError(
                str(exc),
                provider="anthropic",
                retryable=True,
                status_code=exc.status_code,
            ) from exc

        except APITimeoutError as exc:
            raise ModelTimeoutError(
                str(exc),
                provider="anthropic",
                retryable=True,
                status_code=None,
            ) from exc

        except APIConnectionError as exc:
            raise ModelUnavailableError(
                str(exc),
                provider="anthropic",
                retryable=True,
            ) from exc

        except BadRequestError as exc:
            raise ModelBadRequestError(
                str(exc),
                provider="anthropic",
                status_code=exc.status_code,
            ) from exc

        except APIStatusError as exc:
            raise ModelProviderError(
                str(exc),
                provider="anthropic",
                retryable=exc.status_code >= 500,
                status_code=exc.status_code,
            ) from exc

        content_parts: list[str] = []
        tool_calls: list[ToolCall] = []

        for block in response.content:

            if block.type == "text":
                content_parts.append(block.text)

            elif block.type == "tool_use":
                tool_calls.append(
                    ToolCall(
                        id=block.id,
                        name=block.name,
                        arguments=block.input,
                    )
                )

        usage = TokenUsage(
            input_tokens=response.usage.input_tokens,
            output_tokens=response.usage.output_tokens,
        )

        return ModelResponse(
            content="".join(content_parts),
            tool_calls=tool_calls,
            stop_reason=self._map_stop_reason(response.stop_reason),
            usage=usage,
            raw=response,
        )

    async def close(self) -> None:
        await self.client.close()
