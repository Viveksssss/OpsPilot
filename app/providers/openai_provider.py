import json
from typing import Any

from openai import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    AsyncOpenAI,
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
    ModelResponseError,
    ModelTimeoutError,
    ModelUnavailableError,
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


class OpenAIProvider(BaseModelProvider):

    def __init__(self):
        settings = get_settings()

        if not settings.openai_api_key:
            raise ValueError(
                "OPSPILOT_OPENAI_API_KEY is required "
                "when using OpenAIProvider"
            )

        self.client = AsyncOpenAI(
            api_key=settings.openai_api_key,
            base_url=settings.openai_base_url,
            timeout=settings.model_timeout,
            max_retries=0,
        )

    @staticmethod
    def _convert_tools(
        tools: list[ToolDefinition] | None,
    ) -> list[dict[str, Any]] | None:

        if not tools:
            return None

        return [
            {
                "type": "function",
                "function": {
                    "name": tool.name,
                    "description": tool.description,
                    "parameters": tool.parameters,
                },
            }
            for tool in tools
        ]

    @staticmethod
    def _convert_messages(
        messages: list[ModelMessage],
    ) -> list[dict[str, Any]]:

        result: list[dict[str, Any]] = []

        for message in messages:

            if message.role == MessageRole.SYSTEM:
                result.append({
                    "role": "system",
                    "content": message.content,
                })

            elif message.role == MessageRole.USER:
                result.append({
                    "role": "user",
                    "content": message.content,
                })

            elif message.role == MessageRole.ASSISTANT:

                item: dict[str, Any] = {
                    "role": "assistant",
                    "content": message.content or None,
                }

                if message.tool_calls:
                    item["tool_calls"] = [
                        {
                            "id": call.id,
                            "type": "function",
                            "function": {
                                "name": call.name,
                                "arguments": json.dumps(
                                    call.arguments,
                                    ensure_ascii=False,
                                ),
                            },
                        }
                        for call in message.tool_calls
                    ]

                result.append(item)

            elif message.role == MessageRole.TOOL:

                if not message.tool_call_id:
                    raise ValueError(
                        "Tool message requires tool_call_id"
                    )

                result.append({
                    "role": "tool",
                    "tool_call_id": message.tool_call_id,
                    "content": message.content,
                })

        return result

    @staticmethod
    def _map_stop_reason(reason: str | None) -> StopReason:

        mapping = {
            "stop": StopReason.END_TURN,
            "tool_calls": StopReason.TOOL_USE,
            "length": StopReason.MAX_TOKENS,
            "content_filter": StopReason.REFUSAL,
        }

        return mapping.get(reason or "", StopReason.UNKNOWN)

    @staticmethod
    def _parse_arguments(raw: str) -> dict[str, Any]:

        try:
            parsed = json.loads(raw)

        except json.JSONDecodeError as exc:
            raise ModelResponseError(
                f"Invalid tool arguments JSON: {exc}",
                provider="openai",
            ) from exc

        if not isinstance(parsed, dict):
            raise ModelResponseError(
                "Tool arguments must be a JSON object",
                provider="openai",
            )

        return parsed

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

        converted_messages = self._convert_messages(messages)

        if system_prompt:
            converted_messages.insert(
                0,
                {
                    "role": "system",
                    "content": system_prompt,
                },
            )

        request: dict[str, Any] = {
            "model": model,
            "messages": converted_messages,
        }

        converted_tools = self._convert_tools(tools)

        if converted_tools:
            request["tools"] = converted_tools

        if temperature is not None:
            request["temperature"] = temperature

        # 不同 OpenAI-compatible 服务对 token 参数的支持可能不同。
        # 本阶段先使用 Chat Completions 常见参数。
        request["max_tokens"] = max_tokens

        try:
            response = await self.client.chat.completions.create(
                **request
            )

        except AuthenticationError as exc:
            raise ModelAuthenticationError(
                str(exc),
                provider="openai",
                status_code=exc.status_code,
            ) from exc

        except RateLimitError as exc:
            raise ModelRateLimitError(
                str(exc),
                provider="openai",
                retryable=True,
                status_code=exc.status_code,
            ) from exc

        except APITimeoutError as exc:
            raise ModelTimeoutError(
                str(exc),
                provider="openai",
                retryable=True,
            ) from exc

        except APIConnectionError as exc:
            raise ModelUnavailableError(
                str(exc),
                provider="openai",
                retryable=True,
            ) from exc

        except BadRequestError as exc:
            raise ModelBadRequestError(
                str(exc),
                provider="openai",
                status_code=exc.status_code,
            ) from exc

        except APIStatusError as exc:
            raise ModelProviderError(
                str(exc),
                provider="openai",
                retryable=exc.status_code >= 500,
                status_code=exc.status_code,
            ) from exc

        if not response.choices:
            raise ModelResponseError(
                "Model returned no choices",
                provider="openai",
            )

        choice = response.choices[0]
        message = choice.message

        tool_calls: list[ToolCall] = []

        for call in message.tool_calls or []:

            tool_calls.append(
                ToolCall(
                    id=call.id,
                    name=call.function.name,
                    arguments=self._parse_arguments(
                        call.function.arguments
                    ),
                )
            )

        usage = TokenUsage()

        if response.usage:
            usage = TokenUsage(
                input_tokens=response.usage.prompt_tokens,
                output_tokens=response.usage.completion_tokens,
            )

        return ModelResponse(
            content=message.content or "",
            tool_calls=tool_calls,
            stop_reason=self._map_stop_reason(choice.finish_reason),
            usage=usage,
            raw=response,
        )

    async def close(self) -> None:
        await self.client.close()