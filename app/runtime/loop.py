from __future__ import annotations

import asyncio
from typing import Any

from app.providers.base import BaseModelProvider
from app.providers.gateway import ModelGateway
from app.providers.schemas import (
    MessageRole,
    ModelMessage,
    StopReason,
    ToolDefinition,
)

from app.runtime.completion import (
    CompletionChecker,
    CompletionDecision,
)
from app.runtime.lifecycle import AgentLifecycle
from app.runtime.limits import RuntimeLimits
from app.runtime.state import (
    AgentEventType,
    AgentState,
    AgentStatus,
)


from dataclasses import dataclass
from typing import Protocol

from app.providers.schemas import ToolCall


@dataclass(slots=True)
class ToolExecutionResult:
    success: bool
    content: str
    error: str | None = None


class ToolExecutorProtocol(Protocol):

    async def execute(
        self,
        *,
        call: ToolCall,
        task_id: str,
        tenant_id: str | None = None,
    ) -> ToolExecutionResult: ...


class AgentLoop:

    def __init__(
        self,
        *,
        gateway: ModelGateway,
        limits: RuntimeLimits | None = None,
        lifecycle: AgentLifecycle | None = None,
        completion_checker: CompletionChecker | None = None,
        tool_executor: ToolExecutorProtocol | None = None,
        model: str | None = None,
        provider: str | None = None,
    ):

        self.gateway = gateway

        self.limits = limits or RuntimeLimits()
        self.limits.validate()

        self.lifecycle = lifecycle or AgentLifecycle()

        self.completion_checker = completion_checker or CompletionChecker()

        self.tool_executor = tool_executor

        self.model = model
        self.provider = provider

    async def run(
        self,
        state: AgentState,
        *,
        tools: list[ToolDefinition] | None = None,
        system_prompt: str | None = None,
    ) -> AgentState:

        self.lifecycle.start(state)

        try:
            async with asyncio.timeout(self.limits.max_duration_seconds):
                await self._run_loop(
                    state,
                    tools=tools,
                    system_prompt=system_prompt,
                )

        except TimeoutError:
            self.lifecycle.limit_reached(
                state,
                "Agent execution exceeded max_duration_seconds",
            )

        except asyncio.CancelledError:
            self.lifecycle.cancel(state)
            raise

        except Exception as exc:
            self.lifecycle.fail(
                state,
                f"{type(exc).__name__}: {exc}",
            )

        return state

    async def _run_loop(
        self,
        state: AgentState,
        *,
        tools: list[ToolDefinition] | None,
        system_prompt: str | None,
    ) -> None:

        available_tools = tools or []

        while True:

            # 1. 检查模型调用次数。
            if state.step_count >= self.limits.max_steps:
                self.lifecycle.limit_reached(
                    state,
                    "Maximum Agent steps reached",
                )
                return

            # 2. 检查 Token 预算。
            if state.total_tokens >= self.limits.max_total_tokens:
                self.lifecycle.limit_reached(
                    state,
                    "Maximum token budget reached",
                )
                return

            state.step_count += 1

            state.add_event(
                AgentEventType.MODEL_REQUESTED,
                step=state.step_count,
            )

            # 3. 调用统一 Model Gateway。
            response = await self.gateway.complete(
                messages=state.messages,
                model=self.model,
                provider=self.provider,
                tools=available_tools,
                system_prompt=system_prompt,
                max_tokens=min(
                    self.limits.max_output_tokens,
                    self.limits.max_total_tokens - state.total_tokens,
                ),
            )

            # 4. 累计 Token 使用量。
            state.add_usage(response.usage)
            state.stop_reason = response.stop_reason

            state.add_event(
                AgentEventType.MODEL_RESPONDED,
                step=state.step_count,
                stop_reason=response.stop_reason.value,
                tool_call_count=len(response.tool_calls),
                input_tokens=response.usage.input_tokens,
                output_tokens=response.usage.output_tokens,
            )

            # 5. 把模型响应追加到消息历史。
            state.messages.append(
                ModelMessage(
                    role=MessageRole.ASSISTANT,
                    content=response.content,
                    tool_calls=response.tool_calls,
                )
            )

            # 6. 判断是否完成。
            decision = self.completion_checker.check(response)

            if decision == CompletionDecision.COMPLETED:

                state.final_answer = response.content

                self.lifecycle.complete(state)
                return

            if decision == CompletionDecision.PAUSED:

                state.final_answer = response.content

                self.lifecycle.pause(state)
                return

            if decision == CompletionDecision.INCOMPLETE:

                self.lifecycle.limit_reached(
                    state,
                    f"Model stopped without completing: "
                    f"{response.stop_reason.value}",
                )
                return

            # 7. 模型要求调用工具。
            if decision == CompletionDecision.CONTINUE:

                if not response.tool_calls:
                    self.lifecycle.fail(
                        state,
                        "Completion checker returned CONTINUE " "without tool calls",
                    )
                    return

                # 8. 执行工具调用。
                should_stop = await self._execute_tool_calls(
                    state,
                    response.tool_calls,
                )

                if should_stop:
                    return

                # 9. 工具结果已写入 messages，进入下一轮。
                continue

    async def _execute_tool_calls(
        self,
        state: AgentState,
        tool_calls: list[ToolCall],
    ) -> bool:

        for call in tool_calls:

            # 工具调用总量限制。
            if state.tool_call_count >= self.limits.max_tool_calls:

                self.lifecycle.limit_reached(
                    state,
                    "Maximum tool calls reached",
                )
                return True

            state.tool_call_count += 1

            state.add_event(
                AgentEventType.TOOL_REQUESTED,
                tool_name=call.name,
                tool_call_id=call.id,
            )

            # 尚未接入 Tool System。
            if self.tool_executor is None:

                result = ToolExecutionResult(
                    success=False,
                    content="",
                    error="Tool executor is not configured",
                )

            else:

                try:
                    result = await self.tool_executor.execute(
                        call=call,
                        task_id=state.task_id,
                        tenant_id=state.tenant_id,
                    )

                except asyncio.CancelledError:
                    raise

                except Exception as exc:

                    result = ToolExecutionResult(
                        success=False,
                        content="",
                        error=f"{type(exc).__name__}: {exc}",
                    )

            # 工具错误也写入历史，让模型有机会自行恢复。
            if result.success:

                state.add_event(
                    AgentEventType.TOOL_COMPLETED,
                    tool_name=call.name,
                    tool_call_id=call.id,
                )

                tool_content = result.content

            else:

                state.add_event(
                    AgentEventType.TOOL_FAILED,
                    tool_name=call.name,
                    tool_call_id=call.id,
                    error=result.error,
                )

                tool_content = f"Tool execution failed: {result.error}"

            state.messages.append(
                ModelMessage(
                    role=MessageRole.TOOL,
                    tool_call_id=call.id,
                    name=call.name,
                    content=tool_content,
                )
            )

        return False
