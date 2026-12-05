import pytest

from app.providers.schemas import (
    MessageRole,
    ModelResponse,
    StopReason,
    TokenUsage,
    ToolCall,
    ToolDefinition,
)
from app.runtime.engine import AgentEngine
from app.runtime.limits import RuntimeLimits
from app.runtime.loop import ToolExecutionResult
from app.runtime.state import AgentStatus


class FakeGateway:

    def __init__(self, responses: list[ModelResponse]):
        self.responses = responses
        self.calls = []

    async def complete(self, **kwargs):

        snapshot = {
            **kwargs,
            "messages": list(kwargs["messages"]),
        }

        self.calls.append(snapshot)

        if not self.responses:
            raise RuntimeError("No fake response available")

        return self.responses.pop(0)


class FakeToolExecutor:

    def __init__(self):
        self.calls = []

    async def execute(
        self,
        *,
        call,
        task_id,
        tenant_id=None,
    ):

        self.calls.append(
            {
                "name": call.name,
                "arguments": call.arguments,
                "task_id": task_id,
                "tenant_id": tenant_id,
            }
        )

        return ToolExecutionResult(
            success=True,
            content="发现 3 条数据库连接超时日志",
        )


def make_response(
    content: str,
    stop_reason: StopReason,
    tool_calls=None,
):

    return ModelResponse(
        content=content,
        tool_calls=tool_calls or [],
        stop_reason=stop_reason,
        usage=TokenUsage(
            input_tokens=100,
            output_tokens=50,
        ),
    )


@pytest.mark.asyncio
async def test_agent_normal_completion():

    gateway = FakeGateway(
        [
            make_response(
                "当前没有发现异常。",
                StopReason.END_TURN,
            )
        ]
    )

    engine = AgentEngine(gateway=gateway)  # type: ignore

    state = await engine.run("检查 order-service 的状态")

    assert state.status == AgentStatus.COMPLETED
    assert state.final_answer == "当前没有发现异常。"
    assert state.step_count == 1
    assert state.total_tokens == 150


@pytest.mark.asyncio
async def test_agent_tool_call_and_continue():

    gateway = FakeGateway(
        [
            make_response(
                "我先检查日志。",
                StopReason.TOOL_USE,
                [
                    ToolCall(
                        id="call_001",
                        name="query_logs",
                        arguments={
                            "service_name": "order-service",
                        },
                    )
                ],
            ),
            make_response(
                "发现数据库连接超时，需要继续排查连接池。",
                StopReason.END_TURN,
            ),
        ]
    )

    executor = FakeToolExecutor()

    tools = [
        ToolDefinition(
            name="query_logs",
            description="查询服务日志",
            parameters={
                "type": "object",
                "properties": {
                    "service_name": {
                        "type": "string",
                    }
                },
                "required": ["service_name"],
            },
        )
    ]

    engine = AgentEngine(
        gateway=gateway,  # pyright: ignore[reportArgumentType]
        tool_executor=executor,
    )

    state = await engine.run(
        "分析 order-service 的异常",
        session_id="session_001",
        tenant_id="tenant_001",
        tools=tools,
    )

    assert state.status == AgentStatus.COMPLETED
    assert state.step_count == 2
    assert state.tool_call_count == 1

    assert len(executor.calls) == 1
    assert executor.calls[0]["name"] == "query_logs"

    # 用户、Assistant 工具调用、Tool 结果、
    # Assistant 最终回复。
    assert len(state.messages) == 4

    assert state.messages[2].role == MessageRole.TOOL
    assert state.messages[2].tool_call_id == "call_001"

    # 第二轮请求应该包含上一轮工具结果。
    second_request_messages = gateway.calls[1]["messages"]

    assert second_request_messages[-1].role == MessageRole.TOOL
    assert second_request_messages[-1].content == "发现 3 条数据库连接超时日志"


@pytest.mark.asyncio
async def test_agent_max_steps_limit():

    gateway = FakeGateway(
        [
            make_response(
                "继续查询。",
                StopReason.TOOL_USE,
                [
                    ToolCall(
                        id="call_001",
                        name="query_logs",
                        arguments={},
                    )
                ],
            ),
        ]
    )

    executor = FakeToolExecutor()

    engine = AgentEngine(
        gateway=gateway,  # type: ignore
        tool_executor=executor,
        limits=RuntimeLimits(
            max_steps=1,
            max_tool_calls=10,
        ),
    )

    state = await engine.run("分析服务异常")

    assert state.status == AgentStatus.LIMIT_REACHED
    assert state.step_count == 1


@pytest.mark.asyncio
async def test_agent_tool_failure_is_returned_to_model():

    gateway = FakeGateway(
        [
            make_response(
                "我查询一下。",
                StopReason.TOOL_USE,
                [
                    ToolCall(
                        id="call_001",
                        name="query_logs",
                        arguments={},
                    )
                ],
            ),
            make_response(
                "日志查询失败，无法确定根因。",
                StopReason.END_TURN,
            ),
        ]
    )

    class FailedExecutor:

        async def execute(
            self,
            *,
            call,
            task_id,
            tenant_id=None,
        ):
            return ToolExecutionResult(
                success=False,
                content="",
                error="Elasticsearch connection timeout",
            )

    engine = AgentEngine(
        gateway=gateway,  # type: ignore
        tool_executor=FailedExecutor(),
    )

    state = await engine.run("分析服务异常")

    assert state.status == AgentStatus.COMPLETED

    tool_message = state.messages[2]

    assert tool_message.role == MessageRole.TOOL
    assert "Elasticsearch connection timeout" in tool_message.content
