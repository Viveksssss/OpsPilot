import json

from app.providers.anthropic_provider import AnthropicProvider
from app.providers.openai_provider import OpenAIProvider
from app.providers.schemas import (
    MessageRole,
    ModelMessage,
    ToolCall,
)


def test_openai_tool_call_conversion():

    messages = [
        ModelMessage(
            role=MessageRole.ASSISTANT,
            content="我先查询服务状态。",
            tool_calls=[
                ToolCall(
                    id="call_001",
                    name="get_service_status",
                    arguments={
                        "service_name": "order-service",
                    },
                )
            ],
        ),
        ModelMessage(
            role=MessageRole.TOOL,
            tool_call_id="call_001",
            content="服务运行正常",
        ),
    ]

    result = OpenAIProvider._convert_messages(messages)

    assert result[0]["role"] == "assistant"
    assert result[0]["tool_calls"][0]["id"] == "call_001"

    arguments = result[0]["tool_calls"][0]["function"]["arguments"]

    assert json.loads(arguments) == {
        "service_name": "order-service",
    }

    assert result[1]["role"] == "tool"
    assert result[1]["tool_call_id"] == "call_001"


def test_anthropic_tool_result_conversion():

    messages = [
        ModelMessage(
            role=MessageRole.ASSISTANT,
            tool_calls=[
                ToolCall(
                    id="call_001",
                    name="get_service_status",
                    arguments={
                        "service_name": "order-service",
                    },
                )
            ],
        ),
        ModelMessage(
            role=MessageRole.TOOL,
            tool_call_id="call_001",
            content="服务运行正常",
        ),
    ]

    system, result = AnthropicProvider._convert_messages(messages)

    assert system is None

    assert result[0]["role"] == "assistant"
    assert result[0]["content"][0]["type"] == "tool_use"

    assert result[1]["role"] == "user"
    assert result[1]["content"][0]["type"] == "tool_result"
    assert result[1]["content"][0]["tool_use_id"] == "call_001"


def test_anthropic_multiple_tool_results_are_grouped():

    messages = [
        ModelMessage(
            role=MessageRole.ASSISTANT,
            tool_calls=[
                ToolCall(
                    id="call_001",
                    name="query_logs",
                    arguments={"service": "order-service"},
                ),
                ToolCall(
                    id="call_002",
                    name="query_metrics",
                    arguments={"service": "order-service"},
                ),
            ],
        ),
        ModelMessage(
            role=MessageRole.TOOL,
            tool_call_id="call_001",
            content="发现 3 条错误日志",
        ),
        ModelMessage(
            role=MessageRole.TOOL,
            tool_call_id="call_002",
            content="CPU 使用率 85%",
        ),
    ]

    _, result = AnthropicProvider._convert_messages(messages)

    assert len(result) == 2
    assert result[1]["role"] == "user"
    assert len(result[1]["content"]) == 2

    assert result[1]["content"][0]["tool_use_id"] == "call_001"
    assert result[1]["content"][1]["tool_use_id"] == "call_002"