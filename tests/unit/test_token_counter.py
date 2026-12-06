from app.context.token_counter import TokenCounter
from app.providers.schemas import (
    MessageRole,
    ModelMessage,
    ToolCall,
    ToolDefinition,
)


def test_count_empty_text():
    counter = TokenCounter()

    assert counter.count_text("") == 0


def test_count_english_text():
    counter = TokenCounter()

    result = counter.count_text("hello world")

    assert result > 0


def test_count_chinese_text():
    counter = TokenCounter()

    result = counter.count_text("数据库连接超时")

    assert result == 7


def test_count_json():
    counter = TokenCounter()

    result = counter.count_json(
        {
            "keyword": "database timeout",
            "limit": 10,
        }
    )

    assert result > 0


def test_count_simple_message():
    counter = TokenCounter()

    message = ModelMessage(
        role=MessageRole.USER,
        content="数据库连接超时",
    )

    result = counter.count_message(message)

    assert result > 0


def test_count_message_with_tool_call():
    counter = TokenCounter()

    message = ModelMessage(
        role=MessageRole.ASSISTANT,
        content="Searching logs.",
        tool_calls=[
            ToolCall(
                id="call-001",
                name="search_logs",
                arguments={
                    "keyword": "database timeout",
                    "limit": 10,
                },
            )
        ],
    )

    result = counter.count_message(message)

    assert result > counter.count_text("Searching logs.")


def test_count_tools():
    counter = TokenCounter()

    tools = [
        ToolDefinition(
            name="search_logs",
            description="Search operational logs",
            parameters={
                "type": "object",
                "properties": {
                    "keyword": {
                        "type": "string",
                    }
                },
            },
        )
    ]

    result = counter.count_tools(tools)

    assert result > 0


def test_estimate_complete_request():
    counter = TokenCounter()

    messages = [
        ModelMessage(
            role=MessageRole.USER,
            content="Investigate database timeout",
        )
    ]

    tools = [
        ToolDefinition(
            name="search_logs",
            description="Search operational logs",
            parameters={
                "type": "object",
                "properties": {},
            },
        )
    ]

    result = counter.estimate_request_tokens(
        messages=messages,
        tools=tools,
        system_prompt="You are an SRE Agent.",
    )

    assert result > 0
