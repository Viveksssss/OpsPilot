import asyncio

from app.providers import ModelGateway
from app.providers.schemas import (
    MessageRole,
    ModelMessage,
    ToolDefinition,
)


async def test_text_response(gateway: ModelGateway):

    print("\n========== Text Response ==========")

    messages = [
        ModelMessage(
            role=MessageRole.USER,
            content="请用一句话解释什么是 Agent。",
        )
    ]

    response = await gateway.complete(
        messages=messages,
        max_tokens=256,
    )

    print("Content:", response.content)
    print("Stop reason:", response.stop_reason)
    print("Input tokens:", response.usage.input_tokens)
    print("Output tokens:", response.usage.output_tokens)
    print("Total tokens:", response.usage.total_tokens)


async def test_tool_call(gateway: ModelGateway):

    print("\n========== Tool Call ==========")

    tools = [
        ToolDefinition(
            name="get_service_status",
            description="查询指定服务的运行状态",
            parameters={
                "type": "object",
                "properties": {
                    "service_name": {
                        "type": "string",
                        "description": "服务名称",
                    }
                },
                "required": ["service_name"],
            },
        )
    ]

    messages = [
        ModelMessage(
            role=MessageRole.USER,
            content="查询 order-service 的运行状态。",
        )
    ]

    response = await gateway.complete(
        messages=messages,
        tools=tools,
        max_tokens=512,
    )

    print("Content:", response.content)
    print("Stop reason:", response.stop_reason)

    for call in response.tool_calls:
        print("Tool ID:", call.id)
        print("Tool Name:", call.name)
        print("Tool Arguments:", call.arguments)


async def main():

    gateway = ModelGateway()

    try:
        await test_text_response(gateway)
        await test_tool_call(gateway)

    finally:
        await gateway.close()


if __name__ == "__main__":
    asyncio.run(main())