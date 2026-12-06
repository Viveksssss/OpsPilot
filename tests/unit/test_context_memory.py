import pytest

from app.context.budget import ContextBudgetManager
from app.context.builder import ContextBuilder
from app.context.compressor import ContextCompressor
from app.context.manager import ContextManager, ContextRequest
from app.context.token_counter import TokenCounter
from app.memory.base import MemoryRecord, MemoryType
from app.memory.long_term import InMemoryLongTermStore
from app.memory.manager import MemoryManager
from app.memory.short_term import ShortTermMemory
from app.providers.schemas import (
    MessageRole,
    ModelMessage,
    ToolCall,
    ToolDefinition,
)


def make_message(role, content, tool_calls=None, tool_call_id=None):
    return ModelMessage(
        role=role,
        content=content,
        tool_calls=tool_calls or [],
        tool_call_id=tool_call_id,
    )


def make_builder(
    *,
    context_window=4096,
    max_output_tokens=512,
):
    counter = TokenCounter()

    budget_manager = ContextBudgetManager(
        context_window=context_window,
        max_output_tokens=max_output_tokens,
        safety_margin=128,
        memory_ratio=0.15,
    )

    compressor = ContextCompressor(
        token_counter=counter,
    )

    return ContextBuilder(
        token_counter=counter,
        budget_manager=budget_manager,
        compressor=compressor,
    )


def test_budget_allocation():
    manager = ContextBudgetManager(
        context_window=10000,
        max_output_tokens=1000,
        safety_margin=500,
        memory_ratio=0.2,
    )

    budget = manager.allocate(
        system_tokens=500,
        tool_tokens=500,
    )

    assert budget.input_budget == 8500
    assert budget.system_tokens == 500
    assert budget.tool_tokens == 500
    assert budget.memory_tokens == 1700
    assert budget.history_tokens == 5800
    assert budget.is_valid


def test_budget_rejects_invalid_configuration():
    with pytest.raises(ValueError):
        ContextBudgetManager(
            context_window=1000,
            max_output_tokens=1000,
            safety_margin=100,
        )


def test_budget_rejects_system_and_tools_overflow():
    manager = ContextBudgetManager(
        context_window=1000,
        max_output_tokens=200,
        safety_margin=100,
    )

    with pytest.raises(ValueError):
        manager.allocate(
            system_tokens=500,
            tool_tokens=500,
        )


@pytest.mark.asyncio
async def test_compressor_keeps_messages_when_under_budget():
    counter = TokenCounter()
    compressor = ContextCompressor(
        token_counter=counter,
    )

    messages = [
        make_message(MessageRole.USER, "hello"),
        make_message(MessageRole.ASSISTANT, "hi"),
    ]

    result = await compressor.compress(
        messages,
        max_tokens=1000,
    )

    assert result.compressed is False
    assert result.messages == messages
    assert result.summary is None


@pytest.mark.asyncio
async def test_compressor_keeps_tool_call_and_result_together():
    counter = TokenCounter()
    compressor = ContextCompressor(
        token_counter=counter,
    )

    old_message = make_message(
        MessageRole.USER,
        "old history " * 30,
    )

    assistant_tool_call = make_message(
        MessageRole.ASSISTANT,
        "",
        tool_calls=[
            ToolCall(
                id="call-001",
                name="search_logs",
                arguments={"keyword": "database timeout"},
            )
        ],
    )

    tool_result = make_message(
        MessageRole.TOOL,
        '{"found": true}',
        tool_call_id="call-001",
    )

    latest_message = make_message(
        MessageRole.USER,
        "What caused the timeout?",
    )

    messages = [
        old_message,
        assistant_tool_call,
        tool_result,
        latest_message,
    ]

    required_tokens = counter.count_messages(
        [
            assistant_tool_call,
            tool_result,
            latest_message,
        ]
    )

    result = await compressor.compress(
        messages,
        max_tokens=required_tokens,
    )

    assert old_message not in result.messages
    assert assistant_tool_call in result.messages
    assert tool_result in result.messages
    assert latest_message in result.messages

    # 原始历史没有被修改。
    assert len(messages) == 4


@pytest.mark.asyncio
async def test_builder_respects_input_budget():
    builder = make_builder(
        context_window=4096,
        max_output_tokens=512,
    )

    messages = [
        make_message(
            MessageRole.USER,
            "Investigate database connection timeout.",
        )
    ]

    result = await builder.build(
        messages=messages,
        system_prompt="You are an SRE Agent.",
        tools=[
            ToolDefinition(
                name="search_logs",
                description="Search operational logs",
                parameters={
                    "type": "object",
                    "properties": {"keyword": {"type": "string"}},
                },
            )
        ],
        memories=[
            "The order service uses PostgreSQL.",
        ],
    )

    assert result.estimated_input_tokens <= result.budget.input_budget
    assert result.messages == messages
    assert "Retrieved Memory" in (result.system_prompt or "")


@pytest.mark.asyncio
async def test_builder_does_not_modify_original_messages():
    builder = make_builder()

    messages = [
        make_message(MessageRole.USER, "first"),
        make_message(MessageRole.ASSISTANT, "second"),
    ]

    original_copy = list(messages)

    await builder.build(
        messages=messages,
        system_prompt="You are an SRE Agent.",
    )

    assert messages == original_copy


@pytest.mark.asyncio
async def test_short_term_memory_is_tenant_isolated():
    memory = ShortTermMemory(max_items_per_session=10)

    await memory.add(
        MemoryRecord(
            content="Current task is investigating order service.",
            tenant_id="tenant-a",
            session_id="session-001",
        )
    )

    result_a = await memory.get_session(
        "session-001",
        tenant_id="tenant-a",
    )

    result_b = await memory.get_session(
        "session-001",
        tenant_id="tenant-b",
    )

    assert len(result_a) == 1
    assert len(result_b) == 0


@pytest.mark.asyncio
async def test_short_term_memory_enforces_capacity():
    memory = ShortTermMemory(max_items_per_session=2)

    for index in range(3):
        await memory.add(
            MemoryRecord(
                content=f"memory {index}",
                tenant_id="tenant-a",
                session_id="session-001",
            )
        )

    result = await memory.get_session(
        "session-001",
        tenant_id="tenant-a",
    )

    assert len(result) == 2
    assert result[0].content == "memory 1"
    assert result[1].content == "memory 2"


@pytest.mark.asyncio
async def test_long_term_memory_search():
    store = InMemoryLongTermStore()

    await store.add(
        MemoryRecord(
            content="order-service PostgreSQL connection pool exhausted",
            tenant_id="tenant-a",
            memory_type=MemoryType.INCIDENT,
            importance=0.9,
        )
    )

    await store.add(
        MemoryRecord(
            content="Redis cache key expiration configuration",
            tenant_id="tenant-a",
        )
    )

    result = await store.search(
        "PostgreSQL connection pool",
        tenant_id="tenant-a",
        limit=5,
    )

    assert len(result) >= 1
    assert "PostgreSQL" in result[0].content


@pytest.mark.asyncio
async def test_long_term_memory_tenant_isolation():
    store = InMemoryLongTermStore()

    await store.add(
        MemoryRecord(
            content="database connection timeout",
            tenant_id="tenant-a",
        )
    )

    result = await store.search(
        "database connection timeout",
        tenant_id="tenant-b",
    )

    assert result == []


@pytest.mark.asyncio
async def test_memory_manager_remember():
    manager = MemoryManager(
        short_term=ShortTermMemory(),
        long_term=InMemoryLongTermStore(),
    )

    record = await manager.remember(
        "The order service uses PostgreSQL.",
        tenant_id="tenant-a",
        importance=0.8,
    )

    assert record.tenant_id == "tenant-a"
    assert record.importance == 0.8

    results = await manager.retrieve_long_term(
        "PostgreSQL",
        tenant_id="tenant-a",
    )

    assert len(results) == 1


@pytest.mark.asyncio
async def test_context_manager_injects_retrieved_memory():
    memory_manager = MemoryManager(
        short_term=ShortTermMemory(),
        long_term=InMemoryLongTermStore(),
    )

    await memory_manager.remember(
        "The order service uses PostgreSQL.",
        tenant_id="tenant-a",
    )

    context_manager = ContextManager(
        builder=make_builder(),
        memory_manager=memory_manager,
    )

    result = await context_manager.build(
        ContextRequest(
            messages=[
                make_message(
                    MessageRole.USER,
                    "Investigate PostgreSQL timeout.",
                )
            ],
            system_prompt="You are an SRE Agent.",
            tenant_id="tenant-a",
            session_id="session-001",
            memory_query="PostgreSQL timeout",
        )
    )

    assert "Retrieved Memory" in (result.system_prompt or "")
    assert "PostgreSQL" in (result.system_prompt or "")
