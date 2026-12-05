from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any
from uuid import uuid4

from app.providers.schemas import (
    ModelMessage,
    StopReason,
    TokenUsage,
)


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


class AgentStatus(str, Enum):
    CREATED = "created"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"
    LIMIT_REACHED = "limit_reached"
    PAUSED = "paused"


class AgentEventType(str, Enum):
    TASK_STARTED = "task_started"
    MODEL_REQUESTED = "model_requested"
    MODEL_RESPONDED = "model_responded"
    TOOL_REQUESTED = "tool_requested"
    TOOL_COMPLETED = "tool_completed"
    TOOL_FAILED = "tool_failed"
    TASK_COMPLETED = "task_completed"
    TASK_FAILED = "task_failed"
    TASK_CANCELLED = "task_cancelled"
    LIMIT_REACHED = "limit_reached"


@dataclass(slots=True)
class AgentEvent:
    event_type: AgentEventType
    task_id: str
    timestamp: datetime = field(default_factory=utc_now)
    data: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class AgentState:

    # 任务标识
    task_id: str = field(
        default_factory=lambda: str(uuid4())
    )

    # 会话标识
    session_id: str | None = None

    # 租户标识，后续使用
    tenant_id: str | None = None

    # 当前运行状态
    status: AgentStatus = AgentStatus.CREATED

    # 消息历史
    messages: list[ModelMessage] = field(
        default_factory=list
    )

    # 执行统计
    step_count: int = 0
    tool_call_count: int = 0

    # Token 统计
    usage: TokenUsage = field(
        default_factory=TokenUsage
    )

    # 停止原因
    stop_reason: StopReason | None = None

    # 最终输出
    final_answer: str | None = None

    # 错误信息
    error: str | None = None

    # 时间信息
    created_at: datetime = field(default_factory=utc_now)
    started_at: datetime | None = None
    finished_at: datetime | None = None

    # 事件记录
    events: list[AgentEvent] = field(
        default_factory=list
    )

    def add_event(
        self,
        event_type: AgentEventType,
        **data: Any,
    ) -> None:

        self.events.append(
            AgentEvent(
                event_type=event_type,
                task_id=self.task_id,
                data=data,
            )
        )

    def add_usage(self, usage: TokenUsage) -> None:

        self.usage.input_tokens += usage.input_tokens
        self.usage.output_tokens += usage.output_tokens

    @property
    def total_tokens(self) -> int:
        return self.usage.total_tokens

    @property
    def duration_seconds(self) -> float | None:

        if self.started_at is None:
            return None

        end = self.finished_at or utc_now()

        return (end - self.started_at).total_seconds()