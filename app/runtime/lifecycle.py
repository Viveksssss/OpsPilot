from datetime import datetime, timezone

from app.runtime.state import (
    AgentEventType,
    AgentState,
    AgentStatus,
)


class AgentLifecycle:

    TERMINAL_STATUSES = {
        AgentStatus.COMPLETED,
        AgentStatus.FAILED,
        AgentStatus.CANCELLED,
        AgentStatus.LIMIT_REACHED,
    }

    def start(self, state: AgentState) -> None:

        if state.status != AgentStatus.CREATED:
            raise RuntimeError(
                f"Cannot start task from status: {state.status}"
            )

        state.status = AgentStatus.RUNNING
        state.started_at = datetime.now(timezone.utc)

        state.add_event(
            AgentEventType.TASK_STARTED,
        )

    def complete(self, state: AgentState) -> None:

        self._finish(state, AgentStatus.COMPLETED)

        state.add_event(
            AgentEventType.TASK_COMPLETED,
        )

    def fail(
        self,
        state: AgentState,
        error: str,
    ) -> None:

        state.error = error

        self._finish(state, AgentStatus.FAILED)

        state.add_event(
            AgentEventType.TASK_FAILED,
            error=error,
        )

    def cancel(self, state: AgentState) -> None:

        self._finish(state, AgentStatus.CANCELLED)

        state.add_event(
            AgentEventType.TASK_CANCELLED,
        )

    def limit_reached(
        self,
        state: AgentState,
        reason: str,
    ) -> None:

        state.error = reason

        self._finish(state, AgentStatus.LIMIT_REACHED)

        state.add_event(
            AgentEventType.LIMIT_REACHED,
            reason=reason,
        )

    def pause(self, state: AgentState) -> None:

        self._finish(state, AgentStatus.PAUSED)

    def _finish(
        self,
        state: AgentState,
        status: AgentStatus,
    ) -> None:

        if state.status != AgentStatus.RUNNING:
            raise RuntimeError(
                f"Cannot finish task from status: {state.status}"
            )

        state.status = status
        state.finished_at = datetime.now(timezone.utc)