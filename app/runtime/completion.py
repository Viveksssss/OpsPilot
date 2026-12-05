from enum import StrEnum

from app.providers.schemas import (
    ModelResponse,
    StopReason,
)


class CompletionDecision(StrEnum):
    CONTINUE = "continue"
    COMPLETED = "completed"
    PAUSED = "paused"
    INCOMPLETE = "incomplete"


class CompletionChecker:

    def check(
        self,
        response: ModelResponse,
    ) -> CompletionDecision:

        # 有工具调用，说明 Agent 还需要执行下一步。
        if response.tool_calls:
            return CompletionDecision.CONTINUE

        if response.stop_reason in {
            StopReason.END_TURN,
            StopReason.STOP_SEQUENCE,
            StopReason.REFUSAL,
        }:
            return CompletionDecision.COMPLETED

        if response.stop_reason == StopReason.PAUSE_TURN:
            return CompletionDecision.PAUSED

        # MAX_TOKENS、UNKNOWN 等不能直接认定任务完成。
        return CompletionDecision.INCOMPLETE