from dataclasses import dataclass


@dataclass(slots=True)
class RuntimeLimits:

    # 最大执行步骤数
    max_steps: int = 30

    # 最大工具调用数量
    max_tool_calls: int = 100

    # 最大 Token 使用量
    max_total_tokens: int = 1000000

    # 最大执行时间，单位秒
    max_duration_seconds: float = 60.0

    # 单次模型输出 Token 上限
    max_output_tokens: int = 128 * 1024

    def validate(self) -> None:

        if self.max_steps < 1:
            raise ValueError("max_steps must be >= 1")

        if self.max_tool_calls < 0:
            raise ValueError("max_tool_calls must be >= 0")

        if self.max_total_tokens < 1:
            raise ValueError("max_total_tokens must be >= 1")

        if self.max_duration_seconds <= 0:
            raise ValueError("max_duration_seconds must be > 0")

        if self.max_output_tokens < 1:
            raise ValueError("max_output_tokens must be >= 1")
