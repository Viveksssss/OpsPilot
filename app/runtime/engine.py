from app.providers.gateway import ModelGateway
from app.providers.schemas import (
    MessageRole,
    ModelMessage,
    ToolDefinition,
)

from app.runtime.lifecycle import AgentLifecycle
from app.runtime.limits import RuntimeLimits
from app.runtime.loop import (
    AgentLoop,
    ToolExecutorProtocol,
)
from app.runtime.state import AgentState


DEFAULT_SYSTEM_PROMPT = """
你是 OpsPilot，一个专业的智能运维诊断 Agent。

你的主要职责：
1. 分析用户提交的运维问题。
2. 在需要时调用可用工具收集证据。
3. 根据日志、指标和历史信息分析根因。
4. 不得伪造工具执行结果。
5. 不得声称已经执行了实际上没有执行的操作。
6. 对于不确定的结论，明确说明不确定性。
7. 在证据不足时，继续收集信息或向用户说明缺失信息。

安全要求：
1. 不得自行绕过工具权限。
2. 不得把模型生成的工具调用视为已执行。
3. 不得擅自执行危险的系统修改操作。
4. 对可能造成业务影响的修复操作，必须经过授权和审批。
"""


class AgentEngine:

    def __init__(
        self,
        *,
        gateway: ModelGateway,
        limits: RuntimeLimits | None = None,
        tool_executor: ToolExecutorProtocol | None = None,
        model: str | None = None,
        provider: str | None = None,
        system_prompt: str | None = None,
    ):

        self.gateway = gateway
        self.limits = limits or RuntimeLimits()
        self.tool_executor = tool_executor

        self.model = model
        self.provider = provider

        self.system_prompt = (
            system_prompt or DEFAULT_SYSTEM_PROMPT
        )

        self.lifecycle = AgentLifecycle()

    async def run(
        self,
        user_message: str,
        *,
        session_id: str | None = None,
        tenant_id: str | None = None,
        tools: list[ToolDefinition] | None = None,
    ) -> AgentState:

        if not user_message.strip():
            raise ValueError("user_message cannot be empty")

        state = AgentState(
            session_id=session_id,
            tenant_id=tenant_id,
            messages=[
                ModelMessage(
                    role=MessageRole.USER,
                    content=user_message,
                )
            ],
        )

        loop = AgentLoop(
            gateway=self.gateway,
            limits=self.limits,
            lifecycle=self.lifecycle,
            tool_executor=self.tool_executor,
            model=self.model,
            provider=self.provider,
        )

        return await loop.run(
            state,
            tools=tools,
            system_prompt=self.system_prompt,
        )