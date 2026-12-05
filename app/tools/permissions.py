
from __future__ import annotations

from dataclasses import dataclass, field

from app.tools.base import BaseTool, ToolRisk
from app.tools.exceptions import (
    ToolApprovalRequiredError,
    ToolPermissionError,
)


@dataclass
class TenantToolPolicy:
    """
    租户工具策略。

    allowed_tools:
        允许租户使用的工具名称。

    approved_calls:
        已经获得人工审批的工具调用 ID。
    """

    allowed_tools: set[str] = field(default_factory=set)

    approved_calls: set[str] = field(default_factory=set)


@dataclass
class PermissionDecision:
    allowed: bool
    reason: str


class PermissionManager:
    """
    工具权限管理器。

    默认拒绝未配置的工具。
    """

    def __init__(self) -> None:
        self._tenant_policies: dict[
            str,
            TenantToolPolicy
        ] = {}

        self._default_policy = TenantToolPolicy()

    def set_tenant_policy(
        self,
        tenant_id: str,
        policy: TenantToolPolicy,
    ) -> None:
        self._tenant_policies[tenant_id] = policy

    def get_policy(
        self,
        tenant_id: str | None,
    ) -> TenantToolPolicy:

        if tenant_id is None:
            return self._default_policy

        return self._tenant_policies.get(
            tenant_id,
            self._default_policy,
        )

    def approve_call(
        self,
        tenant_id: str | None,
        call_id: str,
    ) -> None:
        """
        标记某次工具调用已经获得审批。

        当前版本只保存在内存中。
        Part 8 会将审批和任务状态持久化。
        """

        policy = self.get_policy(tenant_id)
        policy.approved_calls.add(call_id)

    def revoke_approval(
        self,
        tenant_id: str | None,
        call_id: str,
    ) -> None:

        policy = self.get_policy(tenant_id)
        policy.approved_calls.discard(call_id)

    def check(
        self,
        *,
        tool: BaseTool,
        tenant_id: str | None,
        call_id: str,
    ) -> PermissionDecision:

        policy = self.get_policy(tenant_id)

        if tool.name not in policy.allowed_tools:
            return PermissionDecision(
                allowed=False,
                reason=f"Tool is not allowed: {tool.name}",
            )

        if tool.risk_level == ToolRisk.READ_ONLY:
            return PermissionDecision(
                allowed=True,
                reason="Read-only tool is allowed",
            )

        if call_id not in policy.approved_calls:
            return PermissionDecision(
                allowed=False,
                reason=(
                    f"Tool {tool.name} requires human approval"
                ),
            )

        return PermissionDecision(
            allowed=True,
            reason="Human approval granted",
        )

    def enforce(
        self,
        *,
        tool: BaseTool,
        tenant_id: str | None,
        call_id: str,
    ) -> None:

        decision = self.check(
            tool=tool,
            tenant_id=tenant_id,
            call_id=call_id,
        )

        if decision.allowed:
            return

        if (
            tool.risk_level != ToolRisk.READ_ONLY
            and "requires human approval" in decision.reason
        ):
            raise ToolApprovalRequiredError(
                decision.reason
            )

        raise ToolPermissionError(decision.reason)
