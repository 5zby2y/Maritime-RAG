"""Enterprise tool authorization, visibility filtering, parameter pre-check, and audit logging."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any, Literal

from pydantic import BaseModel

from ..core.config import read_settings, shell_enabled

logger = logging.getLogger(__name__)

RiskLevel = Literal["low", "medium", "high"]
_RISK_ORDER: dict[str, int] = {"low": 0, "medium": 1, "high": 2}
_HIGH_RISK_TOOLS = frozenset({"native__shell"})
_READONLY_ROLES = frozenset({"viewer", "readonly", "guest"})
_PRODUCTION_ENVS = frozenset({"prod", "production", "shared", "staging"})


@dataclass(frozen=True)
class ToolPolicy:
    """Enterprise policy controlling tool visibility, risk limits, and shell access.

    Defaults preserve local developer ergonomics (`allow_shell=True` unless
    `MARITIME_ENABLE_SHELL=false` or `MARITIME_ENV=production|shared` without an
    explicit opt-in). Production/multi-tenant callers can construct
    `ToolPolicy(allow_shell=False)` or `ToolPolicy(role="viewer")` directly.
    """

    allow_shell: bool = True
    role: str = "operator"
    max_risk_level: RiskLevel = "high"
    read_only_only: bool = False
    require_approval_for_high_risk: bool = False
    allowed_tools: frozenset[str] | None = None
    denied_tools: frozenset[str] = frozenset()
    max_audit_entries: int = 500

    def requires_approval(
        self,
        tool_name: str,
        *,
        risk_level: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> bool:
        """Return True when invoking `tool_name` requires explicit HITL approval."""
        if not self.require_approval_for_high_risk:
            return False
        effective_risk = (
            str(risk_level).strip().lower()
            if risk_level is not None and str(risk_level).strip()
            else str(
                (metadata or {}).get("risk_level")
                or ("high" if tool_name in _HIGH_RISK_TOOLS else "low")
            )
            .strip()
            .lower()
        )
        return effective_risk == "high" or tool_name in _HIGH_RISK_TOOLS

    @classmethod
    def from_env(cls, *, role: str | None = None) -> ToolPolicy:
        settings = read_settings()
        env_mode = (
            settings.get("MARITIME_ENV")
            or settings.get("MARITIME_DEPLOYMENT_MODE")
            or ""
        ).strip().lower()
        explicit_shell = settings.get("MARITIME_ENABLE_SHELL")
        if explicit_shell is not None and explicit_shell.strip() != "":
            allow_shell = shell_enabled()
        elif env_mode in _PRODUCTION_ENVS:
            # Fail-closed for shell execution in shared/production deployments.
            allow_shell = False
        else:
            allow_shell = shell_enabled()

        raw_require_approval = settings.get("MARITIME_REQUIRE_SHELL_APPROVAL")
        if raw_require_approval is not None and raw_require_approval.strip() != "":
            require_approval_for_high_risk = raw_require_approval.strip().lower() in {
                "1",
                "true",
                "yes",
                "on",
            }
        else:
            require_approval_for_high_risk = env_mode in _PRODUCTION_ENVS

        effective_role = (
            (role or settings.get("MARITIME_TOOL_ROLE") or "operator").strip().lower()
        )
        read_only_only = effective_role in _READONLY_ROLES
        max_risk: RiskLevel = "low" if read_only_only else "high"

        raw_denied = settings.get("MARITIME_DENIED_TOOLS", "")
        denied = frozenset(
            item.strip() for item in raw_denied.split(",") if item.strip()
        )
        raw_allowed = settings.get("MARITIME_ALLOWED_TOOLS", "").strip()
        allowed = (
            frozenset(item.strip() for item in raw_allowed.split(",") if item.strip())
            if raw_allowed
            else None
        )
        return cls(
            allow_shell=allow_shell and not read_only_only,
            role=effective_role,
            max_risk_level=max_risk,
            read_only_only=read_only_only,
            require_approval_for_high_risk=require_approval_for_high_risk,
            allowed_tools=allowed,
            denied_tools=denied,
        )


@dataclass(frozen=True)
class ToolPolicyDecision:
    allowed: bool
    tool_name: str
    risk_level: str = "low"
    reason: str = ""


@dataclass
class ToolPolicyGuard:
    """Enforce ToolPolicy on tool visibility & invocation with structured audit logs."""

    policy: ToolPolicy = field(default_factory=ToolPolicy.from_env)
    audit_log: list[dict[str, Any]] = field(default_factory=list)

    @classmethod
    def from_env(cls, *, role: str | None = None) -> ToolPolicyGuard:
        return cls(policy=ToolPolicy.from_env(role=role))

    @staticmethod
    def _extract_meta(
        tool_name: str, metadata: dict[str, Any] | None = None
    ) -> tuple[str, bool]:
        meta = metadata or {}
        default_risk = "high" if tool_name in _HIGH_RISK_TOOLS else "low"
        default_readonly = tool_name not in _HIGH_RISK_TOOLS
        risk_level = str(meta.get("risk_level") or default_risk).lower()
        read_only = bool(meta.get("read_only", default_readonly))
        return risk_level, read_only

    def _check_policy(
        self, tool_name: str, metadata: dict[str, Any] | None = None
    ) -> ToolPolicyDecision:
        risk_level, read_only = self._extract_meta(tool_name, metadata)
        if tool_name in self.policy.denied_tools:
            return ToolPolicyDecision(
                allowed=False,
                tool_name=tool_name,
                risk_level=risk_level,
                reason=f"工具 {tool_name} 已被安全策略禁用",
            )
        if (
            self.policy.allowed_tools is not None
            and tool_name not in self.policy.allowed_tools
        ):
            return ToolPolicyDecision(
                allowed=False,
                tool_name=tool_name,
                risk_level=risk_level,
                reason=f"工具 {tool_name} 不在当前允许白名单内",
            )
        if tool_name in _HIGH_RISK_TOOLS and not self.policy.allow_shell:
            return ToolPolicyDecision(
                allowed=False,
                tool_name=tool_name,
                risk_level=risk_level,
                reason=f"高风险工具 {tool_name} 已被策略禁止执行（allow_shell=False）",
            )
        if (
            self.policy.read_only_only or self.policy.role in _READONLY_ROLES
        ) and not read_only:
            return ToolPolicyDecision(
                allowed=False,
                tool_name=tool_name,
                risk_level=risk_level,
                reason=f"当前只读角色（{self.policy.role}）禁止调用非只读工具 {tool_name}",
            )
        if _RISK_ORDER.get(risk_level, 2) > _RISK_ORDER.get(
            self.policy.max_risk_level, 0
        ):
            return ToolPolicyDecision(
                allowed=False,
                tool_name=tool_name,
                risk_level=risk_level,
                reason=(
                    f"工具 {tool_name} 风险等级（{risk_level}）超出策略上限"
                    f"（{self.policy.max_risk_level}）"
                ),
            )
        return ToolPolicyDecision(
            allowed=True,
            tool_name=tool_name,
            risk_level=risk_level,
        )

    @staticmethod
    def _preflight_arguments(tool_name: str, arguments: Any) -> str | None:
        if isinstance(arguments, BaseModel):
            args_dict = arguments.model_dump()
        elif isinstance(arguments, dict):
            args_dict = arguments
        else:
            return f"工具 {tool_name} 参数格式无效：必须为 JSON 对象"

        if tool_name == "native__shell":
            command = args_dict.get("command")
            if not isinstance(command, str) or not command.strip():
                return "Shell 命令不能为空"
            if "\x00" in command:
                return "Shell 命令包含非法空字节"
            work_dir = args_dict.get("work_dir")
            if work_dir is not None and (
                not isinstance(work_dir, str) or "\x00" in work_dir
            ):
                return "Shell 工作目录参数非法"
        return None

    def _record_audit(
        self,
        *,
        action: str,
        decision: ToolPolicyDecision,
        argument_keys: list[str] | None = None,
    ) -> None:
        entry = {
            "timestamp": datetime.now(UTC).isoformat(),
            "action": action,
            "tool": decision.tool_name,
            "role": self.policy.role,
            "risk_level": decision.risk_level,
            "allowed": decision.allowed,
            "reason": decision.reason,
            "argument_keys": list(argument_keys or []),
        }
        self.audit_log.append(entry)
        if len(self.audit_log) > self.policy.max_audit_entries:
            del self.audit_log[: len(self.audit_log) - self.policy.max_audit_entries]
        if decision.allowed:
            logger.info(
                "tool_policy_allow | action=%s | tool=%s | role=%s | risk=%s",
                action,
                decision.tool_name,
                self.policy.role,
                decision.risk_level,
            )
        else:
            logger.warning(
                "tool_policy_deny | action=%s | tool=%s | role=%s | risk=%s | reason=%s",
                action,
                decision.tool_name,
                self.policy.role,
                decision.risk_level,
                decision.reason,
            )

    def is_visible(
        self, tool_or_name: Any, *, metadata: dict[str, Any] | None = None
    ) -> bool:
        """Check whether a tool should be exposed in catalogs and LLM tool bindings."""
        if isinstance(tool_or_name, str):
            name = tool_or_name
            meta = metadata
        else:
            name = str(getattr(tool_or_name, "name", ""))
            meta = metadata
            if meta is None:
                raw_meta = getattr(tool_or_name, "metadata", None)
                meta = dict(raw_meta) if isinstance(raw_meta, dict) else {}
                if hasattr(tool_or_name, "risk_level"):
                    meta.setdefault("risk_level", tool_or_name.risk_level)
                if hasattr(tool_or_name, "read_only"):
                    meta.setdefault("read_only", tool_or_name.read_only)
        return self._check_policy(name, meta).allowed

    def authorize(
        self,
        tool_name: str,
        arguments: Any = None,
        *,
        metadata: dict[str, Any] | None = None,
    ) -> ToolPolicyDecision:
        """Authorize a tool call (policy + argument preflight) and append an audit record."""
        decision = self._check_policy(tool_name, metadata)
        arg_keys: list[str] = []
        if isinstance(arguments, BaseModel):
            arg_keys = sorted(arguments.model_dump().keys())
        elif isinstance(arguments, dict):
            arg_keys = sorted(str(k) for k in arguments)

        if decision.allowed and arguments is not None:
            preflight_err = self._preflight_arguments(tool_name, arguments)
            if preflight_err is not None:
                decision = ToolPolicyDecision(
                    allowed=False,
                    tool_name=tool_name,
                    risk_level=decision.risk_level,
                    reason=preflight_err,
                )

        self._record_audit(
            action="invoke",
            decision=decision,
            argument_keys=arg_keys,
        )
        return decision

    def requires_approval(
        self,
        tool_name: str,
        *,
        risk_level: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> bool:
        """Return True when invoking `tool_name` requires explicit HITL approval."""
        resolved_risk = risk_level
        if resolved_risk is None:
            resolved_risk, _ = self._extract_meta(tool_name, metadata)
        return self.policy.requires_approval(
            tool_name, risk_level=resolved_risk, metadata=metadata
        )

    def enforce(
        self,
        tool_name: str,
        arguments: Any = None,
        *,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        """Raise PermissionError when tool invocation violates policy or argument preflight."""
        decision = self.authorize(tool_name, arguments, metadata=metadata)
        if not decision.allowed:
            raise PermissionError(decision.reason)


__all__ = [
    "RiskLevel",
    "ToolPolicy",
    "ToolPolicyDecision",
    "ToolPolicyGuard",
]
