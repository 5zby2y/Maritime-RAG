"""Enterprise tool authorization, visibility filtering, parameter pre-check, and audit logging."""

from __future__ import annotations

import asyncio
import inspect
import json
import logging
import re
import time
from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from ...core.settings import read_settings, shell_enabled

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



_UNTRUSTED_TAG_RE = re.compile(r"<(\s*/?\s*untrusted_data\b)", re.IGNORECASE)


class ToolMetadata(BaseModel):
    """Enterprise execution contract metadata attached to LangChain tools."""

    model_config = ConfigDict(frozen=True)

    risk_level: RiskLevel = "low"
    required_roles: tuple[str, ...] = ()
    requires_hitl: bool = False
    retry_safe: bool = True
    queue_timeout_s: float = Field(default=5.0, gt=0)
    exec_timeout_s: float = Field(default=30.0, gt=0)
    max_concurrency_per_service: int = Field(default=8, ge=1)
    read_only: bool = True
    service: str = "default"
    untrusted_output: bool = False
    data_type: str = "tool_output"

    @field_validator("required_roles", mode="before")
    @classmethod
    def _normalize_roles(cls, value: Any) -> tuple[str, ...]:
        if value is None:
            return ()
        if isinstance(value, str):
            item = value.strip().lower()
            return (item,) if item else ()
        if isinstance(value, Iterable):
            return tuple(
                str(role).strip().lower()
                for role in value
                if str(role).strip()
            )
        raise TypeError("required_roles 必须为角色字符串序列")

    def to_policy_dict(self) -> dict[str, Any]:
        """Export metadata dictionary compatible with `ToolPolicyGuard` and LangChain `BaseTool.metadata`."""
        return {
            "risk_level": self.risk_level,
            "required_roles": list(self.required_roles),
            "requires_hitl": self.requires_hitl,
            "retry_safe": self.retry_safe,
            "queue_timeout_s": self.queue_timeout_s,
            "exec_timeout_s": self.exec_timeout_s,
            "max_concurrency_per_service": self.max_concurrency_per_service,
            "read_only": self.read_only,
            "service": self.service,
            "untrusted_output": self.untrusted_output,
            "data_type": self.data_type,
        }


def _escape_xml_attr(value: str) -> str:
    return (
        str(value)
        .replace("&", "&amp;")
        .replace('"', "&quot;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
    )


def wrap_untrusted_output(
    text: str,
    *,
    source: str,
    data_type: str = "external_content",
) -> str:
    """Wrap untrusted external tool output in an escaped `<untrusted_data>` fence.

    Neutralizes embedded `<untrusted_data>` / `</untrusted_data>` breakout tags
    to defend against indirect prompt injection.
    """
    raw_text = text if isinstance(text, str) else json.dumps(text, ensure_ascii=False)
    escaped_body = _UNTRUSTED_TAG_RE.sub(r"&lt;\1", raw_text)
    safe_source = _escape_xml_attr(source)
    safe_type = _escape_xml_attr(data_type)
    return (
        f'<untrusted_data source="{safe_source}" type="{safe_type}">\n'
        f"{escaped_body}\n"
        "</untrusted_data>"
    )


def _normalize_principal_roles(
    principal_roles: Iterable[str] | str | None,
    fallback_role: str,
) -> set[str]:
    if principal_roles is None:
        return {fallback_role.strip().lower()} if fallback_role.strip() else set()
    if isinstance(principal_roles, str):
        item = principal_roles.strip().lower()
        return {item} if item else set()
    return {
        str(role).strip().lower()
        for role in principal_roles
        if str(role).strip()
    }


def _resolve_tool_name(tool: Any) -> str:
    name = getattr(tool, "name", None)
    if isinstance(name, str) and name.strip():
        return name.strip()
    fn_name = getattr(tool, "__name__", None)
    if isinstance(fn_name, str) and fn_name.strip():
        return fn_name.strip()
    return type(tool).__name__


class ToolPolicyMiddleware:
    """Enterprise execution guard combining RBAC, ToolPolicyGuard, concurrency/timeout budgets, and output fencing."""

    def __init__(
        self,
        guard: ToolPolicyGuard | None = None,
        *,
        policy: ToolPolicy | None = None,
        max_audit_entries: int = 500,
    ) -> None:
        if guard is not None:
            self.guard = guard
        elif policy is not None:
            self.guard = ToolPolicyGuard(policy=policy)
        else:
            self.guard = ToolPolicyGuard()
        self.max_audit_entries = max(1, int(max_audit_entries))
        self.audit_log: list[dict[str, Any]] = []
        self._semaphores: dict[tuple[int, str, int], asyncio.Semaphore] = {}

    def _get_semaphore(self, service: str, limit: int) -> asyncio.Semaphore:
        loop_id = id(asyncio.get_running_loop())
        key = (loop_id, service, limit)
        sem = self._semaphores.get(key)
        if sem is None:
            sem = asyncio.Semaphore(limit)
            self._semaphores[key] = sem
        return sem

    def _append_audit(
        self,
        *,
        tool_name: str,
        roles: set[str],
        meta: ToolMetadata,
        allowed: bool,
        status: str,
        reason: str = "",
        duration_ms: float = 0.0,
        wrapped: bool = False,
    ) -> None:
        entry = {
            "timestamp": datetime.now(UTC).isoformat(),
            "tool": tool_name,
            "service": meta.service,
            "principal_roles": sorted(roles),
            "risk_level": meta.risk_level,
            "allowed": allowed,
            "status": status,
            "reason": reason,
            "duration_ms": round(duration_ms, 3),
            "wrapped": wrapped,
        }
        self.audit_log.append(entry)
        if len(self.audit_log) > self.max_audit_entries:
            del self.audit_log[: len(self.audit_log) - self.max_audit_entries]

    @staticmethod
    def _remaining_timeout(
        stage_limit: float, deadline_monotonic: float | None
    ) -> float:
        if deadline_monotonic is None:
            return stage_limit
        remaining = deadline_monotonic - time.monotonic()
        if remaining <= 0:
            return 0.0
        return min(stage_limit, remaining)

    async def authorize_and_execute(
        self,
        tool: Any,
        meta: ToolMetadata,
        args: dict[str, Any] | BaseModel,
        *,
        principal_roles: Iterable[str] | str | None = None,
        deadline_monotonic: float | None = None,
        hitl_approved: bool = False,
        wrap_output: bool | None = None,
    ) -> Any:
        """Authorize a tool call (RBAC + ToolPolicyGuard + HITL), enforce queue/exec timeouts, and fence untrusted output."""
        started = time.monotonic()
        tool_name = _resolve_tool_name(tool)
        roles = _normalize_principal_roles(principal_roles, self.guard.policy.role)

        # 1. RBAC role check
        if meta.required_roles and not (roles & set(meta.required_roles)):
            reason = (
                f"RBAC 拒绝访问工具 {tool_name}：需要角色 {list(meta.required_roles)}，"
                f"当前主体角色 {sorted(roles)}"
            )
            self._append_audit(
                tool_name=tool_name,
                roles=roles,
                meta=meta,
                allowed=False,
                status="rbac_denied",
                reason=reason,
            )
            logger.warning("tool_rbac_deny | tool=%s | roles=%s", tool_name, sorted(roles))
            raise PermissionError(reason)

        # 2. Policy guard + argument preflight check
        policy_meta = meta.to_policy_dict()
        decision = self.guard.authorize(tool_name, args, metadata=policy_meta)
        if not decision.allowed:
            self._append_audit(
                tool_name=tool_name,
                roles=roles,
                meta=meta,
                allowed=False,
                status="policy_denied",
                reason=decision.reason,
            )
            raise PermissionError(decision.reason)

        # 3. HITL approval check
        needs_hitl = meta.requires_hitl or self.guard.requires_approval(
            tool_name, risk_level=meta.risk_level, metadata=policy_meta
        )
        if needs_hitl and not hitl_approved:
            reason = f"工具 {tool_name} 需要人工确认（HITL）后方可执行"
            self._append_audit(
                tool_name=tool_name,
                roles=roles,
                meta=meta,
                allowed=False,
                status="hitl_required",
                reason=reason,
            )
            raise PermissionError(reason)

        # 4. Separate queue wait timeout and execution timeout
        queue_budget = self._remaining_timeout(meta.queue_timeout_s, deadline_monotonic)
        if queue_budget <= 0:
            self._append_audit(
                tool_name=tool_name,
                roles=roles,
                meta=meta,
                allowed=True,
                status="queue_timeout",
                reason="调用总截止时间已耗尽（排队阶段）",
                duration_ms=(time.monotonic() - started) * 1000.0,
            )
            raise TimeoutError(f"工具 {tool_name} 排队超时（全局截止时间已到）")

        semaphore = self._get_semaphore(meta.service, meta.max_concurrency_per_service)
        try:
            await asyncio.wait_for(semaphore.acquire(), timeout=queue_budget)
        except TimeoutError:
            self._append_audit(
                tool_name=tool_name,
                roles=roles,
                meta=meta,
                allowed=True,
                status="queue_timeout",
                reason=f"排队等待并发槽位超时（>{queue_budget:.2f}s）",
                duration_ms=(time.monotonic() - started) * 1000.0,
            )
            raise TimeoutError(
                f"工具 {tool_name} 等待服务 {meta.service} 并发槽位超时"
            ) from None

        try:
            exec_budget = self._remaining_timeout(
                meta.exec_timeout_s, deadline_monotonic
            )
            if exec_budget <= 0:
                self._append_audit(
                    tool_name=tool_name,
                    roles=roles,
                    meta=meta,
                    allowed=True,
                    status="exec_timeout",
                    reason="调用总截止时间已耗尽（执行阶段）",
                    duration_ms=(time.monotonic() - started) * 1000.0,
                )
                raise TimeoutError(f"工具 {tool_name} 执行前已超过全局截止时间")

            payload = args.model_dump() if isinstance(args, BaseModel) else dict(args)

            async def _invoke_target() -> Any:
                if hasattr(tool, "ainvoke") and callable(tool.ainvoke):
                    return await tool.ainvoke(payload)
                if callable(tool):
                    out = tool(**payload) if isinstance(payload, dict) else tool(payload)
                    if inspect.isawaitable(out):
                        return await out
                    return out
                raise TypeError(f"不支持的工具对象类型：{type(tool).__name__}")

            try:
                result = await asyncio.wait_for(_invoke_target(), timeout=exec_budget)
            except TimeoutError:
                self._append_audit(
                    tool_name=tool_name,
                    roles=roles,
                    meta=meta,
                    allowed=True,
                    status="exec_timeout",
                    reason=f"工具执行超时（>{exec_budget:.2f}s）",
                    duration_ms=(time.monotonic() - started) * 1000.0,
                )
                raise TimeoutError(f"工具 {tool_name} 执行超时") from None
            except Exception as exc:
                self._append_audit(
                    tool_name=tool_name,
                    roles=roles,
                    meta=meta,
                    allowed=True,
                    status="error",
                    reason=f"{type(exc).__name__}: {exc}",
                    duration_ms=(time.monotonic() - started) * 1000.0,
                )
                raise
        finally:
            semaphore.release()

        should_wrap = meta.untrusted_output if wrap_output is None else bool(wrap_output)
        if should_wrap:
            serialized = (
                result
                if isinstance(result, str)
                else json.dumps(result, ensure_ascii=False)
            )
            result = wrap_untrusted_output(
                serialized, source=tool_name, data_type=meta.data_type
            )

        self._append_audit(
            tool_name=tool_name,
            roles=roles,
            meta=meta,
            allowed=True,
            status="ok",
            duration_ms=(time.monotonic() - started) * 1000.0,
            wrapped=should_wrap,
        )
        return result


__all__ = [
    "RiskLevel",
    "ToolMetadata",
    "ToolPolicy",
    "ToolPolicyDecision",
    "ToolPolicyGuard",
    "ToolPolicyMiddleware",
    "wrap_untrusted_output",
]
