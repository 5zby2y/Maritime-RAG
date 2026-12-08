"""Enterprise authentication, RBAC roles, tool risk levels, and trusted proxy resolution."""

from __future__ import annotations

import ipaddress
from collections.abc import Iterable, Mapping
from enum import Enum
from typing import Any

import jwt
from pydantic import BaseModel, ConfigDict, Field, field_validator


class Role(str, Enum):
    """RBAC roles supported across Maritime-RAG endpoints and tools."""

    VIEWER = "viewer"
    USER = "user"
    CODE_SANDBOX = "code_sandbox"
    ADMIN = "admin"


class ToolRiskLevel(str, Enum):
    """Risk classification governing tool authorization and approval gates."""

    READ_ONLY = "read_only"
    COMPUTE = "compute"
    PRIVILEGED = "privileged"


class RequestPrincipal(BaseModel):
    """Immutable authenticated caller identity attached to each request."""

    model_config = ConfigDict(frozen=True)

    tenant_id: str = Field(default="default", min_length=1)
    user_id: str = Field(default="local-dev", min_length=1)
    roles: frozenset[str] = Field(default_factory=lambda: frozenset({Role.USER.value}))
    max_concurrency: int = Field(default=2, ge=1)
    allowed_tools: frozenset[str] | None = Field(default=None)
    auth_method: str = Field(default="local_dev", min_length=1)

    @field_validator("roles", mode="before")
    @classmethod
    def _coerce_roles(cls, value: Any) -> frozenset[str]:
        if value is None:
            return frozenset({Role.USER.value})
        if isinstance(value, (str, Role)):
            item = value.value if isinstance(value, Role) else value.strip()
            return frozenset({item}) if item else frozenset({Role.USER.value})
        if isinstance(value, Iterable):
            items = {
                (item.value if isinstance(item, Role) else str(item).strip())
                for item in value
                if str(item).strip()
            }
            return frozenset(items) if items else frozenset({Role.USER.value})
        raise ValueError("roles 必须是角色字符串或集合")

    @field_validator("allowed_tools", mode="before")
    @classmethod
    def _coerce_allowed_tools(cls, value: Any) -> frozenset[str] | None:
        if value is None:
            return None
        if isinstance(value, str):
            items = {part.strip() for part in value.split(",") if part.strip()}
            return frozenset(items)
        if isinstance(value, Iterable):
            return frozenset(str(item).strip() for item in value if str(item).strip())
        raise ValueError("allowed_tools 必须是工具名集合或 None")

    def has_role(self, role: str | Role) -> bool:
        target = role.value if isinstance(role, Role) else str(role)
        return target in self.roles

    def is_admin(self) -> bool:
        return Role.ADMIN.value in self.roles

    def can_use_tool(self, tool_name: str) -> bool:
        if self.allowed_tools is None:
            return True
        return tool_name in self.allowed_tools


def _get_header(headers: Mapping[str, str], name: str) -> str:
    """Case-insensitive header lookup supporting both Starlette Headers and plain dicts."""
    if not headers:
        return ""
    direct = headers.get(name)
    if direct is not None:
        return str(direct)
    lowered = name.lower()
    direct_lower = headers.get(lowered)
    if direct_lower is not None:
        return str(direct_lower)
    for key, val in headers.items():
        if key.lower() == lowered:
            return str(val)
    return ""


def _parse_ip(raw_host: str | None) -> ipaddress.IPv4Address | ipaddress.IPv6Address | None:
    if not raw_host:
        return None
    cleaned = raw_host.strip()
    if cleaned.startswith("[") and cleaned.endswith("]"):
        cleaned = cleaned[1:-1]
    if "%" in cleaned:
        cleaned = cleaned.split("%", 1)[0]
    try:
        return ipaddress.ip_address(cleaned)
    except ValueError:
        return None


class TrustedProxyConfig:
    """CIDR/IP allowlist controlling whether X-Forwarded-* headers may be trusted."""

    def __init__(self, entries: str | Iterable[str] = ()) -> None:
        if isinstance(entries, str):
            raw_items = [item.strip() for item in entries.split(",") if item.strip()]
        else:
            raw_items = [str(item).strip() for item in entries if str(item).strip()]

        networks: list[ipaddress.IPv4Network | ipaddress.IPv6Network] = []
        for item in raw_items:
            try:
                networks.append(ipaddress.ip_network(item, strict=False))
            except ValueError as exc:
                raise ValueError(f"非法的可信代理网段或 IP：{item!r}") from exc
        self._networks: tuple[ipaddress.IPv4Network | ipaddress.IPv6Network, ...] = tuple(networks)

    @classmethod
    def from_env(cls, raw: str | None) -> TrustedProxyConfig:
        return cls(raw or "")

    @property
    def networks(self) -> tuple[ipaddress.IPv4Network | ipaddress.IPv6Network, ...]:
        return self._networks

    def is_trusted(self, client_host: str | None) -> bool:
        """Return True only when client_host is a valid IP inside a configured trusted proxy CIDR."""
        if not self._networks:
            return False
        ip = _parse_ip(client_host)
        if ip is None:
            return False
        candidates = [ip]
        if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
            candidates.append(ip.ipv4_mapped)
        for candidate in candidates:
            for network in self._networks:
                if candidate.version == network.version and candidate in network:
                    return True
        return False

    def resolve_host_and_proto(
        self,
        request_headers: Mapping[str, str],
        url_scheme: str,
        host_header: str | None,
        client_host: str | None,
    ) -> tuple[str, str]:
        """Resolve effective (host, proto), honoring X-Forwarded-* ONLY for trusted proxies."""
        direct_host = (host_header or _get_header(request_headers, "host") or "").split(",")[0].strip().lower()
        direct_proto = (url_scheme or "http").split(",")[0].strip().lower()

        if self.is_trusted(client_host):
            fwd_host = _get_header(request_headers, "x-forwarded-host").split(",")[0].strip().lower()
            fwd_proto = _get_header(request_headers, "x-forwarded-proto").split(",")[0].strip().lower()
            host = fwd_host or direct_host
            proto = fwd_proto if fwd_proto in {"http", "https"} else direct_proto
            return host, proto

        return direct_host, direct_proto

    def resolve_external_origin(
        self,
        request_headers: Mapping[str, str],
        url_scheme: str,
        host_header: str | None,
        client_host: str | None,
    ) -> str:
        """Resolve the external origin (`scheme://host`) without trusting spoofed proxy headers."""
        host, proto = self.resolve_host_and_proto(
            request_headers,
            url_scheme,
            host_header,
            client_host,
        )
        if not host or proto not in {"http", "https"}:
            return ""
        return f"{proto}://{host}"

    def resolve_client_ip(
        self,
        request_headers: Mapping[str, str],
        client_host: str | None,
    ) -> str:
        """Resolve end-user client IP, honoring X-Forwarded-For only from trusted proxies."""
        if self.is_trusted(client_host):
            xff = _get_header(request_headers, "x-forwarded-for")
            if xff:
                first = xff.split(",")[0].strip()
                if first:
                    return first
        return (client_host or "unknown").strip() or "unknown"


def decode_jwt_principal(
    token: str,
    *,
    secret: str,
    algorithms: tuple[str, ...] = ("HS256",),
) -> RequestPrincipal:
    """Verify a signed JWT and construct an immutable RequestPrincipal."""
    if not token or not token.strip():
        raise PermissionError("认证令牌为空")
    if not secret:
        raise PermissionError("服务端未配置 JWT 验证密钥")
    try:
        claims = jwt.decode(
            token.strip(),
            secret,
            algorithms=list(algorithms),
        )
    except jwt.ExpiredSignatureError as exc:
        raise PermissionError("认证令牌已过期") from exc
    except jwt.InvalidSignatureError as exc:
        raise PermissionError("认证令牌签名校验失败") from exc
    except jwt.PyJWTError as exc:
        raise PermissionError(f"认证令牌无效：{exc}") from exc

    user_id = str(claims.get("sub") or claims.get("user_id") or "").strip()
    if not user_id:
        raise PermissionError("认证令牌缺少用户标识 (sub)")

    tenant_id = str(claims.get("tenant_id") or claims.get("tid") or "default").strip() or "default"
    raw_roles = claims.get("roles")
    if raw_roles is None and claims.get("role") is not None:
        raw_roles = [claims["role"]]

    raw_max_concurrency = claims.get("max_concurrency", 2)
    try:
        max_concurrency = max(1, int(raw_max_concurrency))
    except (TypeError, ValueError) as exc:
        raise PermissionError("认证令牌中的 max_concurrency 字段无效") from exc

    allowed_tools = claims.get("allowed_tools")
    return RequestPrincipal(
        tenant_id=tenant_id,
        user_id=user_id,
        roles=raw_roles if raw_roles is not None else frozenset({Role.USER.value}),
        max_concurrency=max_concurrency,
        allowed_tools=allowed_tools,
        auth_method="jwt",
    )


def authenticate_request(
    headers: Mapping[str, str],
    *,
    auth_mode: str = "local_dev",
    jwt_secret: str = "",
    jwt_algorithms: tuple[str, ...] = ("HS256",),
) -> RequestPrincipal:
    """Authenticate an incoming HTTP request according to the configured auth mode."""
    mode = (auth_mode or "local_dev").strip().lower()
    if mode == "local_dev":
        return RequestPrincipal(
            tenant_id="default",
            user_id="local-dev",
            roles=frozenset({Role.ADMIN.value, Role.USER.value, Role.CODE_SANDBOX.value}),
            max_concurrency=4,
            allowed_tools=None,
            auth_method="local_dev",
        )
    if mode == "jwt":
        auth_header = _get_header(headers, "authorization").strip()
        if not auth_header:
            raise PermissionError("缺少 Authorization 认证头")
        scheme, _, token = auth_header.partition(" ")
        if scheme.lower() != "bearer" or not token.strip():
            raise PermissionError("Authorization 必须使用 Bearer 令牌格式")
        return decode_jwt_principal(
            token.strip(),
            secret=jwt_secret,
            algorithms=jwt_algorithms,
        )
    raise ValueError(f"不支持的认证模式：{auth_mode!r}")


__all__ = [
    "RequestPrincipal",
    "Role",
    "ToolRiskLevel",
    "TrustedProxyConfig",
    "authenticate_request",
    "decode_jwt_principal",
]
