"""Local/sandboxed shell execution tool with job-isolated workspaces and safe artifact publishing."""

from __future__ import annotations

import asyncio
import mimetypes
import os
import re
import shutil
import signal
import subprocess
from collections.abc import Sequence
from contextvars import ContextVar, Token
from pathlib import Path
from typing import Any
from uuid import uuid4

from langchain_core.tools import StructuredTool
from pydantic import BaseModel, ConfigDict, Field

from ...core.settings import PROJECT_ROOT, read_settings
from ...infra.storage import LocalFileStorage
from .policy import ToolMetadata

SHELL_WORKSPACE = PROJECT_ROOT / "workspace"

ALLOWED_PUBLISH_EXTENSIONS: frozenset[str] = frozenset(
    {
        ".png",
        ".jpg",
        ".jpeg",
        ".svg",
        ".pdf",
        ".csv",
        ".xlsx",
        ".json",
        ".md",
        ".txt",
        ".html",
    }
)
DEFAULT_MAX_PUBLISH_BYTES = 25 * 1024 * 1024  # 25 MiB
DEFAULT_DOCKER_SANDBOX_IMAGE = "python:3.12-slim"
_JOB_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,127}$")

current_job_id_var: ContextVar[str | None] = ContextVar(
    "maritime_current_job_id", default=None
)


def set_current_job_id(job_id: str | None) -> Token[str | None]:
    """Bind the active job identifier to the current async execution context."""
    return current_job_id_var.set(job_id)


def reset_current_job_id(token: Token[str | None]) -> None:
    """Restore the previous job identifier in the current async execution context."""
    current_job_id_var.reset(token)


def get_current_job_id() -> str | None:
    """Return the active job identifier for the current async execution context."""
    return current_job_id_var.get()


def create_job_workspace(
    base_workspace: Path = SHELL_WORKSPACE,
    job_id: str | None = None,
) -> Path:
    """Create and return an isolated job directory under `<base_workspace>/jobs/<job_id>/`."""
    effective_id = uuid4().hex if job_id is None else str(job_id).strip()
    if not _JOB_ID_RE.fullmatch(effective_id):
        raise ValueError(f"非法的任务工作区标识：{job_id!r}")
    jobs_root = (Path(base_workspace).resolve() / "jobs").resolve()
    jobs_root.mkdir(parents=True, exist_ok=True)
    job_dir = (jobs_root / effective_id).resolve()
    try:
        job_dir.relative_to(jobs_root)
    except ValueError as exc:
        raise ValueError("任务工作区路径越界") from exc
    job_dir.mkdir(parents=True, exist_ok=True)
    return job_dir


def build_docker_sandbox_command(
    command: str | Sequence[str],
    *,
    job_dir: Path,
    image: str = DEFAULT_DOCKER_SANDBOX_IMAGE,
    memory: str = "512m",
    cpus: str = "1",
    pids_limit: int = 64,
    tmpfs_size: str = "64m",
) -> list[str]:
    """Build a hardened, network-isolated, read-only Docker container invocation."""
    resolved_job_dir = Path(job_dir).resolve()
    if isinstance(command, str):
        cmd_argv = ["/bin/sh", "-c", command]
    else:
        cmd_argv = [str(part) for part in command]
    if not cmd_argv:
        raise ValueError("Docker 沙箱命令不能为空")
    return [
        "docker",
        "run",
        "--rm",
        "--network=none",
        "--read-only",
        "--cap-drop=ALL",
        "--security-opt=no-new-privileges",
        f"--pids-limit={int(pids_limit)}",
        f"--memory={memory}",
        f"--cpus={cpus}",
        "--tmpfs",
        f"/tmp:rw,noexec,nosuid,size={tmpfs_size}",
        "-v",
        f"{resolved_job_dir}:/workspace:rw",
        "-w",
        "/workspace",
        image,
        *cmd_argv,
    ]


def validate_publish_file(
    source: str | Path,
    *,
    allowed_root: Path,
    allowed_extensions: frozenset[str] = ALLOWED_PUBLISH_EXTENSIONS,
    max_bytes: int = DEFAULT_MAX_PUBLISH_BYTES,
) -> Path:
    """Validate that a candidate artifact is safe to publish from `allowed_root`."""
    root = Path(allowed_root).resolve()
    raw = Path(source)
    if not raw.is_absolute():
        raw = root / raw

    # Reject direct symlink or any symlink traversal inside the workspace tree.
    if raw.is_symlink():
        raise ValueError("禁止发布符号链接文件")
    for parent in raw.parents:
        if parent == root:
            break
        if parent.is_symlink():
            raise ValueError("禁止通过符号链接目录发布文件")

    if not raw.exists():
        raise ValueError(f"待发布文件不存在：{raw.name}")

    resolved = raw.resolve(strict=True)
    try:
        resolved.relative_to(root)
    except ValueError as exc:
        raise ValueError("只能发布当前任务工作区内的文件") from exc

    if not resolved.is_file():
        raise ValueError("只能发布普通文件")

    name_lower = resolved.name.lower()
    if name_lower.startswith(".") or ".env" in name_lower:
        raise ValueError(f"禁止发布隐藏或敏感文件：{resolved.name}")

    suffix = resolved.suffix.lower()
    if suffix not in allowed_extensions:
        raise ValueError(
            f"文件扩展名不在允许白名单内：{suffix or resolved.name}"
        )

    size = resolved.stat().st_size
    if size > max_bytes:
        limit_mb = max(1, max_bytes // (1024 * 1024))
        raise ValueError(f"待发布文件大小超限（最大 {limit_mb} MB）")

    return resolved


SHELL_TOOL_DESCRIPTION = (
    "执行本地 Shell 命令（Windows PowerShell / Unix sh）。可读写文件、执行代码、运行测试和系统命令。"
    "以服务进程账号权限执行，无命令白名单；默认工作目录为项目的 workspace 文件夹，生成文件放在该目录，"
    "除非用户指定其他位置。根据退出码及输出判断结果。"
)

SHELL_TOOL_METADATA: dict[str, Any] = {
    "risk_level": "high",
    "read_only": False,
    "source": "native",
}

SHELL_DOMAIN_METADATA = ToolMetadata(
    risk_level="high",
    required_roles=("operator", "admin"),
    requires_hitl=True,
    retry_safe=False,
    queue_timeout_s=5.0,
    exec_timeout_s=60.0,
    max_concurrency_per_service=2,
    read_only=False,
    service="shell_sandbox",
    untrusted_output=True,
    data_type="shell_output",
)

SHELL_DOMAIN_METADATA = ToolMetadata(
    risk_level="high",
    required_roles=("operator", "admin"),
    requires_hitl=True,
    retry_safe=False,
    queue_timeout_s=5.0,
    exec_timeout_s=60.0,
    max_concurrency_per_service=2,
    read_only=False,
    service="shell_sandbox",
    untrusted_output=True,
    data_type="shell_output",
)


class ShellExecutor:
    """Run a process in a local or Docker-sandboxed job workspace with safe artifact publishing."""

    def __init__(
        self,
        work_dir: Path | None = None,
        *,
        workspace: Path | None = None,
        job_id: str | None = None,
        sandbox_mode: str | None = None,
        docker_image: str | None = None,
        max_publish_bytes: int = DEFAULT_MAX_PUBLISH_BYTES,
        allowed_publish_extensions: frozenset[str] = ALLOWED_PUBLISH_EXTENSIONS,
    ):
        settings = read_settings()
        if job_id is not None:
            base = Path(workspace or work_dir or SHELL_WORKSPACE)
            self.work_dir = create_job_workspace(base, job_id)
        else:
            self.work_dir = Path(work_dir or workspace or SHELL_WORKSPACE).resolve()
            self.work_dir.mkdir(parents=True, exist_ok=True)
        self.job_id = job_id
        self.workspace_root = self.work_dir
        effective_mode = (
            sandbox_mode
            if sandbox_mode is not None
            else settings.get("MARITIME_SHELL_SANDBOX", "local")
        ).strip().lower()
        if effective_mode not in {"local", "docker"}:
            raise ValueError(f"不支持的 Shell 沙箱模式：{effective_mode}（仅支持 local / docker）")
        self.sandbox_mode = effective_mode
        self.docker_image = (
            docker_image
            or settings.get("MARITIME_SHELL_DOCKER_IMAGE", DEFAULT_DOCKER_SANDBOX_IMAGE)
        )
        self.max_publish_bytes = int(max_publish_bytes)
        self.allowed_publish_extensions = allowed_publish_extensions

    def publish(
        self,
        source: str | Path,
        *,
        storage: Any | None = None,
        output_dir: Path | None = None,
    ) -> dict[str, Any]:
        """Validate and publish a generated artifact strictly inside the job workspace."""
        path = Path(source)
        candidate = path if path.is_absolute() else self.work_dir / path
        validated = validate_publish_file(
            candidate,
            allowed_root=self.workspace_root,
            allowed_extensions=self.allowed_publish_extensions,
            max_bytes=self.max_publish_bytes,
        )
        if output_dir is not None:
            artifact_id = uuid4().hex
            folder = Path(output_dir).resolve() / artifact_id
            folder.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(validated, folder / validated.name)
            return {
                "id": artifact_id,
                "name": validated.name,
                "media_type": mimetypes.guess_type(validated.name)[0]
                or "application/octet-stream",
                "download_url": f"/api/artifacts/{artifact_id}",
            }
        effective_storage = storage if storage is not None else LocalFileStorage()
        return effective_storage.publish(validated, allowed_root=self.workspace_root)

    async def run(self, argv: list[str], *, timeout: int = 30) -> dict:
        if not argv or not 1 <= timeout <= 3600:
            raise ValueError("Shell 执行参数无效")
        self.work_dir.mkdir(parents=True, exist_ok=True)
        effective_argv = (
            build_docker_sandbox_command(
                argv,
                job_dir=self.work_dir,
                image=self.docker_image,
            )
            if self.sandbox_mode == "docker"
            else argv
        )
        options = (
            {
                "creationflags": subprocess.CREATE_NEW_PROCESS_GROUP
                | subprocess.CREATE_NO_WINDOW
            }
            if os.name == "nt"
            else {"start_new_session": True}
        )
        process = await asyncio.create_subprocess_exec(
            *effective_argv,
            cwd=self.work_dir,
            stdin=subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            **options,
        )

        async def capture(stream):
            data = bytearray()
            total = 0
            while chunk := await stream.read(4096):
                total += len(chunk)
                data.extend(chunk)
                del data[:-16000]
            return data.decode("utf-8", errors="replace"), total > 16000

        out_task = asyncio.create_task(capture(process.stdout))
        err_task = asyncio.create_task(capture(process.stderr))
        timed_out = False
        try:
            async with asyncio.timeout(timeout):
                await process.wait()
            stdout, out_truncated = await out_task
            stderr, err_truncated = await err_task
        except TimeoutError:
            timed_out = True
            await self._terminate(process)
            stdout, _ = await out_task
            stderr, _ = await err_task
            out_truncated = err_truncated = False
        except asyncio.CancelledError:
            await self._terminate(process)
            out_task.cancel()
            err_task.cancel()
            await asyncio.gather(out_task, err_task, return_exceptions=True)
            raise
        return {
            "exit_code": process.returncode,
            "timed_out": timed_out,
            "stdout": stdout,
            "stderr": stderr,
            "truncated": out_truncated or err_truncated,
        }

    @staticmethod
    async def _terminate(process):
        if process.returncode is not None:
            return
        if os.name == "nt":
            killer = await asyncio.create_subprocess_exec(
                "taskkill",
                "/PID",
                str(process.pid),
                "/T",
                "/F",
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                creationflags=subprocess.CREATE_NO_WINDOW,
            )
            try:
                await asyncio.wait_for(killer.wait(), 5)
            except TimeoutError:
                killer.kill()
                await killer.wait()
        else:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        if process.returncode is None:
            process.kill()
        await process.wait()


class ShellRunInput(BaseModel):
    """Pydantic v2 input schema for `native__shell`."""

    model_config = ConfigDict(extra="forbid", strict=True)

    command: str = Field(min_length=1, description="要执行的 Shell 命令字符串")
    work_dir: str = Field(
        default=str(SHELL_WORKSPACE), description="执行工作目录（必须位于 workspace 内）"
    )
    timeout: int = Field(default=60, ge=1, le=3600, description="命令超时时间（秒）")
    return_files: list[str] = Field(
        default_factory=list,
        max_length=10,
        description="要返回前端下载的文件路径，相对路径基于 work_dir。可与创建命令一起提供，或命令验证后再登记。",
    )


# Backward-compatible alias
ShellArgs = ShellRunInput


async def execute_shell(
    arguments: ShellRunInput,
    *,
    job_id: str | None = None,
    workspace: Path | None = None,
    sandbox_mode: str | None = None,
    storage: Any | None = None,
) -> dict:
    base_workspace = Path(workspace or SHELL_WORKSPACE).resolve()
    base_workspace.mkdir(parents=True, exist_ok=True)

    effective_job_id = job_id if job_id is not None else get_current_job_id()
    if effective_job_id:
        allowed_root = create_job_workspace(base_workspace, effective_job_id)
        if arguments.work_dir == str(SHELL_WORKSPACE):
            work_dir = allowed_root
        else:
            raw_dir = Path(arguments.work_dir)
            work_dir = (
                raw_dir if raw_dir.is_absolute() else allowed_root / raw_dir
            ).resolve()
            if not work_dir.is_relative_to(allowed_root):
                raise ValueError("工作目录必须位于当前任务隔离工作区内")
    else:
        allowed_root = base_workspace
        raw_dir = Path(arguments.work_dir)
        work_dir = (
            raw_dir if raw_dir.is_absolute() else allowed_root / raw_dir
        ).resolve()
        if not work_dir.is_relative_to(allowed_root):
            raise ValueError("工作目录必须位于 workspace 工作区内")

    if not work_dir.is_dir():
        raise ValueError("工作目录不存在")

    executor = ShellExecutor(work_dir, sandbox_mode=sandbox_mode)
    executor.workspace_root = allowed_root

    if executor.sandbox_mode == "docker":
        argv = ["/bin/sh", "-c", arguments.command]
    elif os.name == "nt":
        argv = [
            "powershell.exe",
            "-NoProfile",
            "-NonInteractive",
            "-Command",
            "[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new(); "
            + arguments.command,
        ]
    else:
        argv = ["/bin/sh", "-c", arguments.command]

    result = await executor.run(argv, timeout=arguments.timeout)
    artifacts, errors = [], []
    if result["exit_code"] == 0 and not result["timed_out"]:
        for filename in arguments.return_files:
            try:
                artifacts.append(executor.publish(filename, storage=storage))
            except (OSError, ValueError) as exc:
                errors.append({"path": filename, "error": str(exc)})
    return {
        **result,
        "work_dir": str(work_dir.resolve()),
        "sandbox_mode": executor.sandbox_mode,
        "artifacts": artifacts,
        "file_errors": errors,
    }


def create_shell_tool(*, metadata: ToolMetadata | None = None) -> StructuredTool:
    """Create the `native__shell` LangChain StructuredTool with high-risk enterprise `ToolMetadata`."""
    tool_meta = metadata or SHELL_DOMAIN_METADATA

    async def _run(
        command: str,
        work_dir: str = str(SHELL_WORKSPACE),
        timeout: int = 60,
        return_files: list[str] | None = None,
    ) -> dict:
        args = ShellRunInput(
            command=command,
            work_dir=work_dir,
            timeout=timeout,
            return_files=list(return_files or []),
        )
        return await execute_shell(args)

    return StructuredTool.from_function(
        coroutine=_run,
        name="native__shell",
        description=SHELL_TOOL_DESCRIPTION,
        args_schema=ShellRunInput,
        metadata={
            **SHELL_TOOL_METADATA,
            **tool_meta.to_policy_dict(),
            "source": "native",
            "tool_metadata": tool_meta,
        },
    )


__all__ = [
    "ALLOWED_PUBLISH_EXTENSIONS",
    "DEFAULT_DOCKER_SANDBOX_IMAGE",
    "DEFAULT_MAX_PUBLISH_BYTES",
    "SHELL_DOMAIN_METADATA",
    "SHELL_TOOL_DESCRIPTION",
    "SHELL_TOOL_METADATA",
    "SHELL_WORKSPACE",
    "ShellArgs",
    "ShellExecutor",
    "ShellRunInput",
    "build_docker_sandbox_command",
    "create_job_workspace",
    "create_shell_tool",
    "current_job_id_var",
    "execute_shell",
    "get_current_job_id",
    "reset_current_job_id",
    "set_current_job_id",
    "validate_publish_file",
]
