"""Unified async sandbox execution runners (local process-group & hardened Docker container)."""

from __future__ import annotations

import asyncio
import os
import signal
import subprocess
import time
from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

DEFAULT_DOCKER_IMAGE = "python:3.12-slim"
DEFAULT_MAX_OUTPUT_BYTES = 64 * 1024


@dataclass(frozen=True)
class SandboxResult:
    """Structured outcome of an async sandboxed command invocation."""

    exit_code: int | None
    stdout: str
    stderr: str
    timed_out: bool = False
    truncated: bool = False
    duration_ms: float = 0.0
    command: tuple[str, ...] = ()


async def terminate_process_tree(process: asyncio.subprocess.Process) -> None:
    """Forcefully terminate a subprocess and its entire descendant process tree."""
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
            async with asyncio.timeout(5.0):
                await killer.wait()
        except TimeoutError:
            killer.kill()
            await killer.wait()
    else:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        except PermissionError:
            pass

    if process.returncode is None:
        try:
            process.kill()
        except ProcessLookupError:
            pass
    try:
        async with asyncio.timeout(5.0):
            await process.wait()
    except TimeoutError:
        pass


class SandboxRunner(ABC):
    """Abstract async sandbox interface guaranteeing bounded output and leak-free termination."""

    @abstractmethod
    async def run(
        self,
        argv: Sequence[str],
        *,
        work_dir: Path | str,
        timeout_s: float = 30.0,
        env: Mapping[str, str] | None = None,
    ) -> SandboxResult:
        """Execute `argv` asynchronously within `work_dir`."""


class LocalSandboxRunner(SandboxRunner):
    """Async subprocess runner using isolated process groups with leak-free timeout/cancel cleanup."""

    def __init__(self, *, max_output_bytes: int = DEFAULT_MAX_OUTPUT_BYTES) -> None:
        if max_output_bytes < 256:
            raise ValueError("max_output_bytes 必须 >= 256")
        self.max_output_bytes = int(max_output_bytes)

    async def _capture_stream(
        self,
        stream: asyncio.StreamReader | None,
    ) -> tuple[str, bool]:
        if stream is None:
            return "", False
        buf = bytearray()
        total = 0
        limit = self.max_output_bytes
        while chunk := await stream.read(4096):
            total += len(chunk)
            buf.extend(chunk)
            if len(buf) > limit:
                del buf[:-limit]
        return buf.decode("utf-8", errors="replace"), total > limit

    async def run(
        self,
        argv: Sequence[str],
        *,
        work_dir: Path | str,
        timeout_s: float = 30.0,
        env: Mapping[str, str] | None = None,
    ) -> SandboxResult:
        cmd = [str(part) for part in argv]
        if not cmd:
            raise ValueError("沙箱命令不能为空")
        if timeout_s <= 0 or timeout_s > 3600:
            raise ValueError("timeout_s 必须在 (0, 3600] 范围内")

        cwd = Path(work_dir).expanduser().resolve()
        cwd.mkdir(parents=True, exist_ok=True)

        options: dict[str, object] = (
            {
                "creationflags": subprocess.CREATE_NEW_PROCESS_GROUP
                | subprocess.CREATE_NO_WINDOW
            }
            if os.name == "nt"
            else {"start_new_session": True}
        )
        effective_env = dict(env) if env is not None else None

        started = time.perf_counter()
        process = await asyncio.create_subprocess_exec(
            *cmd,
            cwd=cwd,
            stdin=subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            env=effective_env,
            **options,
        )

        out_task = asyncio.create_task(self._capture_stream(process.stdout))
        err_task = asyncio.create_task(self._capture_stream(process.stderr))
        timed_out = False
        try:
            async with asyncio.timeout(timeout_s):
                await process.wait()
            stdout, out_trunc = await out_task
            stderr, err_trunc = await err_task
        except TimeoutError:
            timed_out = True
            await terminate_process_tree(process)
            stdout, out_trunc = await out_task
            stderr, err_trunc = await err_task
        except asyncio.CancelledError:
            await terminate_process_tree(process)
            out_task.cancel()
            err_task.cancel()
            await asyncio.gather(out_task, err_task, return_exceptions=True)
            raise

        duration_ms = round((time.perf_counter() - started) * 1000.0, 2)
        return SandboxResult(
            exit_code=process.returncode,
            stdout=stdout,
            stderr=stderr,
            timed_out=timed_out,
            truncated=out_trunc or err_trunc,
            duration_ms=duration_ms,
            command=tuple(cmd),
        )


class DockerSandboxRunner(SandboxRunner):
    """Hardened Docker container runner mounting only the isolated job workspace."""

    def __init__(
        self,
        *,
        image: str = DEFAULT_DOCKER_IMAGE,
        memory: str = "512m",
        cpus: str = "1",
        pids_limit: int = 64,
        tmpfs_size: str = "64m",
        docker_binary: str = "docker",
        max_output_bytes: int = DEFAULT_MAX_OUTPUT_BYTES,
    ) -> None:
        self.image = image
        self.memory = memory
        self.cpus = str(cpus)
        self.pids_limit = int(pids_limit)
        self.tmpfs_size = tmpfs_size
        self.docker_binary = docker_binary
        self._local = LocalSandboxRunner(max_output_bytes=max_output_bytes)

    def build_command(
        self,
        argv: Sequence[str] | str,
        *,
        job_workspace: Path | str,
    ) -> list[str]:
        """Build a hardened, network-isolated, read-only Docker invocation mounting only `job_workspace`."""
        resolved_workspace = Path(job_workspace).expanduser().resolve()
        if isinstance(argv, str):
            cmd_argv = ["/bin/sh", "-c", argv]
        else:
            cmd_argv = [str(part) for part in argv]
        if not cmd_argv:
            raise ValueError("Docker 沙箱命令不能为空")

        return [
            self.docker_binary,
            "run",
            "--rm",
            "--network=none",
            "--read-only",
            "--cap-drop=ALL",
            "--security-opt=no-new-privileges",
            f"--pids-limit={self.pids_limit}",
            f"--memory={self.memory}",
            f"--cpus={self.cpus}",
            "--tmpfs",
            f"/tmp:rw,noexec,nosuid,size={self.tmpfs_size}",
            "-v",
            f"{resolved_workspace}:/workspace:rw",
            "-w",
            "/workspace",
            self.image,
            *cmd_argv,
        ]

    async def run(
        self,
        argv: Sequence[str],
        *,
        work_dir: Path | str,
        timeout_s: float = 30.0,
        env: Mapping[str, str] | None = None,
    ) -> SandboxResult:
        workspace = Path(work_dir).expanduser().resolve()
        workspace.mkdir(parents=True, exist_ok=True)
        docker_cmd = self.build_command(argv, job_workspace=workspace)
        return await self._local.run(
            docker_cmd,
            work_dir=workspace,
            timeout_s=timeout_s,
            env=env,
        )


def create_sandbox_runner(
    mode: str = "local",
    *,
    docker_image: str = DEFAULT_DOCKER_IMAGE,
    max_output_bytes: int = DEFAULT_MAX_OUTPUT_BYTES,
) -> SandboxRunner:
    """Instantiate a local or Docker sandbox runner based on configuration."""
    normalized = (mode or "local").strip().lower()
    if normalized == "local":
        return LocalSandboxRunner(max_output_bytes=max_output_bytes)
    if normalized == "docker":
        return DockerSandboxRunner(
            image=docker_image,
            max_output_bytes=max_output_bytes,
        )
    raise ValueError(f"不支持的沙箱模式：{mode!r}（仅支持 local / docker）")


__all__ = [
    "DEFAULT_DOCKER_IMAGE",
    "DEFAULT_MAX_OUTPUT_BYTES",
    "DockerSandboxRunner",
    "LocalSandboxRunner",
    "SandboxResult",
    "SandboxRunner",
    "create_sandbox_runner",
    "terminate_process_tree",
]
