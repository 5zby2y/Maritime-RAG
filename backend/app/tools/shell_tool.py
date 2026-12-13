"""Local shell execution tool with process-tree cancellation and artifact publishing."""

import asyncio
import os
import signal
import subprocess
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from ..core.config import PROJECT_ROOT
from ..core.storage import LocalFileStorage

SHELL_WORKSPACE = PROJECT_ROOT / "workspace"
_SENSITIVE_ENV_PREFIXES = ("DEEPSEEK_", "EMBEDDING_", "PG", "DATABASE_", "DB_")
_SENSITIVE_ENV_SUBSTRINGS = ("KEY", "SECRET", "TOKEN", "PASSWORD")


def _sanitized_env(base_env: dict[str, str] | None = None) -> dict[str, str]:
    source = os.environ if base_env is None else base_env
    cleaned: dict[str, str] = {}
    for name, value in source.items():
        upper = name.upper()
        if upper.startswith(_SENSITIVE_ENV_PREFIXES) or any(
            marker in upper for marker in _SENSITIVE_ENV_SUBSTRINGS
        ):
            continue
        cleaned[name] = value
    return cleaned


class ShellExecutor:
    """Run a process with captured output and process-tree cancellation."""

    def __init__(self, work_dir: Path):
        self.work_dir = Path(work_dir).resolve()
        self.work_dir.mkdir(parents=True, exist_ok=True)

    async def run(self, argv: list[str], *, timeout: int = 30) -> dict:
        if not argv or not 1 <= timeout <= 180:
            raise ValueError("Shell 执行参数无效")
        self.work_dir.mkdir(parents=True, exist_ok=True)
        options = (
            {
                "creationflags": subprocess.CREATE_NEW_PROCESS_GROUP
                | subprocess.CREATE_NO_WINDOW
            }
            if os.name == "nt"
            else {"start_new_session": True}
        )
        process = await asyncio.create_subprocess_exec(
            *argv,
            cwd=self.work_dir,
            env=_sanitized_env(),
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
            try:
                (
                    (stdout, out_truncated),
                    (stderr, err_truncated),
                ) = await asyncio.wait_for(
                    asyncio.gather(out_task, err_task), timeout=2.0
                )
            except TimeoutError:
                out_task.cancel()
                err_task.cancel()
                await asyncio.gather(out_task, err_task, return_exceptions=True)
                stdout, stderr = "", ""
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


class ShellArgs(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    command: str = Field(min_length=1)
    work_dir: str = Field(default=str(SHELL_WORKSPACE))
    timeout: int = Field(default=60, ge=1, le=180)
    return_files: list[str] = Field(
        default_factory=list,
        max_length=10,
        description="要返回前端下载的文件路径，相对路径基于 work_dir。可与创建命令一起提供，或命令验证后再登记。",
    )


async def execute_shell(arguments: ShellArgs) -> dict:
    workspace_root = SHELL_WORKSPACE.resolve()
    workspace_root.mkdir(parents=True, exist_ok=True)
    raw_dir = Path(arguments.work_dir)
    work_dir = (
        raw_dir if raw_dir.is_absolute() else workspace_root / raw_dir
    ).resolve()
    if not work_dir.is_relative_to(workspace_root):
        raise ValueError("工作目录必须位于 workspace 工作区内")
    if not work_dir.is_dir():
        raise ValueError("工作目录不存在")
    if os.name == "nt":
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
    result = await ShellExecutor(work_dir).run(argv, timeout=arguments.timeout)
    artifacts, errors = [], []
    if result["exit_code"] == 0 and not result["timed_out"]:
        storage = LocalFileStorage()
        for filename in arguments.return_files:
            path = Path(filename)
            try:
                artifacts.append(
                    storage.publish(
                        path if path.is_absolute() else work_dir / path,
                        allowed_root=workspace_root,
                    )
                )
            except (OSError, ValueError) as exc:
                errors.append({"path": filename, "error": str(exc)})
    return {
        **result,
        "work_dir": str(work_dir.resolve()),
        "artifacts": artifacts,
        "file_errors": errors,
    }
