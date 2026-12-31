"""受控本地 Shell 执行工具（shell）：环境变量脱敏、进程树强杀与附件发布。"""

from __future__ import annotations

import asyncio
import os
import signal
import subprocess
from contextlib import suppress
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from ...config.settings import WORKSPACE_DIR
from ..registry import ToolSpec

_SENSITIVE_PREFIXES = ("DEEPSEEK_", "OPENAI_", "ANTHROPIC_", "EMBEDDING_", "PG", "DATABASE_", "DB_")
_SENSITIVE_MARKERS = ("KEY", "SECRET", "TOKEN", "PASSWORD")
_MAX_CAPTURE_BYTES = 16_000
_PIPE_DRAIN_TIMEOUT = 5.0

SHELL_DESCRIPTION = (
    "在 workspace 内执行 Shell 命令或 Python 脚本（预装 pandas/pyarrow/numpy/matplotlib/PIL，"
    "已通过 MPLCONFIGDIR 预配置中文字体含 sans-serif/monospace）。"
    "适用于数据处理、格式转换、统计计算、AIS CSV 绘图及报告生成；查法规、查 AIS、联网、看目录或读文本时优先用对应专用工具。"
    "matplotlib 绘图含表格时请用 ax.table 或分列坐标排版，保存时加 bbox_inches='tight' 与 pad_inches=0.25 防止右侧文字裁切。"
    "交付给用户的生成文件须写入 return_files；返回 exit_code、timed_out、stdout、stderr、artifacts 及 file_errors。"
)

_MPL_CONFIG_DIR = WORKSPACE_DIR / ".mplconfig"
_MPL_RC_CONTENT = (
    "font.family: sans-serif\n"
    "font.sans-serif: Microsoft YaHei, SimHei, SimSun, Noto Sans CJK SC, DejaVu Sans\n"
    "font.serif: SimSun, Microsoft YaHei, DejaVu Serif\n"
    "font.monospace: SimSun, SimHei, Microsoft YaHei, DejaVu Sans Mono\n"
    "axes.unicode_minus: False\n"
)


def _ensure_mpl_config_dir() -> str:
    """在 workspace/.mplconfig 下写入支持中文字体（含等宽字体）的 matplotlibrc，避免绘图中出现中文方框。"""
    _MPL_CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    rc_file = _MPL_CONFIG_DIR / "matplotlibrc"
    if not rc_file.is_file() or rc_file.read_text(encoding="utf-8") != _MPL_RC_CONTENT:
        rc_file.write_text(_MPL_RC_CONTENT, encoding="utf-8")
    return str(_MPL_CONFIG_DIR.resolve())


def sanitize_env(base_env: dict[str, str] | None = None) -> dict[str, str]:
    """剔除密钥、数据库凭证与模型 API Token，防止子进程泄露敏感环境变量。"""
    source = os.environ if base_env is None else base_env
    return {
        k: v
        for k, v in source.items()
        if not (k.upper().startswith(_SENSITIVE_PREFIXES) or any(m in k.upper() for m in _SENSITIVE_MARKERS))
    }


async def _terminate_process(process: asyncio.subprocess.Process, *, force_group: bool = False) -> None:
    if process.returncode is not None and not force_group:
        return
    if os.name == "nt":
        killer = await asyncio.create_subprocess_exec(
            "taskkill", "/PID", str(process.pid), "/T", "/F",
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            creationflags=subprocess.CREATE_NO_WINDOW,
        )
        try:
            await asyncio.wait_for(killer.wait(), timeout=5.0)
        except TimeoutError:
            killer.kill()
            await killer.wait()
    else:
        with suppress(ProcessLookupError):
            os.killpg(process.pid, signal.SIGKILL)
    if process.returncode is None:
        process.kill()
        await process.wait()


async def _capture_stream(stream: asyncio.StreamReader | None) -> tuple[str, bool]:
    if stream is None:
        return "", False
    data, total = bytearray(), 0
    while chunk := await stream.read(4096):
        total += len(chunk)
        data.extend(chunk)
        if len(data) > _MAX_CAPTURE_BYTES:
            del data[:-_MAX_CAPTURE_BYTES]
    return data.decode("utf-8", errors="replace"), total > _MAX_CAPTURE_BYTES


async def _run_shell(argv: list[str], work_dir: Path, *, timeout: int = 30) -> dict[str, Any]:
    """异步执行子进程：有界输出捕获，超时或取消时终止整棵进程树。"""
    spawn_opts: dict[str, Any] = (
        {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW}
        if os.name == "nt"
        else {"start_new_session": True}
    )
    env = sanitize_env()
    env.setdefault("MPLCONFIGDIR", _ensure_mpl_config_dir())
    process = await asyncio.create_subprocess_exec(
        *argv,
        cwd=work_dir,
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        **spawn_opts,
    )
    out_task = asyncio.create_task(_capture_stream(process.stdout))
    err_task = asyncio.create_task(_capture_stream(process.stderr))

    async def drain(limit: float) -> tuple[str, str, bool] | None:
        try:
            (out, out_cut), (err, err_cut) = await asyncio.wait_for(asyncio.gather(out_task, err_task), timeout=limit)
            return out, err, (out_cut or err_cut)
        except TimeoutError:
            out_task.cancel()
            err_task.cancel()
            await asyncio.gather(out_task, err_task, return_exceptions=True)
            return None

    timed_out = False
    try:
        async with asyncio.timeout(timeout):
            await process.wait()
        drained = await drain(_PIPE_DRAIN_TIMEOUT)
        if drained is None:
            await _terminate_process(process, force_group=True)
            stdout, stderr, truncated = "", "子进程退出后仍有后台进程占用输出管道，已强制截断", True
        else:
            stdout, stderr, truncated = drained
    except TimeoutError:
        timed_out = True
        await _terminate_process(process)
        stdout, stderr, truncated = (await drain(2.0)) or ("", "", False)
    except asyncio.CancelledError:
        await _terminate_process(process)
        out_task.cancel()
        err_task.cancel()
        await asyncio.gather(out_task, err_task, return_exceptions=True)
        raise

    return {
        "exit_code": process.returncode,
        "timed_out": timed_out,
        "stdout": stdout,
        "stderr": stderr,
        "truncated": truncated,
    }


class ShellArgs(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    command: str = Field(min_length=1, description="要执行的 Shell 命令或脚本内容。")
    work_dir: str = Field(default=".", description="位于 workspace 内的工作目录路径。")
    timeout: int = Field(default=60, ge=1, le=180, description="命令超时时间（秒）。")
    return_files: list[str] = Field(
        default_factory=list, max_length=10, description="需发布下载的 workspace 内交付文件路径列表（相对 work_dir）。"
    )


def make_shell_tool(file_storage: Any, *, workspace_dir: Path = WORKSPACE_DIR) -> ToolSpec:
    """构造 shell 工具规格（read_only=False 强制串行屏障）。"""
    workspace_root = Path(workspace_dir).resolve()

    async def _handle(args: ShellArgs) -> dict[str, Any]:
        workspace_root.mkdir(parents=True, exist_ok=True)
        raw_dir = Path(args.work_dir)
        work_dir = (raw_dir if raw_dir.is_absolute() else workspace_root / raw_dir).resolve()
        if not work_dir.is_relative_to(workspace_root):
            raise ValueError("工作目录必须位于 workspace 工作区内")
        if not work_dir.is_dir():
            raise ValueError("工作目录不存在")

        argv = (
            [
                "powershell.exe", "-NoProfile", "-NonInteractive", "-Command",
                "[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new(); " + args.command,
            ]
            if os.name == "nt"
            else ["/bin/sh", "-c", args.command]
        )
        result = await _run_shell(argv, work_dir, timeout=args.timeout)
        artifacts, file_errors = [], []
        if result["exit_code"] == 0 and not result["timed_out"]:
            for filename in args.return_files:
                candidate = Path(filename)
                target = candidate if candidate.is_absolute() else work_dir / candidate
                try:
                    artifacts.append(await asyncio.to_thread(file_storage.publish, target, allowed_root=workspace_root))
                except (OSError, ValueError) as exc:
                    file_errors.append({"path": filename, "error": str(exc)})
        return {**result, "work_dir": str(work_dir), "artifacts": artifacts, "file_errors": file_errors}

    return ToolSpec(
        name="shell",
        description=SHELL_DESCRIPTION,
        args_model=ShellArgs,
        handler=_handle,
        source="native",
        category="shell",
        read_only=False,
    )
