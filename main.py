"""项目启动入口，同时启动前端开发服务器和 FastAPI 后端。"""

from __future__ import annotations

import os
import signal
import subprocess
from pathlib import Path

from backends.app.main import build_base_url, parse_args
from backends.app.main import main as backend_main

PROJECT_ROOT = Path(__file__).resolve().parent


def _stop_frontend(process: subprocess.Popen[bytes]) -> None:
    if process.poll() is not None:
        return
    if os.name == "nt":
        subprocess.run(
            ["taskkill", "/PID", str(process.pid), "/T", "/F"],
            check=False,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        return
    try:
        os.killpg(process.pid, signal.SIGTERM)
        process.wait(timeout=10)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass


def main() -> None:
    """先解析参数，再启动前端开发服务器与 FastAPI 后端。"""
    args = parse_args()
    backend_url = build_base_url(args.host, args.port)
    frontend = subprocess.Popen(
        ["npm.cmd" if os.name == "nt" else "npm", "run", "dev"],
        cwd=PROJECT_ROOT / "frontend",
        env={**os.environ, "API_PROXY_TARGET": backend_url},
        start_new_session=(os.name != "nt"),
    )
    print("前端地址：http://127.0.0.1:5173")
    try:
        backend_main()
    finally:
        _stop_frontend(frontend)


if __name__ == "__main__":
    main()
