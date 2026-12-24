"""配置层统一导出：全局配置 Settings、IoC 容器 AppContainer、日志初始化与路径常量。"""

from .container import AppContainer
from .logging import configure_logging
from .settings import (
    BACKEND_ROOT,
    CONFIG_DIR,
    DATA_DIR,
    DEFAULT_MCP_CONFIG,
    DEFAULT_SESSIONS_DB,
    ENV_FILE,
    GENERATED_DIR,
    MIGRATIONS_DIR,
    PROJECT_ROOT,
    SKILLS_DIR,
    WORKSPACE_DIR,
    Settings,
)

__all__ = [
    "BACKEND_ROOT",
    "CONFIG_DIR",
    "DATA_DIR",
    "DEFAULT_MCP_CONFIG",
    "DEFAULT_SESSIONS_DB",
    "ENV_FILE",
    "GENERATED_DIR",
    "MIGRATIONS_DIR",
    "PROJECT_ROOT",
    "SKILLS_DIR",
    "WORKSPACE_DIR",
    "AppContainer",
    "Settings",
    "configure_logging",
]
