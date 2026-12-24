"""统一日志初始化配置（供 FastAPI 服务端与离线 CLI 命令行共用）。"""

from __future__ import annotations

import logging


def configure_logging(level: str | int = logging.INFO) -> None:
    """按指定级别（支持字符串如 'INFO'/'DEBUG' 或整型常量）初始化根日志格式。"""
    resolved = (
        logging.getLevelNamesMapping().get(level.strip().upper(), logging.INFO)
        if isinstance(level, str)
        else level
    )
    logging.basicConfig(
        level=resolved,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    logging.getLogger().setLevel(resolved)
