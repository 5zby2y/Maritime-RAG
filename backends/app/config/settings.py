"""应用路径常量与全局配置中心（自动加载 backends/.env 与环境变量）。"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

BACKEND_ROOT = Path(__file__).resolve().parents[2]         # backends/ 后端根目录
PROJECT_ROOT = BACKEND_ROOT.parent                         # 项目根目录（Maritime-RAG/）
CONFIG_DIR = BACKEND_ROOT / "config"                       # 后端配置目录（mcp.json、document_catalog.json 等）
DEFAULT_MCP_CONFIG = CONFIG_DIR / "mcp.json"               # 默认 MCP 服务与工具白名单配置文件
MIGRATIONS_DIR = BACKEND_ROOT / "migrations"               # PostgreSQL 建表与迁移 SQL 目录
SKILLS_DIR = BACKEND_ROOT / "skills"                       # 领域工作流技能目录（SKILL.md）
ENV_FILE = BACKEND_ROOT / ".env"                           # 本地开发环境变量文件（可选）

DATA_DIR = PROJECT_ROOT / "data"                           # 项目数据根目录（PDF、切片、向量、AIS 等）
DEFAULT_AIS_DATA_DIR = DATA_DIR / "ais"                    # 默认 AIS Parquet 数据目录
DEFAULT_WEATHER_DATA_DIR = DATA_DIR / "weather"            # 默认海洋气象（ERA5）与台风数据目录
DEFAULT_CHART_DATA_DIR = DATA_DIR / "chart"                # 默认 IHO S-100 电子海图数据目录（s101/s102）
DEFAULT_RESEARCH_BEHAVIOR_CONFIG_DIR = Path(r"E:\pythonCode\wang_suggestion\1015\stage3\configs")
DEFAULT_RESEARCH_ERA5_WAVE_EXTRA_DIR = Path(r"E:\pythonCode\wang_suggestion\next\data\era5")
DEFAULT_RESEARCH_HRL_CACHE_DIR = Path(r"E:\pythonCode\wang_suggestion\next\data\cache")
DEFAULT_RESEARCH_HRL_CHECKPOINT_DIR = Path(r"E:\pythonCode\wang_suggestion\next\results\checkpoints")
DEFAULT_OPENS100_BRIDGE_BIN = (
    PROJECT_ROOT / "native" / "opens100_bridge" / "build" / "opens100_bridge.exe"
)
DEFAULT_OPENS100_FC_PATH = DEFAULT_CHART_DATA_DIR / "fc" / "S-101_FC.xml"
GENERATED_DIR = DATA_DIR / "generated"                     # Agent 生成并发布供前端下载的附件目录
WORKSPACE_DIR = PROJECT_ROOT / "workspace"                 # Agent Shell / 文件工具的隔离工作区根目录
DEFAULT_SESSIONS_DB = DATA_DIR / "chat" / "sessions.sqlite3"  # 会话与历史问答 SQLite 数据库路径


class Settings(BaseSettings):
    """强类型全局配置对象。"""

    model_config = SettingsConfigDict(
        env_file=ENV_FILE,
        env_file_encoding="utf-8-sig",
        env_ignore_empty=True,
        extra="ignore",
        case_sensitive=False,
        populate_by_name=True,
    )

    db_host: str = ""
    db_port: int = 5432
    db_name: str = ""
    db_user: str = ""
    db_password: SecretStr = SecretStr("")
    db_connect_timeout: int = 10
    ais_data_dir: Path = DEFAULT_AIS_DATA_DIR
    weather_data_dir: Path = DEFAULT_WEATHER_DATA_DIR
    chart_data_dir: Path = DEFAULT_CHART_DATA_DIR
    research_behavior_config_dir: Path = DEFAULT_RESEARCH_BEHAVIOR_CONFIG_DIR
    research_era5_wave_extra_dir: Path = DEFAULT_RESEARCH_ERA5_WAVE_EXTRA_DIR
    research_hrl_cache_dir: Path = DEFAULT_RESEARCH_HRL_CACHE_DIR
    research_hrl_checkpoint_dir: Path = DEFAULT_RESEARCH_HRL_CHECKPOINT_DIR
    opens100_bridge_bin: Path = DEFAULT_OPENS100_BRIDGE_BIN
    opens100_fc_path: Path = DEFAULT_OPENS100_FC_PATH

    deepseek_api_key: SecretStr = SecretStr("")
    deepseek_base_url: str = "https://api.deepseek.com"
    deepseek_model: str = "deepseek-v4-pro"
    fast_model: str = "deepseek-flash"
    deepseek_timeout: float = 120.0
    deepseek_max_tokens: int = 8192
    deepseek_thinking_max_tokens: int = 32768

    model_cache_dir: str = Field(default="", alias="MARITIME_MODEL_CACHE")
    retrieval_strategy: Literal["hybrid", "dense", "lexical"] = "hybrid"
    enable_shell: bool = False
    cors_origins_raw: str = Field(
        default="http://localhost:5173,http://127.0.0.1:5173", alias="CORS_ORIGINS"
    )
    disabled_mcp_servers_raw: str = Field(default="", alias="DISABLED_MCP_SERVERS")
    mcp_base_url: str = "http://127.0.0.1:8000/mcp"
    mcp_config_path: Path = DEFAULT_MCP_CONFIG
    langfuse_public_key: str = ""
    langfuse_secret_key: SecretStr = SecretStr("")
    langfuse_base_url: str = "https://cloud.langfuse.com"
    log_level: str = "INFO"

    @property
    def cors_origins(self) -> list[str]:
        return [s.strip() for s in self.cors_origins_raw.split(",") if s.strip()]

    @property
    def disabled_mcp_servers(self) -> set[str]:
        return {s.strip() for s in self.disabled_mcp_servers_raw.split(",") if s.strip()}

    @property
    def deepseek_chat_url(self) -> str:
        base = self.deepseek_base_url.strip().rstrip("/").removesuffix("/chat/completions")
        return f"{base}/chat/completions"

    @classmethod
    def load(cls, env_file: str | Path = ENV_FILE, **overrides: object) -> Settings:
        # noinspection PyArgumentList
        return cls(_env_file=Path(env_file), **overrides)
