"""公共数据模型：HTTP 请求 DTO、统一 SSE 运行事件与 LLM 结构化响应。"""

from __future__ import annotations

from collections.abc import Callable
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, StrictBool, StrictStr

# 前端下拉框可选模型清单：(模型 ID, 展示名称)；空字符串表示使用服务端默认模型
CHAT_MODELS: tuple[tuple[str, str], ...] = (
    ("", "默认模型"),
    ("deepseek-flash", "DeepSeek Flash"),
    ("deepseek-v4-pro", "DeepSeek V4 Pro"),
)

# 通用短标识符类型（用于 session_id、job_id、request_id）
Identifier = Annotated[StrictStr, Field(min_length=1, max_length=128)]


# ---------------------------------------------------------------------------
# 1. HTTP 请求入参 DTO（由 controller 层直接校验）
# ---------------------------------------------------------------------------


_ALLOWED_MODELS: frozenset[str] = frozenset(item[0] for item in CHAT_MODELS)


class AnswerOptions(BaseModel):
    """单次问答的高级选项（模型、深度思考、联网搜索与显式启用的技能）。"""

    model_config = ConfigDict(extra="forbid")

    model: StrictStr = ""
    thinking: StrictBool = False
    web_search: StrictBool = True
    skills: list[StrictStr] = Field(default_factory=list, max_length=3)

    @classmethod
    def normalize(
        cls,
        value: AnswerOptions | dict[str, Any] | None = None,
        *,
        check_model: bool = False,
    ) -> AnswerOptions:
        """统一规范化前端/内部传入的问答选项（技能去重裁剪 + 可选模型白名单校验）。"""
        if isinstance(value, cls) and not check_model:
            return value
        raw = value.model_dump() if isinstance(value, cls) else dict(value or {})
        if isinstance(raw.get("skills"), list):
            if any(not isinstance(item, str) for item in raw["skills"]):
                raise ValueError("skills 元素必须为字符串")
            raw["skills"] = list(dict.fromkeys(s for item in raw["skills"] if (s := item.strip())))[:3]
        opts = cls.model_validate(raw)
        if check_model and opts.model not in _ALLOWED_MODELS:
            raise ValueError("请选择列表中的模型")
        return opts


class AskRequest(BaseModel):
    """POST /api/ask/stream 的请求体。"""

    model_config = ConfigDict(extra="forbid")

    session: Identifier
    question: Annotated[StrictStr, Field(min_length=1, max_length=2000)]
    request_id: Identifier | None = None  # 前端幂等键，防止网络重发创建重复任务
    options: AnswerOptions | None = None
    map_context: dict[str, Any] | None = None  # 海图大屏当前选中的结构化对象上下文


class SessionRequest(BaseModel):
    """会话操作接口（/api/clear、/api/delete）的请求体。"""

    model_config = ConfigDict(extra="forbid")

    session: Identifier


class CancelRequest(BaseModel):
    """POST /api/cancel 取消后台任务的请求体。"""

    model_config = ConfigDict(extra="forbid")

    job: Identifier


class SearchRequest(BaseModel):
    """POST /api/search 知识库混合检索的请求体。"""

    model_config = ConfigDict(extra="forbid", strict=True)

    query: str = Field(min_length=1, max_length=2000)
    top_k: int = Field(default=5, ge=1, le=100)
    strategy: Literal["hybrid", "dense", "lexical"] | None = None
    source_file: str | None = None  # 可选：限定单份文档文件名
    neighbor_window: int = Field(default=1, ge=0, le=3)  # 前后邻块扩展窗口大小


# ---------------------------------------------------------------------------
# 2. 统一运行事件模型（服务 SSE 流式推送）
# ---------------------------------------------------------------------------


class AgentEvent(BaseModel):
    """Agent 与任务执行过程中的标准事件载荷。"""

    type: Literal["stage", "token", "complete", "error"] = "stage"
    stage: str = ""
    data: dict[str, Any] = Field(default_factory=dict)
    event_id: int | None = None

    @classmethod
    def stage_event(cls, stage: str, **data: Any) -> AgentEvent:
        """构造阶段进度事件（如 planning / tool_running / generating）。"""
        return cls(type="stage", stage=stage, data=data)

    @classmethod
    def token_event(
            cls,
            delta: str,
            *,
            channel: Literal["answer", "thinking"] = "answer",
    ) -> AgentEvent:
        """构造流式文本增量事件（区分正文 answer 与思考链 thinking）。"""
        return cls(
            type="token",
            stage="token",
            data={"delta": delta, "channel": channel},
        )

    @classmethod
    def complete_event(cls, job_id: str, result: dict[str, Any]) -> AgentEvent:
        """构造任务完成事件，携带完整最终问答结果。"""
        return cls(
            type="complete",
            stage="complete",
            data={"job_id": job_id, "result": result},
        )

    @classmethod
    def error_event(cls, error: str, *, code: int | None = None) -> AgentEvent:
        """构造失败/错误事件。"""
        payload: dict[str, Any] = {"error": error}
        if code is not None:
            payload["code"] = code
        return cls(type="error", stage="failed", data=payload)

    def to_sse_payload(self) -> dict[str, Any]:
        """转换为 SSE `data:` 行中的 JSON 载荷。"""
        if self.type == "stage":
            return {"stage": self.stage, **self.data}
        return dict(self.data)


# 运行时事件回调函数类型：接收强类型 AgentEvent
EventSink = Callable[[AgentEvent], None]


# ---------------------------------------------------------------------------
# 3. LLM 统一结构化返回模型（屏蔽 DeepSeek / OpenAI / Claude 协议差异）
# ---------------------------------------------------------------------------


class LLMUsage(BaseModel):
    """单次模型调用的 Token 消耗与前缀缓存命中统计。"""

    prompt_tokens: int = 0
    completion_tokens: int = 0
    prompt_cache_hit_tokens: int = 0
    total_tokens: int = 0


class ToolCallRequest(BaseModel):
    """解析并校验后的单个 Function Calling 工具调用请求。"""

    id: str
    name: str
    arguments: dict[str, Any] | None = None
    invalid_error: str | None = None  # 模型输出非法 JSON 参数时的错误提示


class LLMToolResponse(BaseModel):
    """支持工具调用（Function Calling）的模型返回结果。"""

    content: str = ""
    reasoning_content: str = ""  # 思考链正文（DeepSeek 思考模式下同轮工具调用须原样回传）
    tool_calls: list[ToolCallRequest] = Field(default_factory=list)
    raw_tool_calls: list[dict[str, Any]] = Field(default_factory=list)  # 原始结构，回写对话上下文用
    assistant_message: dict[str, Any] = Field(default_factory=dict)  # 完整助手消息，透传厂商字段用
    finish_reason: str | None = None
    model: str = ""
    usage: LLMUsage = Field(default_factory=LLMUsage)


class LLMJsonResponse(BaseModel):
    """JSON 对象模式调用的返回结果（用于引文合成、记忆压缩、精排等）。"""

    data: dict[str, Any]
    model: str = ""
    usage: LLMUsage = Field(default_factory=LLMUsage)


class StreamChunk(BaseModel):
    """流式对话输出时的单个增量分片（承载思考链、正文与终态汇总）。"""

    delta: str = ""
    channel: Literal["answer", "thinking"] = "answer"
    response: LLMToolResponse | None = None  # 流正常结束时聚合完成的完整响应
