"""全异步答案合成器：直接复用规划阶段流式回答、整理公开引用来源与兜底流式生成。"""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from typing import Any
from urllib.parse import urlsplit

from ..client.llm_client import AsyncLLMClient
from ..common.exceptions import AppError, ErrorCode
from ..common.models import AgentEvent, LLMUsage
from ..rag.citation import (
    STRUCTURED_DATA_TYPES,
    extract_cited_ids,
    strip_unknown_citations,
)
from .context import is_shell_tool
from .prompts import STREAM_REPLY_PROMPT

_REGULATORY_RE = re.compile(
    r"(公约|规则|法规|法律|条款|附则|通函|决议|效力|生效|修正案|合规|法定|强制|避碰|"
    r"违法|处罚|义务|海难|碰撞|救助|引航|值班|配员|滞留|进出港报告|船舶登记|简易程序|无害通过|领海|专属经济区|防台风|"
    r"SOLAS|MARPOL|COLREG|STCW|MLC|ISM|ISPS|UNCLOS|IMO|regulation|convention|clause|article|mandatory)",
    re.IGNORECASE,
)

_MAX_FALLBACK_CITATIONS = 8


def is_regulatory_question(question: str | None) -> bool:
    """判断问题是否涉及海事法规、公约条款或合规效力核验。"""
    return bool(question and _REGULATORY_RE.search(question))


def is_structured_data_source(source: dict[str, Any]) -> bool:
    """判断是否属于 AIS / 海洋气象等结构化数据来源。"""
    return source.get("source_type") in STRUCTURED_DATA_TYPES


def is_web_source(source: dict[str, Any]) -> bool:
    return source.get("source_type") in ("search_snippet", "webpage") or str(
        source.get("tool") or ""
    ).startswith("deepseek__")


def is_primary_source(source: dict[str, Any]) -> bool:
    """判断是否属于一手文本资料（本地海事法规/文献 PDF 或完整原网页）。"""
    src_type = source.get("source_type")
    if src_type == "search_snippet" or is_structured_data_source(source):
        return False
    if str(source.get("tool") or "").startswith("deepseek__"):
        return src_type == "webpage" and urlsplit(str(source.get("url") or "")).scheme in ("http", "https")
    return True


def _select_published_citations(
    answer_text: str, candidates: list[dict[str, Any]]
) -> tuple[str, list[dict[str, Any]]]:
    """清理无效引用标签，并优先返回正文显式引用的来源卡片。"""
    valid_ids = {str(s["id"]) for s in candidates if s.get("id")}
    cleaned = strip_unknown_citations(answer_text, valid_ids)
    cited_ids = extract_cited_ids(cleaned, valid_ids)
    if cited_ids:
        cited_set = set(cited_ids)
        return cleaned, [s for s in candidates if str(s.get("id") or "") in cited_set]
    return cleaned, candidates[:_MAX_FALLBACK_CITATIONS]


class AnswerSynthesizer:
    """全异步答案合成器：复用实时流式正文、整理来源卡片并提供流式兜底生成。"""

    def __init__(
        self,
        client: AsyncLLMClient,
        *,
        history: list[dict[str, Any]],
        on_event: Callable[..., None],
        on_token: Callable[[AgentEvent], None] | None = None,
        on_usage: Callable[[LLMUsage], None] | None = None,
        on_model_call: Callable[[], None] | None = None,
        skill_instructions_provider: Callable[[], str] | None = None,
    ) -> None:
        self.client = client
        self.history = history
        self.event = on_event
        self.on_token = on_token
        self.on_usage = on_usage
        self.on_model_call = on_model_call
        self._skill_provider = skill_instructions_provider or (lambda: "")

    @property
    def skill_instructions(self) -> str:
        return self._skill_provider()

    def _emit_answer(self, text: str) -> None:
        if self.on_token is not None:
            self.on_token(AgentEvent.token_event(text, channel="answer"))

    async def synthesize(
        self,
        question: str,
        *,
        direct_reply: str,
        observations: list[dict[str, Any]],
        evidence: list[dict[str, Any]],
        artifacts: list[dict[str, Any]],
        summary: dict[str, Any] | None,
    ) -> tuple[dict[str, Any], str]:
        """复用规划阶段实时流式正文并整理来源；若缺少正文则流式整理兜底。"""
        used_shell = any(
            is_shell_tool(str(obs.get("tool") or "")) and not obs.get("error")
            for obs in observations
        )
        used_operational_tool = any(
            bool(obs.get("tool"))
            and not obs.get("error")
            and str(obs.get("tool")) not in ("knowledge_search", "search_knowledge_documents")
            for obs in observations
        )
        primary_evidence = [s for s in evidence if is_primary_source(s)]
        data_citations = [s for s in evidence if is_structured_data_source(s)]
        web_citations = [s for s in evidence if is_web_source(s) and not is_primary_source(s)]

        # 纯法规类问题完全缺少一手原文且无实测/航图/脚本工具支撑时，提示用户补充依据而非凭记忆编造
        if (
            is_regulatory_question(question)
            and not primary_evidence
            and not data_citations
            and not used_shell
            and not used_operational_tool
        ):
            notice = (
                "当前仅检索到网页搜索摘要，缺少本地海事法规库原文或已抓取的官方网页正文，"
                "无法据此判断法规条款内容或现行效力。请补充官方网页链接或重试以抓取完整原文。"
                if web_citations
                else "当前未检索到支持该海事法规或法律问题的本地原文证据，请补充具体法规名称、条款号或相关资料后重试。"
            )
            self._emit_answer(notice)
            return (
                {
                    "answer": notice,
                    "status": "insufficient",
                    "validation": "insufficient",
                    "citations": web_citations[:6],
                },
                "agent_evidence",
            )

        all_citations = primary_evidence + data_citations + web_citations
        if primary_evidence:
            validation = "evidence_grounded"
            route = "agent_evidence"
        elif data_citations:
            validation = "data_grounded"
            route = "agent_execution" if used_shell else "agent_data"
        elif web_citations:
            validation = "web_grounded"
            route = "agent_execution" if used_shell else "agent_web"
        else:
            validation = "not_evidence_grounded"
            route = "agent_execution" if (used_shell or used_operational_tool) else "direct"

        if direct_reply:
            cleaned, published = _select_published_citations(direct_reply, all_citations)
            return (
                {
                    "answer": cleaned,
                    "status": "answered",
                    "validation": validation,
                    "citations": published,
                },
                route,
            )

        result = await self.stream_reply(
            question,
            execution_summary=summary,
            generated_files=artifacts,
            evidence=evidence or None,
            citations=all_citations,
            validation=validation,
        )
        return result, route

    async def stream_reply(
        self,
        question: str,
        *,
        execution_summary: dict[str, Any] | None = None,
        generated_files: list[dict[str, Any]] | None = None,
        evidence: list[dict[str, Any]] | None = None,
        citations: list[dict[str, Any]] | None = None,
        validation: str = "not_evidence_grounded",
    ) -> dict[str, Any]:
        """实时流式生成中文 Markdown 回答。"""
        self.event("generating")
        messages: list[dict[str, Any]] = [{"role": "system", "content": STREAM_REPLY_PROMPT}]
        for msg in self.history:
            if msg.get("role") in ("user", "assistant"):
                messages.append({"role": msg["role"], "content": str(msg.get("content") or "")})

        payload: dict[str, Any] = {"question": question}
        if self.skill_instructions:
            payload["selected_workflow_skills"] = self.skill_instructions
        if execution_summary:
            payload["execution_summary"] = execution_summary
        if evidence:
            payload["evidence_excerpts"] = [
                {
                    "id": s.get("id"),
                    "title": s.get("title") or s.get("source_file") or s.get("domain"),
                    "url": s.get("url"),
                    "domain": s.get("domain"),
                    "text": (s.get("text") or "")[:3000],
                }
                for s in evidence[:10]
            ]
        if generated_files:
            payload["generated_files"] = [
                {"name": f.get("name"), "media_type": f.get("media_type")} for f in generated_files
            ]
        user_content = question if len(payload) == 1 else json.dumps(payload, ensure_ascii=False)
        messages.append({"role": "user", "content": user_content})

        parts: list[str] = []
        if self.on_model_call is not None:
            self.on_model_call()
        async for chunk in self.client.stream_chat(messages):
            if chunk.delta:
                if chunk.channel == "answer":
                    parts.append(chunk.delta)
                if self.on_token is not None:
                    self.on_token(AgentEvent.token_event(chunk.delta, channel=chunk.channel))
            if chunk.response is not None and self.on_usage is not None:
                self.on_usage(chunk.response.usage)

        raw_answer = "".join(parts).strip()
        if not raw_answer:
            raise AppError(ErrorCode.SERVICE_UNAVAILABLE, "模型未返回有效回答")
        cleaned, published = _select_published_citations(raw_answer, list(citations or ()))
        return {
            "answer": cleaned,
            "status": "answered",
            "validation": validation,
            "citations": published,
        }
