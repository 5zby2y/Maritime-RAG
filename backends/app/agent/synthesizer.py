"""全异步答案合成器：证据分级路由、逐字引文校验（含自动修复与安全拦截）与流式回复。"""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Callable
from typing import Any
from urllib.parse import urlsplit

from ..client.llm_client import AsyncLLMClient
from ..common.exceptions import AppError, ErrorCode, error_message
from ..common.models import AgentEvent, LLMUsage
from ..rag.citation import (
    CITATION_TAG_RE,
    quote_choices,
    render_answer,
    restore_selected_quotes,
    validate_answer,
)
from .context import is_shell_tool
from .prompts import (
    EVIDENCE_SYSTEM_PROMPT,
    FACT_VERIFY_PROMPT,
    REPAIR_INSTRUCTION,
    STREAM_REPLY_PROMPT,
)

logger = logging.getLogger(__name__)

_REGULATORY_RE = re.compile(
    r"(公约|规则|法规|条款|附则|通函|决议|效力|生效|修正案|合规|法定|强制|避碰|"
    r"SOLAS|MARPOL|COLREG|STCW|MLC|ISM|ISPS|IMO|regulation|convention|clause|article|mandatory)",
    re.IGNORECASE,
)


def is_regulatory_question(question: str | None) -> bool:
    """判断问题是否涉及海事法规、公约条款或合规效力核验。"""
    return bool(question and _REGULATORY_RE.search(question))


def is_web_source(source: dict[str, Any]) -> bool:
    return source.get("source_type") in ("search_snippet", "webpage") or str(
        source.get("tool") or ""
    ).startswith("deepseek__")


def is_primary_strict_source(source: dict[str, Any]) -> bool:
    """判断是否属于高可信一手资料（本地法规/文献、AIS/气象实测数据或完整原网页）。"""
    src_type = source.get("source_type")
    if src_type == "search_snippet":
        return False
    if str(source.get("tool") or "").startswith("deepseek__"):
        return src_type == "webpage" and urlsplit(str(source.get("url") or "")).scheme in ("http", "https")
    return True


def has_strict_primary_evidence(
    evidence: list[dict[str, Any]], *, question: str | None = None
) -> bool:
    """判断是否已收集需要走严格引文校验的一手证据。"""
    if any(not is_web_source(s) and is_primary_strict_source(s) for s in evidence):
        return True
    if is_regulatory_question(question):
        return any(is_web_source(s) and is_primary_strict_source(s) for s in evidence)
    return False


def _format_verification_failure(
    strict_evidence: list[dict[str, Any]], artifacts: list[dict[str, Any]]
) -> str:
    """严格引文校验失败时的确定性提示，不输出未经核验的结论。"""
    lines = [
        "已检索到相关海事原始资料，但本次生成结论未能通过严格的逐字原文引文校验，为避免输出不准确或未经核验的法规结论，已拦截未验证正文。"
    ]
    titles = list(
        dict.fromkeys(
            str(s.get("canonical_title") or s.get("title") or s.get("source_file") or s.get("id")).strip()
            for s in strict_evidence[:6]
        )
    )
    if titles:
        lines.append("\n已检索到的原始依据（请展开下方证据来源核对原文，或缩小问题范围重试）：")
        lines.extend(f"- {t}" for t in titles if t)
    names = [str(a["name"]) for a in artifacts if a.get("name")]
    if names:
        lines.append(
            "\n另外，工作区已生成以下文件（由脚本产出，未经逐字法规引文核验，使用前请单独复核文件内容）："
            + "、".join(names)
        )
    return "\n".join(lines)


class AnswerSynthesizer:
    """全异步答案合成器：支持严格逐字引文校验、普通直答复用与流式整理兜底。"""

    def __init__(
        self,
        client: AsyncLLMClient,
        *,
        history: list[dict[str, Any]],
        on_event: Callable[..., None],
        on_token: Callable[[AgentEvent], None] | None = None,
        on_usage: Callable[[LLMUsage], None] | None = None,
        on_model_call: Callable[[], None] | None = None,
        verifier_client: AsyncLLMClient | None = None,
        on_auxiliary_call: Callable[[], None] | None = None,
        skill_instructions_provider: Callable[[], str] | None = None,
    ) -> None:
        self.client = client
        self.verifier_client = verifier_client
        self.history = history
        self.event = on_event
        self.on_token = on_token
        self.on_usage = on_usage
        self.on_model_call = on_model_call
        self.on_auxiliary_call = on_auxiliary_call
        self._skill_provider = skill_instructions_provider or (lambda: "")

    @property
    def skill_instructions(self) -> str:
        return self._skill_provider()

    def _emit_answer(self, text: str) -> None:
        if self.on_token is not None:
            self.on_token(AgentEvent.token_event(text, channel="answer"))

    async def _call_json(
        self,
        client: AsyncLLMClient,
        system: str,
        inputs: dict[str, Any],
        *,
        thinking: bool | None = None,
        is_aux: bool = False,
    ) -> dict[str, Any]:
        counter = self.on_auxiliary_call if is_aux else self.on_model_call
        if counter is not None:
            counter()
        resp = await client.complete_json(system, inputs, thinking=thinking)
        if self.on_usage is not None:
            self.on_usage(resp.usage)
        return resp.data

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
        """按证据等级路由最终回答：严格引文校验 -> 复用规划直答 -> 流式整理兜底。"""
        used_shell = any(
            is_shell_tool(str(obs.get("tool") or "")) and not obs.get("error")
            for obs in observations
        )
        strict_evidence = [s for s in evidence if is_primary_strict_source(s)]
        web_citations = [s for s in evidence if is_web_source(s)]

        # 1. 高可信一手证据：强制走逐字引文校验，失败不降级输出未核验正文
        if strict_evidence and has_strict_primary_evidence(evidence, question=question):
            return await self._synthesize_strict(question, strict_evidence, artifacts, summary)

        # 1.5 法规类问题仅拿到网页搜索摘要（未查本地法规也未抓取原网页）：拒绝凭摘要下法规效力结论
        if is_regulatory_question(question) and web_citations and not strict_evidence:
            notice = (
                "当前仅检索到网页搜索摘要，缺少本地海事法规库原文或已抓取的官方网页正文，"
                "无法据此判断法规条款内容或现行效力。请补充官方网页链接或重试以抓取完整原文。"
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

        # 2. 普通问答 / 纯 Shell / 非法规联网：直接复用规划阶段已流式推送的正文
        if direct_reply:
            route = "agent_execution" if used_shell else ("agent_web" if web_citations else "direct")
            return (
                {
                    "answer": direct_reply,
                    "status": "answered",
                    "validation": "web_grounded" if web_citations else "not_evidence_grounded",
                    "citations": web_citations,
                },
                route,
            )

        # 3. 兜底流式整理（如触发循环熔断或超时）
        result = await self.stream_reply(
            question,
            execution_summary=summary,
            generated_files=artifacts,
            evidence=evidence or None,
            citations=web_citations,
        )
        return result, ("agent_execution" if used_shell else "direct")

    async def _synthesize_strict(
        self,
        question: str,
        strict_evidence: list[dict[str, Any]],
        artifacts: list[dict[str, Any]],
        summary: dict[str, Any] | None,
    ) -> tuple[dict[str, Any], str]:
        produced, errors = await self.generate_verified(
            question, strict_evidence, generated_files=artifacts, execution_summary=summary
        )
        if produced is not None:
            data, ids = produced
            if data["status"] == "insufficient":
                limitations = str(data.get("limitations") or "").strip()
                text = (
                    f"现有证据不足以回答该问题。\n\n{limitations}"
                    if limitations
                    else "现有证据不足以回答该问题，请补充更具体的条款名称、船舶 MMSI 或时间范围后重试。"
                )
                self._emit_answer(text)
                return {"answer": text, "status": "insufficient", "validation": "insufficient", "citations": []}, "agent_evidence"

            text = render_answer(data)
            if artifacts:
                text += "\n\n> 注：以上正文结论已通过逐字引文校验；附件文件由代码工具生成，请在使用前单独复核文件内容。"
            self._emit_answer(text)
            return (
                {
                    "answer": text,
                    "status": data["status"],
                    "validation": "passed",
                    "citations": [s for s in strict_evidence if s["id"] in ids],
                },
                "agent_evidence",
            )

        notice = _format_verification_failure(strict_evidence, artifacts)
        self._emit_answer(notice)
        result: dict[str, Any] = {
            "answer": notice,
            "status": "invalid",
            "validation": "failed",
            "citations": strict_evidence[:6],
        }
        if errors:
            result["validation_errors"] = errors
        return result, "agent_evidence"

    async def _verify_semantic(
        self,
        question: str,
        claims: list[dict[str, Any]],
        evidence: list[dict[str, Any]] | None = None,
    ) -> None:
        """辅助模型语义核验：检查结论与引用原文在条件、数值和义务强度上的一致性。"""
        if self.verifier_client is None or not claims:
            return
        sources = {e["id"]: e for e in (evidence or ()) if e.get("id")}
        items: list[dict[str, Any]] = []
        for idx, c in enumerate(claims):
            # validate_answer 已确保每条 quote 为对应来源逐字子串；语义核验传完整引用切片，避免漏掉同段主语/日期或长 JSON 尾部
            seen_sids: set[str] = set()
            quotes: list[str] = []
            for s in c.get("support") or ():
                sid = str(s.get("source") or "")
                if sid in seen_sids:
                    continue
                if src := sources.get(sid):
                    seen_sids.add(sid)
                    limit = 16000 if src.get("source_type") in ("ais_database", "weather_data") else 6000
                    quotes.append(str(src.get("text") or "")[:limit])
                elif s.get("quote"):
                    quotes.append(str(s["quote"]))
            items.append({"claim_index": idx, "claim": str(c.get("text") or ""), "quotes": quotes})

        try:
            verdict = await self._call_json(
                self.verifier_client,
                FACT_VERIFY_PROMPT,
                {"question": question, "items": items},
                thinking=False,
                is_aux=True,
            )
        except Exception as exc:  # noqa: BLE001
            if isinstance(exc, AppError) and not exc.retryable:
                raise
            logger.warning("语义一致性辅助核验失败：%s", exc)
            raise ValueError(f"语义一致性辅助核验失败：{error_message(exc)}") from exc

        if verdict.get("passed") is not True:
            reasons = [
                str(i.get("reason") if isinstance(i, dict) else i).strip()
                for i in (verdict.get("issues") or [])[:4]
                if i
            ]
            raise ValueError("语义一致性核验未通过：" + ("；".join(r for r in reasons if r) or "结论与原文存在语义偏差"))

    async def generate_verified(
        self,
        question: str,
        evidence: list[dict[str, Any]],
        *,
        generated_files: list[dict[str, Any]] | None = None,
        execution_summary: dict[str, Any] | None = None,
    ) -> tuple[tuple[dict[str, Any], list[str]] | None, list[str]]:
        """生成带逐字 quote 的结构化回答；校验不通过时最多自动修复 2 次。"""
        self.event("generating")
        inputs: dict[str, Any] = {"history": self.history, "question": question, "evidence": evidence}
        if self.skill_instructions:
            inputs["selected_workflow_skills"] = self.skill_instructions
        if execution_summary:
            inputs["execution_summary"] = execution_summary
        if generated_files:
            inputs["application_state"] = {
                "generated_files": [
                    {"name": f.get("name"), "media_type": f.get("media_type")} for f in generated_files
                ]
            }

        errors: list[str] = []
        try:
            data = await self._call_json(self.client, EVIDENCE_SYSTEM_PROMPT, inputs)
        except Exception as exc:  # noqa: BLE001
            if isinstance(exc, AppError) and not exc.retryable:
                raise
            return None, [error_message(exc)]

        for attempt in range(3):
            try:
                validated = validate_answer(data, evidence, question=question)
                if validated[0]["status"] != "insufficient":
                    await self._verify_semantic(question, validated[0]["claims"], evidence)
                return validated, errors
            except ValueError as exc:
                errors.append(str(exc))
                self.event("validating", attempt=attempt + 1, reason=str(exc))
                if attempt == 2:
                    break
                choices = quote_choices(evidence)
                repair_inputs = {
                    **inputs,
                    "repair_instruction": REPAIR_INSTRUCTION,
                    "verbatim_quote_choices": choices,
                    "previous_answer": data,
                    "validation_error": str(exc),
                }
                try:
                    repaired = await self._call_json(self.client, EVIDENCE_SYSTEM_PROMPT, repair_inputs)
                except Exception as repair_exc:  # noqa: BLE001
                    if isinstance(repair_exc, AppError) and not repair_exc.retryable:
                        raise
                    errors.append(error_message(repair_exc))
                    break
                data = restore_selected_quotes(repaired, choices)
        return None, errors

    async def stream_reply(
        self,
        question: str,
        *,
        execution_summary: dict[str, Any] | None = None,
        generated_files: list[dict[str, Any]] | None = None,
        evidence: list[dict[str, Any]] | None = None,
        citations: list[dict[str, Any]] | None = None,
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

        answer = re.sub(r"[ \t]*" + CITATION_TAG_RE.pattern, "", "".join(parts)).strip()
        if not answer:
            raise AppError(ErrorCode.SERVICE_UNAVAILABLE, "模型未返回有效回答")
        return {
            "answer": answer,
            "status": "answered",
            "validation": "not_evidence_grounded",
            "citations": list(citations or []),
        }
