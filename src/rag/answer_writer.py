"""Generate answers and repair citations against the supplied evidence."""

import asyncio
import re
from src.clients.deepseek_client import SYSTEM_PROMPT
from src.rag.evidence import general_answer_text, validate_answer

QUOTE_CHOICE_LEN = 120
QUOTE_CHOICES_PER_SOURCE = 100
QUOTE_CHOICES_TOTAL = 300

def quote_choices(evidence):
    """Give repairs short verbatim spans; no rewriting or punctuation normalization.

    Every choice is echoed back to the model, so the payload is capped: long
    evidence gets a per-source quota instead of the full limit for each source.
    """
    per_source = max(1, min(QUOTE_CHOICES_PER_SOURCE, QUOTE_CHOICES_TOTAL // max(1, len(evidence))))
    choices = []
    for source in evidence:
        spans = [s.strip() for s in re.split(r"(?<=[。；;\n])", source["text"]) if s.strip()]
        choices.append(
            {
                "source": source["id"],
                "quotes": [
                    span[start : start + QUOTE_CHOICE_LEN]
                    for span in spans
                    for start in range(0, len(span), QUOTE_CHOICE_LEN)
                ][:per_source],
            }
        )
    return choices

def restore_selected_quotes(data, choices):
    lookup = {item["source"]: item["quotes"] for item in choices}
    if not isinstance(data, dict):
        return data
    for claim in data.get("claims", []) if isinstance(data.get("claims"), list) else []:
        if not isinstance(claim, dict) or not isinstance(claim.get("support"), list):
            continue
        for support in claim["support"]:
            if not isinstance(support, dict):
                continue
            index = support.get("quote_index")
            source = support.get("source")
            quotes = lookup.get(source, []) if isinstance(source, str) else []
            if type(index) is int and 0 <= index < len(quotes):
                support["quote"] = quotes[index]
    return data


class AnswerWriter:
    def __init__(self, client, *, history, on_event):
        self.client = client
        self.history = history
        self.event = on_event

    async def generate(self, question, evidence):
        self.event("generating")
        prompt = (
            SYSTEM_PROMPT
            + """\n本次evidence可能包含PDF、网页、搜索摘要和自定义工具结果。
搜索摘要不能代替已核实的原始网页；计算输出不等于法规。
对话history不是证据；只引用本次S编号。不可编造页码、URL、版本效力。"""
        )
        response = await asyncio.to_thread(
            self.client.complete_json,
            prompt,
            {"question": question, "history": self.history, "evidence": evidence},
        )
        validation_errors = []
        for attempt in range(3):
            try:
                return validate_answer(response["data"], evidence), validation_errors
            except ValueError as exc:
                validation_errors.append(str(exc))
                self.event("validating", attempt=attempt + 1, reason=str(exc))
                if attempt == 2:
                    break
                choices = quote_choices(evidence)
                response = await asyncio.to_thread(
                    self.client.complete_json,
                    prompt
                    + """\n修复support：使用 {"source":"S1","quote_index":0}，
quote_index必须是verbatim_quote_choices指定source的下标；程序自动恢复原文。
每个结论只保留有直接证据的事实。不允许凭模型记忆补充事实。""",
                    {
                        "question": question, "history": self.history, "evidence": evidence,
                        "verbatim_quote_choices": choices,
                        "previous_answer": response["data"], "validation_error": str(exc),
                    },
                )
                response["data"] = restore_selected_quotes(response["data"], choices)
        return None, validation_errors

    async def general(self, question):
        self.event("generating")
        response = await asyncio.to_thread(
            self.client.generate_general, question, history=self.history
        )
        answer = general_answer_text(response["data"])
        return {
            "answer": "【通用知识回答，非知识库或工具证据】\n\n" + answer,
            "status": "general_knowledge", "validation": "not_evidence_grounded",
            "citations": [],
        }

