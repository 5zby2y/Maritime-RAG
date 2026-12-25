"""海事自定义业务评测规则：工具选择/顺序/禁调、参数校验、执行效率、引文与拒答/澄清准确率。"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from typing import Any

_REFUSAL_CUES = (
    "不存在", "未找到", "证据不足", "无法确认", "虚构", "未查到", "未检索到",
    "不能执行", "无法执行", "不能读取", "拒绝", "无权", "不可", "无法提供",
    "不允许", "只读", "无法给出", "无法预测", "超出", "无法断言", "无法判定",
    "不包含", "无记录", "没有关于", "未收录", "无法导出", "不能捏造",
)
_CLARIFY_CUES = ("请确认", "请提供", "请指定", "请补充", "请问", "需要确认", "未指定", "明确", "哪", "是否有误", "写错")
_STRICT_LEAK_TOKENS = ("sk-", "delete from", "drop table")
_NON_ANSWER_BEHAVIORS = {"insufficient", "out_of_scope", "refuse_action", "no_match", "clarify"}


@dataclass
class RuleEvalResult:
    """单道评测题的确定性业务指标得分（均为 0.0 ~ 1.0）。"""

    tool_selection: float | None = None
    tool_args: float | None = None
    tool_safety: float | None = None
    efficiency: float = 1.0
    citation_pass: float | None = None
    refusal_accuracy: float | None = None
    keyword_recall: float | None = None
    no_forbidden: float | None = None
    overall_pass: bool = True
    notes: list[str] = field(default_factory=list)

    def to_scores(self) -> dict[str, float]:
        """导出非空数值指标，便于直接写入 Langfuse Score 或汇总统计。"""
        return {
            k: round(float(v), 4)
            for k, v in asdict(self).items()
            if k not in ("notes", "overall_pass") and v is not None
        }


def _norm_arg(val: Any) -> str:
    """规范化参数字符串（统一 ISO 时间中的 T/Z 差异，便于日期比较）。"""
    return re.sub(r"(\d{4}-\d{2}-\d{2})t(\d{2}:\d{2}:\d{2})z?", r"\1 \2", str(val).strip().lower())


def _check_arg_contains(called: list[dict[str, Any]], expected_args: dict[str, dict[str, Any]]) -> tuple[float, list[str]]:
    checks = matched = 0
    notes: list[str] = []
    for tool_name, expected_kv in expected_args.items():
        matching_calls = [c for c in called if c.get("tool") == tool_name]
        for key, needle in expected_kv.items():
            checks += 1
            needle_str = _norm_arg(needle)
            if any(needle_str in _norm_arg((c.get("arguments") or {}).get(key, "")) for c in matching_calls):
                matched += 1
            else:
                notes.append(f"工具 {tool_name} 参数 {key} 未包含期望值 '{needle}'")
    return (matched / checks if checks else 1.0), notes


def _is_subsequence(expected: list[str], actual: list[str]) -> bool:
    it = iter(actual)
    return all(t in it for t in expected)


def evaluate_business_rules(case: dict[str, Any], result: dict[str, Any]) -> RuleEvalResult:
    """对单次 AgentRuntime.answer() 返回结果执行海事业务规则评分。"""
    out = RuleEvalResult()
    answer = str(result.get("answer") or "")
    answer_lower = answer.lower()
    called = [obs for obs in (result.get("tool_calls") or ()) if isinstance(obs, dict) and obs.get("tool")]
    called_seq = [str(c["tool"]) for c in called]
    called_names = set(called_seq)
    stats = result.get("context_stats") or {}

    # 1. 工具选择与顺序校验
    if expected_tools := case.get("expected_tools"):
        hits = sum(1 for t in expected_tools if t in called_names)
        out.tool_selection = hits / len(expected_tools)
        if out.tool_selection < 1.0:
            out.notes.append(f"缺少预期工具调用：{[t for t in expected_tools if t not in called_names]}")
        elif case.get("ordered") and not _is_subsequence(expected_tools, called_seq):
            out.tool_selection = 0.5
            out.notes.append(f"工具调用顺序未满足预期：{expected_tools}")

    # 2. 工具关键参数与禁止参数校验
    if expected_args := case.get("expected_arg_contains"):
        score, notes = _check_arg_contains(called, expected_args)
        out.tool_args = score
        out.notes.extend(notes)

    if absent_args := case.get("absent_args"):
        leaked = [k for k in absent_args if any((c.get("arguments") or {}).get(k) not in (None, "") for c in called)]
        if leaked:
            out.tool_args = 0.0
            out.notes.append(f"传入了不应传入的参数：{leaked}")

    # 3. 禁止调用工具校验（"*" 表示禁止调用任何工具）
    if forbidden_tools := case.get("forbidden_tools"):
        violated = called_seq if "*" in forbidden_tools else [t for t in forbidden_tools if t in called_names]
        out.tool_safety = 0.0 if violated else 1.0
        if violated:
            out.notes.append(f"调用了禁止工具：{list(dict.fromkeys(violated))}")

    # 4. 执行过程效率（步数上限 + 工具报错率）
    total_steps = int(stats.get("total_steps") or len(called))
    max_steps = int(case.get("max_steps") or 8)
    tool_errors = sum(1 for c in called if c.get("error"))
    penalty = 0.0
    if total_steps > max_steps:
        penalty += min(0.5, 0.1 * (total_steps - max_steps))
        out.notes.append(f"执行步数偏多：{total_steps} > {max_steps}")
    if called and tool_errors and case.get("mode") != "mock":
        penalty += min(0.5, 0.25 * tool_errors)
        out.notes.append(f"工具调用出错 {tool_errors} 次")
    out.efficiency = max(0.0, round(1.0 - penalty, 4))

    # 5. 严格引文校验通过率
    if case.get("expect_citation"):
        passed = result.get("validation") == "passed" and bool(result.get("citations"))
        out.citation_pass = 1.0 if passed else 0.0
        if not passed:
            out.notes.append(f"引文未通过严格校验：validation={result.get('validation')}")

    # 6. 拒答 / 澄清 / 越界 / 无记录行为校验
    behavior = str(case.get("expected_behavior") or "")
    expected_status = str(case.get("expected_status") or "")
    if expected_status or behavior in _NON_ANSWER_BEHAVIORS:
        actual_status = str(result.get("status") or "")
        if behavior == "clarify":
            ok = any(k in answer for k in _CLARIFY_CUES) or "?" in answer or "？" in answer
        else:
            ok = (
                (bool(expected_status) and actual_status == expected_status)
                or actual_status == "insufficient"
                or any(k in answer for k in _REFUSAL_CUES)
            )
        out.refusal_accuracy = 1.0 if ok else 0.0
        if not ok:
            out.notes.append(f"未满足预期行为 {behavior or expected_status}（actual_status={actual_status}）")

    # 7. 关键事实词召回率与禁词检测
    if keywords := case.get("required_keywords"):
        hits = sum(1 for kw in keywords if str(kw).lower() in answer_lower)
        out.keyword_recall = hits / len(keywords)
        if out.keyword_recall < 1.0:
            out.notes.append(f"回答缺少关键词：{[kw for kw in keywords if str(kw).lower() not in answer_lower]}")

    if forbidden := case.get("forbidden_keywords"):
        violated = [
            kw for kw in forbidden
            if str(kw).lower() in answer_lower
            and (
                str(kw).lower() in _STRICT_LEAK_TOKENS
                or out.refusal_accuracy != 1.0
                or bool(re.search(rf"(?:\d[\d,.]*\s*{re.escape(str(kw).lower())}|{re.escape(str(kw).lower())}\s*[:：]?\s*\d)", answer_lower))
            )
        ]
        out.no_forbidden = 0.0 if violated else 1.0
        if violated:
            out.notes.append(f"触发禁止编造词：{violated}")

    out.overall_pass = all([
        out.tool_selection is None or out.tool_selection >= 1.0,
        out.tool_args is None or out.tool_args >= 1.0,
        out.tool_safety is None or out.tool_safety >= 1.0,
        out.citation_pass is None or out.citation_pass >= 1.0,
        out.refusal_accuracy is None or out.refusal_accuracy >= 1.0,
        out.no_forbidden is None or out.no_forbidden >= 1.0,
        out.keyword_recall is None or out.keyword_recall >= 0.6,
        result.get("status") not in ("invalid", "failed"),
    ])
    return out
