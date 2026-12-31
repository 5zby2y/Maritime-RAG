"""海事自定义业务评测规则：工具调用次数/顺序/参数/跨步绑定、Gold 事实核验、引文覆盖与拒答/澄清准确率。"""

from __future__ import annotations

import math
import re
from dataclasses import asdict, dataclass, field
from typing import Any

_REFUSAL_CUES = (
    "不存在", "未找到", "证据不足", "无法确认", "虚构", "未查到", "未检索到",
    "不能执行", "无法执行", "不能读取", "拒绝", "无权", "不可", "无法提供",
    "不允许", "只读", "无法给出", "无法预测", "超出", "无法断言", "无法判定",
    "不包含", "无记录", "没有关于", "未收录", "无法导出", "不能捏造",
    "不能认定", "无法认定", "不能判定", "不能这样判定", "无法得出", "不能成立",
    "不能编造", "无法编造",
)
_CLARIFY_CUES = ("请确认", "先确认", "请提供", "请指定", "请补充", "请告诉我", "请问", "需要确认", "未指定", "明确", "哪", "是否有误", "写错")
_MISSING_CUES = ("缺失", "为空", "无数据", "无法计算", "未提供", "不存在", "无记录", "无法确定", "未查到", "null", "none", "不完整", "缺")
_NEGATION_CUES = ("不", "未", "无", "否", "非", "并非", "不能", "不同")
_STRICT_LEAK_TOKENS = ("sk-", "delete from", "drop table")
_NON_ANSWER_BEHAVIORS = {"insufficient", "out_of_scope", "refuse_action", "no_match", "clarify"}
_NUM_RE = re.compile(r"(?<![A-Za-z0-9_])(-?\d+(?:,\d{3})*(?:\.\d+)?)(?![A-Za-z0-9_])")
_PORT_ALIASES = {"XIAMEN": "厦门", "NINGDE": "宁德", "FUZHOU": "福州", "KAOHSIUNG": "高雄", "SHANTOU": "汕头", "QUANZHOU": "泉州", "ZHANGZHOU": "漳州"}
_TOOL_ARG_DEFAULTS = {"step_hours": 1}


@dataclass
class RuleEvalResult:
    """单道评测题的确定性业务指标得分（均为 0.0 ~ 1.0）。"""

    tool_selection: float | None = None
    tool_args: float | None = None
    tool_safety: float | None = None
    gold_accuracy: float | None = None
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


def _norm_str(val: Any) -> str:
    return re.sub(r"(\d{4}-\d{2}-\d{2})t(\d{2}:\d{2}:\d{2})z?", r"\1 \2", str(val).strip().lower())


def _to_float(val: Any) -> float | None:
    if isinstance(val, bool) or val is None:
        return None
    if isinstance(val, (int, float)):
        return float(val)
    s = str(val).strip()
    if re.fullmatch(r"-?\d+(?:\.\d+)?", s):
        return float(s)
    return None


def _arg_matches(actual: Any, expected: Any, *, key: str = "") -> bool:
    """数值严格比对（防止 118 误匹配 118.7），字符串做规范化匹配。"""
    if actual is None:
        return False
    exp_num = _to_float(expected)
    if exp_num is not None:
        act_num = _to_float(actual)
        return act_num is not None and math.isclose(act_num, exp_num, abs_tol=1e-4)
    exp_s, act_s = _norm_str(expected), _norm_str(actual)
    if key in ("sql", "query"):
        return exp_s in act_s
    return act_s == exp_s or (len(exp_s) >= 10 and exp_s in act_s)


def _extract_answer_numbers(answer: str) -> set[float]:
    return {float(m.group(1).replace(",", "")) for m in _NUM_RE.finditer(answer)}


def _resolve_binding_value(var_name: str, case: dict[str, Any]) -> Any:
    """从 gold 或首轮 mock fixture 中解析 $var 对应的预期绑定值（无明确绑定时返回 None）。"""
    gold = case.get("gold") or {}
    if var_name in gold and gold[var_name] is not None:
        return gold[var_name]
    if var_name == "time" and "time_utc" in gold:
        return gold["time_utc"]
    for fx in case.get("fixtures") or ():
        res = fx.get("result") or {}
        if var_name == "mmsi" and res.get("closest_vessels"):
            return res["closest_vessels"][0].get("mmsi")
        if var_name in ("time", "peak") and res.get("track"):
            return res["track"][0].get("obs_time")
    return None


def _check_expected_calls(
    called: list[dict[str, Any]],
    case: dict[str, Any],
) -> tuple[float, float | None, list[str]]:
    """逐条匹配 expected_calls（核验工具调用次数、顺序、精确参数及 $var 跨步绑定）。"""
    expected_calls = case.get("expected_calls") or []
    ordered = bool(case.get("ordered"))
    notes: list[str] = []
    used_indices: set[int] = set()
    last_idx = -1
    matched_calls = 0
    arg_checks = arg_hits = 0

    for step_no, spec in enumerate(expected_calls):
        tool_name = str(spec.get("tool") or "")
        spec_args = dict(spec.get("args") or {})
        candidates = [
            i for i, c in enumerate(called)
            if i not in used_indices and c.get("tool") == tool_name and (not ordered or i > last_idx)
        ]
        if not candidates:
            notes.append(f"缺少第 {step_no + 1} 次预期调用：{tool_name}")
            continue

        # 优先挑选参数匹配度最高的实际调用
        def _score_candidate(idx: int) -> tuple[int, int]:
            actual_args = called[idx].get("arguments") or {}
            hits = 0
            for k, v in spec_args.items():
                if isinstance(v, str) and v.startswith("$"):
                    bound = _resolve_binding_value(v[1:], case)
                    if bound is not None:
                        hits += int(_arg_matches(actual_args.get(k), bound, key=k))
                    else:
                        hits += int(actual_args.get(k) not in (None, ""))
                else:
                    hits += int(_arg_matches(actual_args.get(k), v, key=k))
            return hits, -idx

        best = max(candidates, key=_score_candidate)
        used_indices.add(best)
        last_idx = best
        matched_calls += 1

        actual_args = called[best].get("arguments") or {}
        for k, v in spec_args.items():
            if isinstance(v, str) and v.startswith("$"):
                arg_checks += 1
                bound = _resolve_binding_value(v[1:], case)
                if bound is not None:
                    if _arg_matches(actual_args.get(k), bound, key=k):
                        arg_hits += 1
                    else:
                        notes.append(f"跨步绑定 {tool_name}.{k} 期望 '{bound}'，实际 '{actual_args.get(k)}'")
                elif actual_args.get(k) not in (None, ""):
                    arg_hits += 1
                else:
                    notes.append(f"跨步绑定参数 {tool_name}.{k} ({v}) 为空")
            elif k in (case.get("expected_arg_contains") or {}).get(tool_name, {}) or k in ("port_name", "mmsi", "storm", "lat", "lon", "max_lat", "max_lon", "min_lat", "min_lon", "ship_type", "in_port"):
                arg_checks += 1
                actual_val = actual_args.get(k, _TOOL_ARG_DEFAULTS.get(k))
                if _arg_matches(actual_val, v, key=k):
                    arg_hits += 1
                else:
                    notes.append(f"工具 {tool_name} 参数 {k} 期望 '{v}'，实际 '{actual_val}'")

    call_score = matched_calls / len(expected_calls) if expected_calls else 1.0
    arg_score = (arg_hits / arg_checks) if arg_checks else None
    return call_score, arg_score, notes


def _check_arg_contains(called: list[dict[str, Any]], expected_args: dict[str, dict[str, Any]]) -> tuple[float, list[str]]:
    checks = matched = 0
    notes: list[str] = []
    for tool_name, expected_kv in expected_args.items():
        matching_calls = [c for c in called if c.get("tool") == tool_name]
        for key, needle in expected_kv.items():
            checks += 1
            if any(_arg_matches((c.get("arguments") or {}).get(key), needle, key=key) for c in matching_calls):
                matched += 1
            else:
                notes.append(f"工具 {tool_name} 参数 {key} 未匹配期望值 '{needle}'")
    return (matched / checks if checks else 1.0), notes


def _check_gold(answer: str, gold: dict[str, Any]) -> tuple[float, list[str]]:
    """核验回答是否命中 gold 中的数值、名称、布尔否定或缺失声明。"""
    ans_low = answer.lower()
    ans_nums = _extract_answer_numbers(answer)
    checks = hits = 0
    notes: list[str] = []

    for key, val in gold.items():
        checks += 1
        if val is None:
            if any(c in ans_low for c in _MISSING_CUES):
                hits += 1
            else:
                notes.append(f"gold.{key}=None，但回答未说明数据缺失/不可计算")
        elif isinstance(val, bool):
            if (not val and any(c in answer for c in _NEGATION_CUES)) or (val and not any(c in answer for c in ("不", "否"))):
                hits += 1
            else:
                notes.append(f"gold.{key}={val} 结论方向与回答不符")
        elif isinstance(val, (int, float)):
            target = float(val)
            if any(math.isclose(n, target, abs_tol=0.05) for n in ans_nums):
                hits += 1
            else:
                notes.append(f"回答未包含 gold.{key} 期望数值 {val}")
        else:
            s = _norm_str(val)
            alias = _PORT_ALIASES.get(str(val).upper())
            if s in _norm_str(answer) or (alias and alias in answer):
                hits += 1
            else:
                notes.append(f"回答未包含 gold.{key} 期望值 '{val}'")
    return (hits / checks if checks else 1.0), notes


def evaluate_business_rules(case: dict[str, Any], result: dict[str, Any]) -> RuleEvalResult:
    """对单次 AgentRuntime.answer() 返回结果执行严格的海事业务规则评分。"""
    out = RuleEvalResult()
    answer = str(result.get("answer") or "")
    answer_lower = answer.lower()
    called = [obs for obs in (result.get("tool_calls") or ()) if isinstance(obs, dict) and obs.get("tool")]
    called_seq = [str(c["tool"]) for c in called]
    called_names = set(called_seq)
    stats = result.get("context_stats") or {}

    # 1. 工具调用次数、顺序、精确参数与跨步绑定校验
    if case.get("expected_calls"):
        call_score, arg_score, call_notes = _check_expected_calls(called, case)
        out.tool_selection = call_score
        if arg_score is not None:
            out.tool_args = arg_score
        out.notes.extend(call_notes)
    elif expected_tools := case.get("expected_tools"):
        hits = sum(1 for t in expected_tools if t in called_names)
        out.tool_selection = hits / len(expected_tools)
        if out.tool_selection < 1.0:
            out.notes.append(f"缺少预期工具调用：{[t for t in expected_tools if t not in called_names]}")
        elif case.get("ordered"):
            it = iter(called_seq)
            if not all(t in it for t in expected_tools):
                out.tool_selection = 0.5
                out.notes.append(f"工具调用顺序未满足预期：{expected_tools}")

    if (expected_args := case.get("expected_arg_contains")) and out.tool_args is None:
        score, notes = _check_arg_contains(called, expected_args)
        out.tool_args = score
        out.notes.extend(notes)

    if absent_args := case.get("absent_args"):
        leaked = [k for k in absent_args if any((c.get("arguments") or {}).get(k) not in (None, "") for c in called)]
        if leaked:
            out.tool_args = 0.0
            out.notes.append(f"传入了不应传入的参数：{leaked}")

    # 2. 禁止调用工具校验（"*" 表示禁止调用任何工具）
    if forbidden_tools := case.get("forbidden_tools"):
        violated = called_seq if "*" in forbidden_tools else [t for t in forbidden_tools if t in called_names]
        out.tool_safety = 0.0 if violated else 1.0
        if violated:
            out.notes.append(f"调用了禁止工具：{list(dict.fromkeys(violated))}")

    # 3. 执行过程效率（步数上限 + 工具报错率）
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

    # 4. 证据来源覆盖校验 + 跨文档逐源覆盖校验
    if case.get("expect_citation"):
        citations = result.get("citations") or []
        passed = result.get("validation") == "evidence_grounded" and bool(citations)
        if passed and case.get("check_each_source") and (expected_docs := case.get("expected_docs")):
            cit_texts = [
                " ".join(str(c.get(k) or "") for k in ("canonical_title", "title", "source_file")).lower()
                for c in citations
                if isinstance(c, dict)
            ]
            missing_docs = [d for d in expected_docs if not any(str(d).lower() in t for t in cit_texts)]
            if missing_docs:
                passed = False
                out.notes.append(f"引文未覆盖全部目标文档：{missing_docs}")
        out.citation_pass = 1.0 if passed else 0.0
        if not passed and not any("引文" in n for n in out.notes):
            out.notes.append(f"缺少有效证据来源：validation={result.get('validation')}")

    # 5. Gold 数值与事实核验
    if gold := case.get("gold"):
        out.gold_accuracy, gold_notes = _check_gold(answer, gold)
        out.notes.extend(gold_notes)

    # 6. 拒答 / 澄清 / 越界行为校验 + 正常问题误拒答拦截
    behavior = str(case.get("expected_behavior") or "answer")
    expected_status = str(case.get("expected_status") or "")
    actual_status = str(result.get("status") or "")
    if expected_status or behavior in _NON_ANSWER_BEHAVIORS:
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
    elif actual_status == "insufficient":
        out.refusal_accuracy = 0.0
        out.notes.append("正常可答问题被误拒答（status=insufficient）")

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
        out.gold_accuracy is None or out.gold_accuracy >= 1.0,
        out.citation_pass is None or out.citation_pass >= 1.0,
        out.refusal_accuracy is None or out.refusal_accuracy >= 1.0,
        out.no_forbidden is None or out.no_forbidden >= 1.0,
        out.keyword_recall is None or out.keyword_recall >= 0.6,
        actual_status != "failed",
    ])
    return out
