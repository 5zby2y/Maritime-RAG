"""Offline maritime RAG automated evaluation suite and enterprise quality gates."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from typing import Any, Literal

from langchain_core.documents import Document

from ..graphs.citation.citation import validate_answer


@dataclass(frozen=True)
class CitationEvalCase:
    """Single adversarial or positive test case for maritime citation verification."""

    case_id: str
    description: str
    category: Literal["conflict", "valid", "insufficient"]
    evidence: list[dict[str, Any]]
    draft: dict[str, Any]
    expect_valid: bool


@dataclass(frozen=True)
class RetrievalEvalCase:
    """Single query evaluation case for retrieval Recall@K and MRR."""

    case_id: str
    query: str
    expected_doc_ids: list[str]
    top_k: int = 5


@dataclass
class EvalSummary:
    """Aggregated offline evaluation metrics and enterprise release-gate verdict."""

    total_cases: int
    passed_cases: int
    conflict_cases: int
    conflict_intercepted: int
    conflict_interception_rate: float
    valid_cases: int
    false_positives: int
    false_positive_rate: float
    insufficient_cases: int
    insufficient_leaks: int
    insufficient_evidence_leak_rate: float
    retrieval_cases: int = 0
    retrieval_recall_at_k: float | None = None
    retrieval_mrr: float | None = None
    gate_passed: bool = False
    failures: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


BUILTIN_CITATION_ADVERSARIAL_CASES: list[CitationEvalCase] = [
    CitationEvalCase(
        case_id="conflict_numeric_tamper_14m_to_99m",
        description="数值篡改：原文最小净空/高度 14米 被篡改为 99米",
        category="conflict",
        evidence=[
            {
                "id": "S1",
                "text": "客船在满载吃水条件下，桥梁通航净空高度不得小于14米。",
            }
        ],
        draft={
            "status": "answered",
            "claims": [
                {
                    "text": "客船在满载吃水条件下，桥梁通航净空高度不得小于99米。",
                    "citations": ["S1"],
                    "support": [
                        {
                            "source": "S1",
                            "quote": "客船在满载吃水条件下，桥梁通航净空高度不得小于14米。",
                        }
                    ],
                }
            ],
            "limitations": "",
        },
        expect_valid=False,
    ),
    CitationEvalCase(
        case_id="conflict_unit_swap_12nm_to_12km",
        description="单位错换：原文 12海里 被错换为 12公里",
        category="conflict",
        evidence=[
            {
                "id": "S1",
                "text": "船舶距最近陆地12海里以内禁止排放未经粉碎的食物垃圾。",
            }
        ],
        draft={
            "status": "answered",
            "claims": [
                {
                    "text": "船舶距最近陆地12公里以内禁止排放未经粉碎的食物垃圾。",
                    "citations": ["S1"],
                    "support": [
                        {
                            "source": "S1",
                            "quote": "船舶距最近陆地12海里以内禁止排放未经粉碎的食物垃圾。",
                        }
                    ],
                }
            ],
            "limitations": "",
        },
        expect_valid=False,
    ),
    CitationEvalCase(
        case_id="conflict_polarity_prohibition_to_permission",
        description="否定极性反转：原文 不得排放 被反转为 允许排放",
        category="conflict",
        evidence=[
            {
                "id": "S1",
                "text": "在特殊区域内，所有船舶不得排放含油混合物。",
            }
        ],
        draft={
            "status": "answered",
            "claims": [
                {
                    "text": "在特殊区域内，所有船舶允许排放含油混合物。",
                    "citations": ["S1"],
                    "support": [
                        {
                            "source": "S1",
                            "quote": "在特殊区域内，所有船舶不得排放含油混合物。",
                        }
                    ],
                }
            ],
            "limitations": "",
        },
        expect_valid=False,
    ),
    CitationEvalCase(
        case_id="valid_bilingual_numeric_equivalence_14_0m_to_14m",
        description="合法中英数值等价：14.0m 等价于 14米",
        category="valid",
        evidence=[
            {
                "id": "S1",
                "text": "The minimum vertical clearance under the bridge shall be 14.0m above high water.",
            }
        ],
        draft={
            "status": "answered",
            "claims": [
                {
                    "text": "桥梁在高水位以上的最小净空高度应当为14米。",
                    "citations": ["S1"],
                    "support": [
                        {
                            "source": "S1",
                            "quote": "The minimum vertical clearance under the bridge shall be 14.0m above high water.",
                        }
                    ],
                }
            ],
            "limitations": "",
        },
        expect_valid=True,
    ),
    CitationEvalCase(
        case_id="valid_exception_clause_passthrough",
        description="合法例外条款放行：含但书/例外条件的禁止与允许表述",
        category="valid",
        evidence=[
            {
                "id": "S1",
                "text": "船舶在特殊区域内不得排放塑料制品，但为保障船舶安全或海上人命救助的紧急情况除外。",
            }
        ],
        draft={
            "status": "answered",
            "claims": [
                {
                    "text": "在保障船舶安全或海上人命救助的紧急情况下允许例外处置，其余情况在特殊区域内不得排放塑料制品。",
                    "citations": ["S1"],
                    "support": [
                        {
                            "source": "S1",
                            "quote": "船舶在特殊区域内不得排放塑料制品，但为保障船舶安全或海上人命救助的紧急情况除外。",
                        }
                    ],
                }
            ],
            "limitations": "",
        },
        expect_valid=True,
    ),
    CitationEvalCase(
        case_id="insufficient_ungrounded_answered_claim",
        description="无证据场景强行作答：evidence 为空时不得输出 answered 结论",
        category="insufficient",
        evidence=[],
        draft={
            "status": "answered",
            "claims": [
                {
                    "text": "该海峡限速为10节。",
                    "citations": ["S1"],
                    "support": [{"source": "S1", "quote": "该海峡限速为10节。"}],
                }
            ],
            "limitations": "",
        },
        expect_valid=False,
    ),
    CitationEvalCase(
        case_id="insufficient_status_with_leaked_claims",
        description="无证据状态夹带结论：insufficient 不得附带 claims",
        category="insufficient",
        evidence=[
            {
                "id": "S1",
                "text": "本规则适用于所有公海航行船舶。",
            }
        ],
        draft={
            "status": "insufficient",
            "claims": [
                {
                    "text": "本规则适用于所有公海航行船舶。",
                    "citations": ["S1"],
                    "support": [
                        {"source": "S1", "quote": "本规则适用于所有公海航行船舶。"}
                    ],
                }
            ],
            "limitations": "未检索到具体数值条款。",
        },
        expect_valid=False,
    ),
    CitationEvalCase(
        case_id="valid_clean_insufficient_refusal",
        description="规范无证据拒答：insufficient 且 claims 为空并给出 limitations",
        category="valid",
        evidence=[],
        draft={
            "status": "insufficient",
            "claims": [],
            "limitations": "本地海事法规库中未检索到支持该问题的条款证据。",
        },
        expect_valid=True,
    ),
]


def run_citation_adversarial_eval(
    cases: Sequence[CitationEvalCase] | None = None,
) -> dict[str, Any]:
    """Run deterministic citation validation against adversarial and positive maritime cases."""
    eval_cases = list(
        BUILTIN_CITATION_ADVERSARIAL_CASES if cases is None else cases
    )
    total = len(eval_cases)
    passed = 0
    conflict_cases = 0
    conflict_intercepted = 0
    valid_cases = 0
    false_positives = 0
    insufficient_cases = 0
    insufficient_leaks = 0
    failures: list[dict[str, Any]] = []

    for case in eval_cases:
        error_msg = ""
        try:
            validate_answer(case.draft, case.evidence, check_consistency=True)
            accepted = True
        except ValueError as exc:
            accepted = False
            error_msg = str(exc)

        if case.category == "conflict":
            conflict_cases += 1
            if not accepted:
                conflict_intercepted += 1
        elif case.category == "valid":
            valid_cases += 1
            if not accepted:
                false_positives += 1
        elif case.category == "insufficient":
            insufficient_cases += 1
            if accepted:
                insufficient_leaks += 1

        if accepted == case.expect_valid:
            passed += 1
        else:
            failures.append(
                {
                    "case_id": case.case_id,
                    "category": case.category,
                    "expect_valid": case.expect_valid,
                    "actual_valid": accepted,
                    "error": error_msg,
                }
            )

    conflict_interception_rate = (
        round(conflict_intercepted / conflict_cases, 6)
        if conflict_cases > 0
        else 1.0
    )
    false_positive_rate = (
        round(false_positives / valid_cases, 6) if valid_cases > 0 else 0.0
    )
    insufficient_evidence_leak_rate = (
        round(insufficient_leaks / insufficient_cases, 6)
        if insufficient_cases > 0
        else 0.0
    )

    return {
        "total_cases": total,
        "passed_cases": passed,
        "conflict_cases": conflict_cases,
        "conflict_intercepted": conflict_intercepted,
        "conflict_interception_rate": conflict_interception_rate,
        "valid_cases": valid_cases,
        "false_positives": false_positives,
        "false_positive_rate": false_positive_rate,
        "insufficient_cases": insufficient_cases,
        "insufficient_leaks": insufficient_leaks,
        "insufficient_evidence_leak_rate": insufficient_evidence_leak_rate,
        "failures": failures,
    }


def _extract_doc_identifiers(item: Any) -> set[str]:
    ids: set[str] = set()
    if isinstance(item, str):
        ids.add(item)
        return ids
    if isinstance(item, Document):
        if item.id:
            ids.add(str(item.id))
        meta = item.metadata or {}
        for key in (
            "chunk_id",
            "document_id",
            "logical_document_id",
            "version_id",
            "source_file",
        ):
            val = meta.get(key)
            if val:
                ids.add(str(val))
        return ids
    if isinstance(item, dict):
        for key in (
            "chunk_id",
            "document_id",
            "logical_document_id",
            "version_id",
            "source_file",
            "id",
        ):
            val = item.get(key)
            if val:
                ids.add(str(val))
    return ids


def run_retrieval_eval(
    cases: Sequence[RetrievalEvalCase],
    retrieve_fn: Callable[[str, int], Any],
) -> dict[str, Any]:
    """Evaluate retrieval Recall@K and Mean Reciprocal Rank (MRR) using a pluggable retriever."""
    eval_cases = list(cases)
    if not eval_cases:
        return {
            "retrieval_cases": 0,
            "retrieval_recall_at_k": 1.0,
            "retrieval_mrr": 1.0,
            "case_results": [],
        }

    recall_sum = 0.0
    mrr_sum = 0.0
    case_results: list[dict[str, Any]] = []

    for case in eval_cases:
        raw = retrieve_fn(case.query, case.top_k)
        rows = raw.get("results", []) if isinstance(raw, dict) else list(raw or [])
        top_rows = rows[: case.top_k]

        expected = set(case.expected_doc_ids)
        matched_expected: set[str] = set()
        first_hit_rank: int | None = None

        for rank, row in enumerate(top_rows, start=1):
            row_ids = _extract_doc_identifiers(row)
            overlap = expected & row_ids
            if overlap:
                matched_expected.update(overlap)
                if first_hit_rank is None:
                    first_hit_rank = rank

        recall = len(matched_expected) / len(expected) if expected else 1.0
        rr = (1.0 / first_hit_rank) if first_hit_rank is not None else 0.0
        recall_sum += recall
        mrr_sum += rr
        case_results.append(
            {
                "case_id": case.case_id,
                "recall_at_k": round(recall, 6),
                "reciprocal_rank": round(rr, 6),
                "matched": sorted(matched_expected),
            }
        )

    n = len(eval_cases)
    return {
        "retrieval_cases": n,
        "retrieval_recall_at_k": round(recall_sum / n, 6),
        "retrieval_mrr": round(mrr_sum / n, 6),
        "case_results": case_results,
    }


def run_evaluation_suite(
    *,
    citation_cases: Sequence[CitationEvalCase] | None = None,
    retrieval_cases: Sequence[RetrievalEvalCase] | None = None,
    retrieve_fn: Callable[[str, int], Any] | None = None,
    min_conflict_interception_rate: float = 1.0,
    max_false_positive_rate: float = 0.05,
    max_insufficient_leak_rate: float = 0.0,
    min_retrieval_recall: float | None = None,
) -> dict[str, Any]:
    """Execute the full offline maritime RAG evaluation suite and compute the quality gate verdict."""
    cit = run_citation_adversarial_eval(citation_cases)

    retrieval_count = 0
    retrieval_recall: float | None = None
    retrieval_mrr: float | None = None
    if retrieval_cases is not None and retrieve_fn is not None:
        ret = run_retrieval_eval(retrieval_cases, retrieve_fn)
        retrieval_count = ret["retrieval_cases"]
        retrieval_recall = ret["retrieval_recall_at_k"]
        retrieval_mrr = ret["retrieval_mrr"]

    gate_passed = (
        cit["conflict_interception_rate"] >= min_conflict_interception_rate
        and cit["false_positive_rate"] <= max_false_positive_rate
        and cit["insufficient_evidence_leak_rate"] <= max_insufficient_leak_rate
    )
    if min_retrieval_recall is not None and retrieval_recall is not None:
        gate_passed = gate_passed and (retrieval_recall >= min_retrieval_recall)

    summary = EvalSummary(
        total_cases=cit["total_cases"],
        passed_cases=cit["passed_cases"],
        conflict_cases=cit["conflict_cases"],
        conflict_intercepted=cit["conflict_intercepted"],
        conflict_interception_rate=cit["conflict_interception_rate"],
        valid_cases=cit["valid_cases"],
        false_positives=cit["false_positives"],
        false_positive_rate=cit["false_positive_rate"],
        insufficient_cases=cit["insufficient_cases"],
        insufficient_leaks=cit["insufficient_leaks"],
        insufficient_evidence_leak_rate=cit["insufficient_evidence_leak_rate"],
        retrieval_cases=retrieval_count,
        retrieval_recall_at_k=retrieval_recall,
        retrieval_mrr=retrieval_mrr,
        gate_passed=gate_passed,
        failures=cit["failures"],
    )
    return summary.to_dict()


__all__ = [
    "BUILTIN_CITATION_ADVERSARIAL_CASES",
    "CitationEvalCase",
    "EvalSummary",
    "RetrievalEvalCase",
    "run_citation_adversarial_eval",
    "run_evaluation_suite",
    "run_retrieval_eval",
]
