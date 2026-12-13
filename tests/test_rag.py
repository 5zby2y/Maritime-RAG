from __future__ import annotations

import asyncio

import pytest

from backend.app.rag.citation import general_answer_text, validate_answer
from backend.app.rag.comparison import (
    _llm_rerank,
    _rerank_comparison_candidates,
    retrieve_evidence,
)
from backend.app.rag.writer import AnswerWriter


def test_citation_regex_allows_maritime_brackets_and_blocks_s_numbers():
    evidence = [
        {
            "id": "S1",
            "text": "SOLAS Chapter II-2 requires fire safety systems on cargo ships.",
        }
    ]
    data = {
        "status": "answered",
        "claims": [
            {
                "text": "根据 [SOLAS]、[STCW]、[SMS] 和 [Section 1] 的相关规定，货船须配备消防系统。",
                "citations": ["S1"],
                "support": [
                    {
                        "source": "S1",
                        "quote": "SOLAS Chapter II-2 requires fire safety systems on cargo ships.",
                    }
                ],
            }
        ],
        "limitations": "",
    }
    validated, used = validate_answer(data, evidence)
    assert used == ["S1"]
    assert validated["status"] == "answered"

    # general_answer_text should accept [SOLAS] / [Section 1]
    assert general_answer_text({"answer": "参考 [SOLAS] 与 [Section 1] 要求。"}) == (
        "参考 [SOLAS] 与 [Section 1] 要求。"
    )

    # Genuine citation tags [S1] / [S1, S2] must still be rejected
    with pytest.raises(ValueError):
        general_answer_text({"answer": "结论见 [S1] 与 [S2]。"})
    with pytest.raises(ValueError):
        validate_answer(
            {
                "status": "insufficient",
                "claims": [],
                "limitations": "缺少 [S1, S2] 的原文。",
            },
            evidence,
        )


def test_writer_reply_strips_ids_and_residual_s_tags_preserving_newlines():
    captured_inputs: dict = {}

    class StubClient:
        def complete_json(self, system, inputs, *, thinking=None):
            captured_inputs.update(inputs)
            return {
                "data": {
                    "answer": "第一行结论 [S1]\n第二行结论 [S1, S2] 以及 [SOLAS] 规定。"
                }
            }

    writer = AnswerWriter(StubClient(), history=[], on_event=lambda *a, **kw: None)
    result = asyncio.run(
        writer.reply(
            "请总结",
            evidence=[{"id": "S1", "title": "COLREGs", "text": "Rule 5 look-out"}],
        )
    )
    assert "id" not in captured_inputs["evidence_excerpts"][0]
    assert "[S1]" not in result["answer"]
    assert "[SOLAS]" in result["answer"]
    assert "\n" in result["answer"]


def test_writer_generate_degrades_on_runtime_error_in_repair_loop():
    calls = {"n": 0}

    class FlakyRepairClient:
        def complete_json(self, system, inputs, *, thinking=None):
            calls["n"] += 1
            if calls["n"] == 1:
                return {
                    "data": {
                        "status": "answered",
                        "claims": [
                            {
                                "text": "错误引用",
                                "citations": ["S1"],
                                "support": [{"source": "S1", "quote": "不存在的原文"}],
                            }
                        ],
                        "limitations": "",
                    }
                }
            raise RuntimeError("DeepSeek 返回了不完整或无效的 JSON 回答")

    writer = AnswerWriter(
        FlakyRepairClient(), history=[], on_event=lambda *a, **kw: None
    )
    produced, errors = asyncio.run(
        writer.generate("问题", [{"id": "S1", "text": "Rule 5 look-out"}])
    )
    assert produced is None
    assert len(errors) == 2
    assert "不完整或无效" in errors[-1]


def test_comparison_section_path_none_and_exception_fallback():
    class BoomClient:
        def complete_planning_json(self, system, inputs):
            raise RuntimeError("LLM 临时超时")

    rows = [
        {
            "chunk_id": "1",
            "source_file": "A.pdf",
            "section_path": None,
            "text": "X" * 2000,
            "rank": 1,
        },
        {
            "chunk_id": "2",
            "source_file": "B.pdf",
            "section_path": ["Ch1"],
            "text": "Y" * 2000,
            "rank": 2,
        },
    ]
    reranked, changed = _llm_rerank(BoomClient(), "比较 A 和 B", rows, top_k=1)
    assert changed is False
    assert len(reranked) == 1

    candidates = {r["chunk_id"]: {"row": r, "rrf": 1.0} for r in rows}
    ordered, comp_changed = _rerank_comparison_candidates(
        BoomClient(),
        "比较 A 和 B",
        candidates,
        ["1", "2"],
        [{"source_file": "A.pdf"}, {"source_file": "B.pdf"}],
        top_k=2,
    )
    assert comp_changed is False
    assert ordered == ["1", "2"]


def test_comparison_fallback_refetches_candidates_and_truncates_text():
    seen_top_k: list[int] = []
    seen_text_lens: list[int] = []

    class FakeEngine:
        class _Cfg:
            def connect(self):
                raise RuntimeError("skip db")

        config = _Cfg()

        def search(self, query, **options):
            k = options.get("top_k", 5)
            seen_top_k.append(k)
            return {
                "run_id": "r1",
                "results": [
                    {
                        "chunk_id": f"c{i}",
                        "source_file": "doc.pdf",
                        "section_path": None,
                        "text": "A" * 2500,
                        "rank": i + 1,
                    }
                    for i in range(k)
                ],
            }

    class SpyClient:
        def complete_planning_json(self, system, inputs):
            if "candidates" in inputs:
                for c in inputs["candidates"]:
                    seen_text_lens.append(len(c["text"]))
                return {"data": {"ids": ["C2", "C1"]}}
            return {"data": {"queries": []}}

    # Patch _plan_comparison_queries to return None so it triggers rerank fallback
    from backend.app.rag import comparison as comp_mod

    orig_plan = comp_mod._plan_comparison_queries
    comp_mod._plan_comparison_queries = lambda *a, **kw: None
    try:
        res = retrieve_evidence(
            FakeEngine(),
            "对比规则A与规则B的不同",
            SpyClient(),
            rerank=True,
            top_k=2,
        )
    finally:
        comp_mod._plan_comparison_queries = orig_plan

    assert seen_top_k == [2, 12]
    assert res["reranked"] is True
    assert all(length <= 1200 for length in seen_text_lens)
