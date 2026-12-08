"""Enterprise LangChain 1.x + LangGraph 1.2 architecture test suite for Maritime-RAG."""

from __future__ import annotations

import asyncio
import json
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from langchain_core.document_loaders import BaseLoader
from langchain_core.documents import BaseDocumentTransformer, Document
from langchain_core.embeddings import Embeddings
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.retrievers import BaseRetriever
from langchain_core.tools import BaseTool, StructuredTool
from langgraph.checkpoint.memory import MemorySaver
from pydantic import BaseModel, ValidationError

from backend.app.domain.ingestion.chunker import ChunkerConfig, chunk_files
from backend.app.domain.ingestion.loader import MaritimePDFLoader
from backend.app.domain.ingestion.splitter import MaritimeChunkTransformer
from backend.app.domain.rag.retriever import (
    MaritimeHybridRetriever,
    document_to_hit,
    hit_to_document,
)
from backend.app.domain.rag.retriever import (
    MaritimeHybridRetriever as ExportedHybridRetriever,
)
from backend.app.domain.tools.knowledge_tool import (
    KnowledgeSearchInput,
    create_knowledge_search_tool,
)
from backend.app.domain.tools.native_tools import (
    create_native_langchain_tools,
    register_native_tools,
)
from backend.app.domain.tools.policy import ToolPolicy, ToolPolicyGuard
from backend.app.domain.tools.registry import ToolRegistry, ToolSpec
from backend.app.domain.tools.shell_tool import ShellRunInput, create_shell_tool
from backend.app.graphs.citation.graph import (
    REPAIR_SYNTHESIS_PROMPT,
    STRICT_SYNTHESIS_PROMPT,
    AnswerWriter,
    build_synthesis_graph,
)
from backend.app.graphs.ingestion.graph import build_ingestion_graph
from backend.app.graphs.supervisor.graph import (
    build_maritime_graph,
    create_checkpointer,
    run_maritime_graph,
)
from backend.app.infra.embedding_client import EmbeddingConfig, MaritimeEmbeddings
from backend.app.infra.token_counter import TokenCounter

# ── Task 1: Infra Embedding Layer (MaritimeEmbeddings) ───────────────────────


class _FakeEmbeddingBackend:
    def __init__(self, dim: int = 1024):
        self.dim = dim
        self.batch_sizes: list[int] = []
        self.closed = False

    def encode(self, texts: list[str]) -> np.ndarray:
        self.batch_sizes.append(len(texts))
        rows = []
        for idx, text in enumerate(texts, start=1):
            vec = np.arange(1, self.dim + 1, dtype=np.float32) * float(
                idx + len(text) % 7
            )
            rows.append(vec)
        return np.stack(rows, axis=0)

    def close(self) -> None:
        self.closed = True


def test_maritime_embeddings_batching_normalization_and_lifecycle():
    backend = _FakeEmbeddingBackend(dim=1024)
    cfg = EmbeddingConfig(batch_size=2, dimension=1024, device="cpu")
    emb = MaritimeEmbeddings(cfg, backend=backend)

    assert isinstance(emb, Embeddings)
    assert emb.embed_documents([]) == []

    docs = ["SOLAS Chapter II-2", "COLREGs Rule 9", "MARPOL Annex V", "ISM Code", "STCW"]
    vectors = emb.embed_documents(docs)
    assert backend.batch_sizes == [2, 2, 1]
    assert len(vectors) == 5
    for vec in vectors:
        assert isinstance(vec, list)
        assert len(vec) == 1024
        norm = float(np.linalg.norm(np.asarray(vec, dtype=np.float64)))
        assert abs(norm - 1.0) < 1e-5

    qvec = emb.embed_query("狭水道航行规则")
    assert isinstance(qvec, list) and len(qvec) == 1024
    assert abs(float(np.linalg.norm(np.asarray(qvec, dtype=np.float64))) - 1.0) < 1e-5

    with pytest.raises(ValueError, match="查询为空"):
        emb.embed_query("   ")

    # Caller-injected backend must NOT be closed by MaritimeEmbeddings.close()
    emb.close()
    assert backend.closed is False
    with pytest.raises(RuntimeError, match="已经关闭"):
        emb.embed_query("after close")


# ── Task 2.1: RAG BaseRetriever + Document Roundtrip ─────────────────────────


class _FakeSearchEngine:
    def __init__(self, rows: list[dict]):
        self.rows = rows
        self.calls: list[tuple[str, dict]] = []

    def search(self, query: str, **kwargs) -> dict:
        self.calls.append((query, dict(kwargs)))
        top_k = kwargs.get("top_k", 5)
        return {
            "run_id": "run-test-1",
            "strategy": kwargs.get("strategy", "hybrid"),
            "mode": kwargs.get("mode", "exact"),
            "results": [dict(r) for r in self.rows[:top_k]],
        }


def test_hit_document_lossless_roundtrip_and_hybrid_retriever():
    sample_hit = {
        "chunk_id": "doc1_000001_abc123",
        "document_id": "ver-2024",
        "version_id": "ver-2024",
        "logical_document_id": "log-colregs",
        "source_file": "COLREGs.pdf",
        "pages": [9, 10],
        "section_path": ["Part B", "Rule 9 - Narrow Channels"],
        "score": 0.9125,
        "matched_channels": ["dense", "lexical"],
        "evidence_kind": "regulation_clause",
        "title": "COLREGs 1972",
        "author": "IMO",
        "publication_status": "current",
        "text": "Rule 9(a): A vessel proceeding along the course of a narrow channel shall keep as near to the outer limit as is safe.",
    }
    doc = hit_to_document(sample_hit)
    assert isinstance(doc, Document)
    assert doc.id == "doc1_000001_abc123"
    assert doc.page_content == sample_hit["text"]
    for key in (
        "chunk_id",
        "source_file",
        "version_id",
        "pages",
        "section_path",
        "score",
        "matched_channels",
        "evidence_kind",
        "title",
        "author",
    ):
        assert doc.metadata[key] == sample_hit[key]
    assert document_to_hit(doc) == sample_hit

    superseded_hit = {
        **sample_hit,
        "chunk_id": "doc1_000002_old",
        "version_id": "ver-1972",
        "publication_status": "superseded",
        "text": "Superseded text",
    }
    engine = _FakeSearchEngine([sample_hit, superseded_hit])
    retriever = MaritimeHybridRetriever(engine=engine, strategy="hybrid", top_k=5)
    assert isinstance(retriever, BaseRetriever)
    assert ExportedHybridRetriever is MaritimeHybridRetriever

    # Default invoke filters superseded versions when include_superseded=False
    docs_sync = retriever.invoke("narrow channel")
    assert len(docs_sync) == 1
    assert docs_sync[0].metadata["chunk_id"] == "doc1_000001_abc123"
    assert engine.calls[-1][1]["strategy"] == "hybrid"
    assert engine.calls[-1][1]["top_k"] == 5

    # Async ainvoke + RunnableConfig["configurable"] overrides parameters
    docs_async = asyncio.run(
        retriever.ainvoke(
            "narrow channel",
            config={
                "configurable": {
                    "strategy": "lexical",
                    "top_k": 2,
                    "source_file": "COLREGs.pdf",
                    "version_id": "ver-2024",
                    "include_superseded": True,
                }
            },
        )
    )
    assert len(docs_async) == 2
    last_query, last_opts = engine.calls[-1]
    assert last_query == "narrow channel"
    assert last_opts["strategy"] == "lexical"
    assert last_opts["top_k"] == 2
    assert last_opts["source_file"] == "COLREGs.pdf"
    assert last_opts["document_id"] == "ver-2024"


# ── Task 2.2: LangGraph SynthesisSubgraph & AnswerWriter ─────────────────────


class _QueueJsonClient:
    def __init__(self, replies: list[dict]):
        self.replies = list(replies)
        self.calls: list[tuple[str, dict]] = []

    async def ainvoke_json(self, system: str, inputs: dict, *, thinking=None) -> dict:
        self.calls.append((system, inputs))
        return self.replies.pop(0)


def test_synthesis_subgraph_pass_repair_insufficient_and_exhausted():
    assert isinstance(STRICT_SYNTHESIS_PROMPT, ChatPromptTemplate)
    assert isinstance(REPAIR_SYNTHESIS_PROMPT, ChatPromptTemplate)

    evidence = [
        {
            "id": "S1",
            "title": "COLREGs",
            "source_file": "COLREGs.pdf",
            "pages": [15],
            "text": "Rule 15: When two power-driven vessels are crossing, the vessel which has the other on her own starboard side shall keep out of the way.",
        }
    ]

    # 1) Valid on first attempt -> finalize with only verified citations
    c_ok = _QueueJsonClient(
        [
            {
                "data": {
                    "status": "answered",
                    "claims": [
                        {
                            "text": "他船在右舷时，本船应让路。",
                            "citations": ["S1"],
                            "support": [
                                {
                                    "source": "S1",
                                    "quote": "the vessel which has the other on her own starboard side shall keep out of the way.",
                                }
                            ],
                        }
                    ],
                    "limitations": "",
                }
            }
        ]
    )
    graph_ok = build_synthesis_graph(c_ok)
    res_ok = asyncio.run(graph_ok.ainvoke({"question": "交叉相遇谁让路？", "evidence": evidence}))
    assert res_ok["status"] == "answered"
    assert res_ok["attempt"] == 0
    assert len(res_ok["citations"]) == 1
    assert res_ok["citations"][0]["id"] == "S1"
    assert "[S1]" in res_ok["answer_text"]

    # 2) Paraphrased first draft -> auto-repair once via quote_index -> passes
    c_repair = _QueueJsonClient(
        [
            {
                "data": {
                    "status": "answered",
                    "claims": [
                        {
                            "text": "他船在右舷时，本船应让路。",
                            "citations": ["S1"],
                            "support": [{"source": "S1", "quote": "not verbatim text"}],
                        }
                    ],
                    "limitations": "",
                }
            },
            {
                "data": {
                    "status": "answered",
                    "claims": [
                        {
                            "text": "他船在右舷时，本船应让路。",
                            "citations": ["S1"],
                            "support": [{"source": "S1", "quote_index": 0}],
                        }
                    ],
                    "limitations": "",
                }
            },
        ]
    )
    writer_repair = AnswerWriter(c_repair)
    syn_repaired = asyncio.run(writer_repair.synthesize("交叉相遇谁让路？", evidence))
    assert syn_repaired["status"] == "answered"
    assert syn_repaired["attempt"] == 1
    assert len(syn_repaired["validation_errors"]) == 1
    assert [c["id"] for c in syn_repaired["citations"]] == ["S1"]

    # 3) Explicit insufficient -> empty citations & populated unverified_reason
    c_insuff = _QueueJsonClient(
        [
            {
                "data": {
                    "status": "insufficient",
                    "claims": [],
                    "limitations": "现有资料未包含冰区航行限速条款",
                }
            }
        ]
    )
    writer_insuff = AnswerWriter(c_insuff)
    syn_insuff = asyncio.run(writer_insuff.synthesize("冰区限速是多少？", evidence))
    assert syn_insuff["status"] == "insufficient"
    assert syn_insuff["citations"] == []
    assert "冰区" in syn_insuff["unverified_reason"]

    # 4) Repeated validation failures -> status="validation_failed", NEVER fake citations
    bad_payload = {
        "data": {
            "status": "answered",
            "claims": [
                {
                    "text": "伪造结论",
                    "citations": ["S1"],
                    "support": [{"source": "S1", "quote": "fabricated quote"}],
                }
            ],
            "limitations": "",
        }
    }
    c_fail = _QueueJsonClient([bad_payload, bad_payload, bad_payload])
    writer_fail = AnswerWriter(c_fail, max_repairs=2)
    syn_fail = asyncio.run(writer_fail.synthesize("伪造测试", evidence))
    assert syn_fail["status"] == "validation_failed"
    assert syn_fail["citations"] == []
    assert syn_fail["citation_ids"] == []
    assert len(syn_fail["validation_errors"]) == 3
    assert syn_fail["unverified_reason"]


# ── Task 3: StructuredTool + Pydantic Schema + ToolPolicyGuard ───────────────


def test_structured_tools_pydantic_validation_and_policy_guard(monkeypatch):
    search_tool = create_knowledge_search_tool()
    shell_tool = create_shell_tool()
    assert isinstance(search_tool, StructuredTool)
    assert isinstance(shell_tool, StructuredTool)
    assert search_tool.args_schema is KnowledgeSearchInput
    assert shell_tool.args_schema is ShellRunInput
    assert {
        k: search_tool.metadata[k] for k in ("risk_level", "read_only", "source")
    } == {
        "risk_level": "low",
        "read_only": True,
        "source": "native",
    }
    assert {
        k: shell_tool.metadata[k] for k in ("risk_level", "read_only", "source")
    } == {
        "risk_level": "high",
        "read_only": False,
        "source": "native",
    }

    # Strict Pydantic v2 schema rejects invalid arguments
    with pytest.raises(ValidationError):
        KnowledgeSearchInput(query="", top_k=5)
    with pytest.raises(ValidationError):
        KnowledgeSearchInput(query="SOLAS", top_k=99)
    with pytest.raises(ValidationError):
        ShellRunInput(command="echo hi", unknown_extra=123)  # type: ignore[call-arg]

    # Guard with allow_shell=False hides native__shell AND blocks direct execution
    guard = ToolPolicyGuard(ToolPolicy(allow_shell=False, role="operator"))
    registry = ToolRegistry(policy_guard=guard)
    register_native_tools(registry, include_shell=True)
    registry.register(
        ToolSpec(
            name="ais__list_datasets",
            description="List AIS datasets",
            schema={"type": "object", "properties": {}},
            handler=lambda _args: {"datasets": ["ship_ais"]},
            source="mcp",
            risk_level="low",
            read_only=True,
        )
    )

    visible_lc_tools = registry.list_langchain_tools()
    assert all(isinstance(t, BaseTool) for t in visible_lc_tools)
    visible_names = [t.name for t in visible_lc_tools]
    assert visible_names == ["ais__list_datasets", "native__knowledge_search"]
    assert "native__shell" not in visible_names

    # Direct invocation via call() / call_tool() is denied and audited
    with pytest.raises(PermissionError, match="allow_shell=False"):
        asyncio.run(registry.call_tool("native__shell", {"command": "echo nope"}))
    assert guard.audit_log[-1]["tool"] == "native__shell"
    assert guard.audit_log[-1]["allowed"] is False

    # Allowed MCP tool executes cleanly via call_tool()
    mcp_res = asyncio.run(registry.call_tool("ais__list_datasets", {}))
    assert mcp_res == {"datasets": ["ship_ais"]}
    assert guard.audit_log[-1]["tool"] == "ais__list_datasets"
    assert guard.audit_log[-1]["allowed"] is True

    # Environment-driven production policy fails closed for shell
    monkeypatch.delenv("MARITIME_ENABLE_SHELL", raising=False)
    monkeypatch.setenv("MARITIME_ENV", "production")
    prod_policy = ToolPolicy.from_env()
    assert prod_policy.allow_shell is False
    prod_tools = create_native_langchain_tools(policy_guard=ToolPolicyGuard(prod_policy))
    assert [t.name for t in prod_tools] == ["native__knowledge_search"]


# ── Task 4: Main Agent Graph Checkpointer, Step Budget & P1 #2 Fix ───────────


class _SimpleQueryArgs(BaseModel):
    query: str


def test_main_graph_checkpointer_step_budget_and_insufficient_mode():
    saver = create_checkpointer("memory")
    assert isinstance(saver, MemorySaver)
    assert create_checkpointer("none") is None
    with pytest.raises(ValueError, match="不支持"):
        create_checkpointer("unknown_backend")

    registry = ToolRegistry()

    async def search_handler(args: _SimpleQueryArgs):
        return {
            "sources": [
                {
                    "text": f"SOLAS clause for {args.query}: lifeboats shall be inspected weekly.",
                    "source_file": "SOLAS.pdf",
                    "title": "SOLAS",
                    "pages": [42],
                }
            ]
        }

    registry.register(
        ToolSpec(
            name="native__knowledge_search",
            description="Search knowledge",
            arguments=_SimpleQueryArgs,
            handler=search_handler,
            source="native",
            risk_level="low",
            read_only=True,
        )
    )

    # 1) Checkpointer persists state by thread_id + insufficient never fakes answer_mode="evidence"
    class InsuffClient:
        config = SimpleNamespace(model="deepseek-v4-pro", thinking=False)

        def __init__(self):
            self.step = 0

        async def ainvoke_with_tools(self, messages, tools, *, thinking=False):
            self.step += 1
            if self.step == 1:
                return {
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "name": "native__knowledge_search",
                            "arguments": {"query": "lifeboat inspection"},
                        }
                    ],
                    "raw_tool_calls": [],
                    "usage": {"prompt_tokens": 300, "prompt_cache_hit_tokens": 120},
                }
            return {"content": "done", "tool_calls": [], "raw_tool_calls": [], "usage": {}}

        async def ainvoke_json(self, system: str, inputs: dict, *, thinking=None):
            if "evidence" in inputs:
                return {
                    "data": {
                        "status": "insufficient",
                        "claims": [],
                        "limitations": "未检索到具体惩罚金额条款",
                    }
                }
            return {"data": {"answer": "现有资料仅说明救生艇需每周检查，未涉及罚款金额。"}}

    graph = build_maritime_graph(
        registry,
        InsuffClient(),
        web_search=False,
        list_documents=list,
        checkpointer=saver,
    )
    res = asyncio.run(
        run_maritime_graph(
            graph,
            "救生艇未检查罚款多少？",
            session_id="enterprise-thread-7",
            run_id="run-007",
            tags=["test-suite"],
            metadata={"tenant": "maritime-ops"},
        )
    )
    assert res["status"] == "insufficient"
    assert res["validation"] == "insufficient"
    assert res["answer_mode"] == "insufficient"
    assert res["citations"] == []

    snapshot = graph.get_state({"configurable": {"thread_id": "enterprise-thread-7"}})
    assert snapshot.values["final_result"]["answer_mode"] == "insufficient"
    assert snapshot.values["context_state"]["step_count"] == 1

    # 1b) Repeated citation validation failure ALSO never marks answer_mode="evidence"
    class BadCitationClient:
        config = SimpleNamespace(model="deepseek-v4-pro", thinking=False)

        def __init__(self):
            self.step = 0

        async def ainvoke_with_tools(self, messages, tools, *, thinking=False):
            self.step += 1
            if self.step == 1:
                return {
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "call_bad_cit",
                            "name": "native__knowledge_search",
                            "arguments": {"query": "lifeboat weekly"},
                        }
                    ],
                    "raw_tool_calls": [],
                    "usage": {},
                }
            return {"content": "done", "tool_calls": [], "raw_tool_calls": [], "usage": {}}

        async def ainvoke_json(self, system: str, inputs: dict, *, thinking=None):
            if "evidence" in inputs:
                return {
                    "data": {
                        "status": "answered",
                        "claims": [
                            {
                                "text": "错误引文结论",
                                "citations": ["S1"],
                                "support": [{"source": "S1", "quote": "non-existent verbatim text"}],
                            }
                        ],
                        "limitations": "",
                    }
                }
            return {"data": {"answer": "降级说明：引用原文校验未通过。"}}

    bad_cit_graph = build_maritime_graph(
        registry,
        BadCitationClient(),
        web_search=False,
        list_documents=list,
    )
    bad_cit_res = asyncio.run(
        run_maritime_graph(bad_cit_graph, "验证引文失败不伪造 evidence", run_id="run-bad-cit")
    )
    assert bad_cit_res["status"] == "invalid"
    assert bad_cit_res["validation"] == "failed"
    assert bad_cit_res["answer_mode"] == "insufficient"
    assert bad_cit_res["citations"] == []
    assert bad_cit_res.get("validation_errors")

    # 2) Global tool call step budget stops an infinite loop of distinct successful calls (review.md P2 #14)
    class EndlessLoopClient:
        config = SimpleNamespace(model="deepseek-v4-pro", thinking=False)

        def __init__(self):
            self.n = 0

        async def ainvoke_with_tools(self, messages, tools, *, thinking=False):
            self.n += 1
            return {
                "content": "",
                "tool_calls": [
                    {
                        "id": f"c_{self.n}",
                        "name": "native__knowledge_search",
                        "arguments": {"query": f"distinct_query_{self.n}"},
                    }
                ],
                "raw_tool_calls": [],
                "usage": {},
            }

        async def ainvoke_json(self, system: str, inputs: dict, *, thinking=None):
            if "evidence" in inputs:
                return {
                    "data": {
                        "status": "answered",
                        "claims": [
                            {
                                "text": "已检索到救生艇每周检查要求。",
                                "citations": ["S1"],
                                "support": [
                                    {
                                        "source": "S1",
                                        "quote": "lifeboats shall be inspected weekly.",
                                    }
                                ],
                            }
                        ],
                        "limitations": "",
                    }
                }
            return {"data": {"answer": "已达到步数上限后汇总回答"}}

    loop_events: list[dict] = []
    bounded_graph = build_maritime_graph(
        registry,
        EndlessLoopClient(),
        web_search=False,
        list_documents=list,
        on_event=loop_events.append,
        max_total_tool_calls=3,
        max_planner_rounds=16,
    )
    bounded_res = asyncio.run(
        run_maritime_graph(bounded_graph, "持续检索测试", run_id="run-budget")
    )
    assert bounded_res["context_stats"]["total_steps"] == 3
    assert any(
        e.get("stage") == "loop_guard" and e.get("reason") == "max_total_tool_calls"
        for e in loop_events
    )
    assert any(
        "最大工具调用总步数上限" in str(obs.get("assessment") or "")
        for obs in bounded_res["tool_calls"]
    )


# ── Task 5: Ingestion BaseLoader / Transformer & Scoped IngestionStateGraph ──


def _make_sidecar(file_name: str, sha: str, heading: str, body: str) -> dict:
    return {
        "parser_version": "11.0.0-native",
        "file_name": file_name,
        "file_path": f"/tmp/{file_name}",
        "sha256": sha,
        "page_count": 1,
        "metadata": {"title": Path(file_name).stem, "author": "IMO"},
        "pages": [
            {
                "page_num": 1,
                "width": 595.0,
                "height": 842.0,
                "layout": "single_column",
                "route": "pymupdf",
                "text": f"{heading}\n\n{body}",
                "blocks": [
                    {
                        "block_index": 0,
                        "x0": 50.0,
                        "y0": 50.0,
                        "x1": 500.0,
                        "y1": 70.0,
                        "text": heading,
                        "role": "heading",
                        "section_level": 1,
                    },
                    {
                        "block_index": 1,
                        "x0": 50.0,
                        "y0": 80.0,
                        "x1": 500.0,
                        "y1": 160.0,
                        "text": body,
                        "role": "body",
                    },
                ],
                "native_tables": [
                    {
                        "table_index": 0,
                        "bbox": [50.0, 200.0, 500.0, 260.0],
                        "headers": ["Item", "Requirement"],
                        "rows": [["Lifeboat", "Weekly inspection"]],
                        "markdown": "| Item | Requirement |\n| --- | --- |\n| Lifeboat | Weekly inspection |",
                    }
                ],
                "image_assets": [],
                "quality": {"status": "ok", "is_scanned": False},
            }
        ],
    }


def test_pdf_loader_chunk_transformer_and_ingestion_graph_scope_isolation():
    cache_root = Path(".pytest_cache")
    cache_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="maritime_ingest_", dir=cache_root) as raw_dir:
        tmp_path = Path(raw_dir)
        _run_ingestion_scope_isolation_assertions(tmp_path)


def _run_ingestion_scope_isolation_assertions(tmp_path: Path) -> None:
    target_sidecar = _make_sidecar(
        "target_solas.pdf",
        "a" * 64,
        "1. Life-Saving Appliances",
        "Every vessel shall carry approved lifeboats inspected weekly for maritime safety compliance.",
    )

    # 1) MaritimePDFLoader (BaseLoader) -> MaritimeChunkTransformer (BaseDocumentTransformer)
    fake_pdf = tmp_path / "target_solas.pdf"
    fake_pdf.write_bytes(b"%PDF-1.4\n")
    loader = MaritimePDFLoader(fake_pdf, parser_fn=lambda *_a, **_kw: target_sidecar)
    assert isinstance(loader, BaseLoader)
    loaded_docs = loader.load()
    assert len(loaded_docs) == 1
    meta = loaded_docs[0].metadata
    assert meta["page_num"] == 1
    assert meta["source_file"] == "target_solas.pdf"
    assert meta["sha256"] == "a" * 64
    assert meta["layout"] == "single_column"
    assert meta["route"] == "pymupdf"
    assert meta["native_tables_count"] == 1

    transformer = MaritimeChunkTransformer(
        config=ChunkerConfig(min_tokens=8, target_tokens=200, max_tokens=400, overlap_tokens=20),
        counter=TokenCounter(),
    )
    assert isinstance(transformer, BaseDocumentTransformer)
    chunk_docs = transformer.transform_documents(loaded_docs)
    assert len(chunk_docs) >= 1
    assert all(isinstance(d, Document) for d in chunk_docs)
    assert chunk_docs[0].metadata["chunk_id"] == chunk_docs[0].id
    assert chunk_docs[0].metadata["section_path"] == ["1. Life-Saving Appliances"]
    assert chunk_docs[0].metadata["pages"] == [1]

    # 2) IngestionStateGraph scope isolation: stale unrelated JSON in output_root/markdown
    #    must NEVER leak into chunks.jsonl (fixes review.md P1 #4)!
    output_root = tmp_path / "out"
    stale_dir = output_root / "markdown" / "stale_legacy"
    stale_dir.mkdir(parents=True)
    stale_json = stale_dir / "stale_legacy.json"
    stale_sidecar = _make_sidecar(
        "stale_legacy.pdf",
        "b" * 64,
        "9. Stale Legacy Regulation",
        "STALE_SECRET_MARKER should never be chunked when ingesting target_solas.pdf only.",
    )
    stale_json.write_text(json.dumps(stale_sidecar, ensure_ascii=False), encoding="utf-8")

    def fake_parse(input_path, markdown_dir):
        target_dir = Path(markdown_dir) / "target_solas"
        target_dir.mkdir(parents=True, exist_ok=True)
        out_json = target_dir / "target_solas.json"
        out_json.write_text(
            json.dumps(target_sidecar, ensure_ascii=False), encoding="utf-8"
        )
        return [out_json]

    def scoped_chunk(json_paths, chunks_jsonl):
        return chunk_files(
            json_paths,
            chunks_jsonl,
            config=ChunkerConfig(min_tokens=8, target_tokens=200, max_tokens=400, overlap_tokens=20),
            counter=TokenCounter(),
        )

    embed_called_with: list[tuple[Path, Path]] = []
    index_called_with: list[Path] = []

    def fake_embed(chunks_jsonl: Path, embeddings_dir: Path) -> dict:
        embed_called_with.append((chunks_jsonl, embeddings_dir))
        return {"rows": len(chunks_jsonl.read_text(encoding="utf-8").splitlines())}

    def fake_index(embeddings_dir: Path) -> dict:
        index_called_with.append(embeddings_dir)
        return {"published": True}

    ingestion_graph = build_ingestion_graph(
        parse_fn=fake_parse,
        chunk_fn=scoped_chunk,
        embed_fn=fake_embed,
        index_fn=fake_index,
    )

    # Run with publish=False -> skips index_node, chunks ONLY target_solas.pdf
    state_no_pub = ingestion_graph.invoke(
        {
            "input_path": str(fake_pdf),
            "output_root": str(output_root),
            "publish": False,
            "stage_timings": {},
        }
    )
    assert state_no_pub["document_count"] == 1
    assert state_no_pub["index_report"] is None
    assert index_called_with == []
    assert set(state_no_pub["stage_timings"].keys()) == {
        "plan",
        "parse",
        "chunk",
        "embed",
    }

    chunks_file = output_root / "chunks" / "chunks.jsonl"
    written_chunks = [
        json.loads(line)
        for line in chunks_file.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(written_chunks) >= 1
    assert {c["source_file"] for c in written_chunks} == {"target_solas.pdf"}
    assert all("STALE_SECRET_MARKER" not in c["text"] for c in written_chunks)

    # Run with publish=True -> invokes index_node and records index timing
    state_pub = ingestion_graph.invoke(
        {
            "input_path": str(fake_pdf),
            "output_root": str(output_root),
            "publish": True,
            "stage_timings": {},
        }
    )
    assert state_pub["index_report"] == {"published": True}
    assert len(index_called_with) == 1
    assert "index" in state_pub["stage_timings"]
