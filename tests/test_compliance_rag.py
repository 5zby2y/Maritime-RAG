"""Enterprise correctness tests for P1 #3 (claim/citation consistency) and P1 #5 (catalog fingerprint invalidation)."""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
from types import SimpleNamespace

import pytest

from backend.app.domain.rag.retriever import SearchEngine
from backend.app.graphs.citation.citation import validate_answer
from backend.app.graphs.citation.graph import AnswerWriter, build_synthesis_graph
from backend.app.infra.document_repo import catalog_fingerprint, register_version


class _QueueJsonClient:
    """Deterministic fake async LLM client for SynthesisSubgraph tests."""

    def __init__(self, replies: list[dict]):
        self.replies = list(replies)
        self.calls: list[tuple[str, dict]] = []

    async def ainvoke_json(self, system: str, inputs: dict, *, thinking=None) -> dict:
        self.calls.append((system, inputs))
        return self.replies.pop(0)


def _make_evidence(text: str, sid: str = "S1") -> list[dict]:
    return [
        {
            "id": sid,
            "title": "MARPOL / COLREGs",
            "source_file": "maritime_reg.pdf",
            "pages": [1],
            "text": text,
        }
    ]


def _make_answer(claim_text: str, quote: str, sid: str = "S1") -> dict:
    return {
        "status": "answered",
        "claims": [
            {
                "text": claim_text,
                "citations": [sid],
                "support": [{"source": sid, "quote": quote}],
            }
        ],
        "limitations": "",
    }


# ── P1 #3: Numeric / Unit / Polarity Consistency Tests ──────────────────────


def test_numeric_mismatch_blocks_hallucinated_value_with_verbatim_quote():
    quote = "船长为 14 米"
    evidence = _make_evidence(quote)
    bad = _make_answer("船长是 99 米。", quote)

    with pytest.raises(ValueError, match=r"claims\[0\].*数值/单位与引文不一致.*99"):
        validate_answer(bad, evidence)

    # Explicitly disabling check_consistency preserves legacy verbatim-only mode.
    data, ids = validate_answer(bad, evidence, check_consistency=False)
    assert data["status"] == "answered"
    assert ids == ["S1"]


def test_numeric_unit_contradiction_and_cross_quantity_isolation():
    # Classic unit contradiction: 12 nm vs 12 km / 12 m
    quote = "距最近陆地 12 海里以外方可排放。"
    evidence = _make_evidence(quote)
    for bad_claim in ("距最近陆地 12 公里以外方可排放。", "距最近陆地 12 米以外方可排放。"):
        with pytest.raises(ValueError, match=r"claims\[0\].*单位类别矛盾"):
            validate_answer(_make_answer(bad_claim, quote), evidence)

    # Cross-quantity contamination check: 50 米 in the same quote must NOT excuse 12 米!
    multi_quote = "距最近陆地 12 海里以外，且最大船长 50 米。"
    multi_evidence = _make_evidence(multi_quote)
    with pytest.raises(ValueError, match=r"claims\[0\].*单位类别矛盾"):
        validate_answer(_make_answer("距最近陆地 12 米以外。", multi_quote), multi_evidence)

    # Quote with no numbers at all must still reject fabricated physical quantities.
    no_num_quote = "船舶应当保持正规瞭望并谨慎驾驶。"
    with pytest.raises(ValueError, match=r"claims\[0\].*引文中未找到对应数值"):
        validate_answer(
            _make_answer("船长为 99 米。", no_num_quote),
            _make_evidence(no_num_quote),
        )


def test_numeric_equivalences_bilingual_chinese_numerals_and_non_unit_refs():
    # Decimal zero normalization + English/Chinese unit equivalence: 14.0 m == 14 米
    ev1 = _make_evidence("The vessel has a length of 14.0 m overall.")
    ans1 = _make_answer("该船船长 14 米。", "The vessel has a length of 14.0 m overall.")
    _, ids1 = validate_answer(ans1, ev1)
    assert ids1 == ["S1"]

    # Chinese numeral equivalence: 十二海里 == 12 海里
    ev2 = _make_evidence("船舶须在距最近陆地十二海里以外排放。")
    ans2 = _make_answer("船舶须在距最近陆地 12 海里以外排放。", "船舶须在距最近陆地十二海里以外排放。")
    _, ids2 = validate_answer(ans2, ev2)
    assert ids2 == ["S1"]

    # Thousands separator + tonnage unit equivalence: 3,000 gross tonnage == 3000 总吨
    ev3 = _make_evidence("Applicable to vessels of 3,000 gross tonnage and above.")
    ans3 = _make_answer("适用于 3000 总吨及以上的船舶。", "Applicable to vessels of 3,000 gross tonnage and above.")
    _, ids3 = validate_answer(ans3, ev3)
    assert ids3 == ["S1"]

    # Range unit propagation: 12-20 m == 12 至 20 米
    ev4 = _make_evidence("Applicable to vessels between 12 and 20 m in length.")
    ans4 = _make_answer("适用于船长 12 至 20 米的船舶。", "Applicable to vessels between 12 and 20 m in length.")
    _, ids4 = validate_answer(ans4, ev4)
    assert ids4 == ["S1"]

    # Table-cell bare number with unit in header: | 船长(m) | 14 |
    ev5 = _make_evidence("| 船长(m) | 14 |")
    ans5 = _make_answer("船长为 14 米。", "| 船长(m) | 14 |")
    _, ids5 = validate_answer(ans5, ev5)
    assert ids5 == ["S1"]

    # Article/Rule/Section/Year references and non-measurement Chinese idioms are NOT falsely rejected.
    ev6 = _make_evidence("Rule 19: Conduct of vessels in restricted visibility (2021). Look all around.")
    ans6 = _make_answer(
        "第19条（第三节，2021年版）要求船舶观察四周环境，不得盲目航行。",
        "Rule 19: Conduct of vessels in restricted visibility (2021). Look all around.",
    )
    _, ids6 = validate_answer(ans6, ev6)
    assert ids6 == ["S1"]

    # ppm mismatch rejected while exact ppm passes
    ev7 = _make_evidence("The oil content of the effluent without dilution does not exceed 15 ppm.")
    with pytest.raises(ValueError, match=r"50 ppm"):
        validate_answer(
            _make_answer("排油浓度不超过 50 ppm。", ev7[0]["text"]),
            ev7,
        )
    _, ids7 = validate_answer(
        _make_answer("排油浓度不超过 15 ppm。", ev7[0]["text"]),
        ev7,
    )
    assert ids7 == ["S1"]


def test_polarity_reversal_blocked_and_exception_clauses_allowed():
    # 1) Chinese prohibition -> affirmative permission MUST fail
    quote_zh = "船舶不得在特殊区域内排放塑料。"
    ev_zh = _make_evidence(quote_zh)
    with pytest.raises(ValueError, match=r"claims\[0\].*规范极性与引文矛盾"):
        validate_answer(_make_answer("允许船舶在特殊区域内排放塑料。", quote_zh), ev_zh)
    with pytest.raises(ValueError, match=r"claims\[0\].*规范极性与引文矛盾"):
        validate_answer(_make_answer("船舶可以在特殊区域内排放塑料。", quote_zh), ev_zh)

    # Consistent negative claim passes cleanly
    _, ids_ok = validate_answer(_make_answer("严禁船舶在特殊区域内排放塑料。", quote_zh), ev_zh)
    assert ids_ok == ["S1"]

    # 2) English prohibition -> Chinese permission MUST fail
    quote_en = "The discharge into the sea of all plastics is prohibited."
    ev_en = _make_evidence(quote_en)
    with pytest.raises(ValueError, match=r"claims\[0\].*规范极性与引文矛盾"):
        validate_answer(_make_answer("允许向海排放塑料。", quote_en), ev_en)

    # 3) Reverse polarity: unconditional permission -> strong prohibition MUST fail
    quote_allow = "Ships are permitted to anchor in Zone A."
    ev_allow = _make_evidence(quote_allow)
    with pytest.raises(ValueError, match=r"claims\[0\].*规范极性与引文矛盾"):
        validate_answer(_make_answer("严禁船舶在A区锚泊。", quote_allow), ev_allow)

    # 4) Legitimate exception clauses MUST NOT false-positive
    quote_exc_zh = "不得排放，除非符合第4条规定。"
    _, ids_exc1 = validate_answer(
        _make_answer("符合第4条规定时可以排放。", quote_exc_zh),
        _make_evidence(quote_exc_zh),
    )
    assert ids_exc1 == ["S1"]

    quote_exc_en = "Discharge of oil is prohibited unless the ship is proceeding en route."
    _, ids_exc2 = validate_answer(
        _make_answer("船舶在航途中可以排放。", quote_exc_en),
        _make_evidence(quote_exc_en),
    )
    assert ids_exc2 == ["S1"]


def test_synthesis_subgraph_repairs_numeric_conflict_and_supports_semantic_verifier():
    evidence = _make_evidence("船舶检验证书记载该船船长为 14 米，核定航速为 12 节。")

    # 1) First draft hallucinates 99 米 -> repair receives validation_errors -> second draft fixes to 14 米
    client = _QueueJsonClient(
        [
            {"data": _make_answer("该船船长是 99 米。", "船舶检验证书记载该船船长为 14 米，核定航速为 12 节。")},
            {
                "data": {
                    "status": "answered",
                    "claims": [
                        {
                            "text": "该船船长为 14 米。",
                            "citations": ["S1"],
                            "support": [{"source": "S1", "quote_index": 0}],
                        }
                    ],
                    "limitations": "",
                }
            },
        ]
    )
    writer = AnswerWriter(client, max_repairs=2)
    res = asyncio.run(writer.synthesize("该船船长是多少米？", evidence))
    assert res["status"] == "answered"
    assert res["attempt"] == 1
    assert len(res["validation_errors"]) == 1
    assert "99 米" in res["validation_errors"][0]
    assert [c["id"] for c in res["citations"]] == ["S1"]
    assert "14 米" in res["answer_text"]
    # Verify repair_draft passed full validation_errors into REPAIR_SYNTHESIS_PROMPT inputs.
    repair_inputs = client.calls[1][1]
    assert "validation_errors" in repair_inputs
    assert any("99 米" in err for err in repair_inputs["validation_errors"])

    # 2) Persistent numeric conflict past max_repairs -> finalize_insufficient, NEVER fake citations
    bad_reply = {"data": _make_answer("该船船长是 99 米。", "船舶检验证书记载该船船长为 14 米，核定航速为 12 节。")}
    client_fail = _QueueJsonClient([bad_reply, bad_reply])
    writer_fail = AnswerWriter(client_fail, max_repairs=1)
    res_fail = asyncio.run(writer_fail.synthesize("该船船长是多少米？", evidence))
    assert res_fail["status"] == "validation_failed"
    assert res_fail["citations"] == []
    assert res_fail["citation_ids"] == []
    assert res_fail["answer_text"] == ""
    assert "99 米" in res_fail["unverified_reason"]

    # 3) Optional stage-2 semantic_verifier hook catches NLI conflict and drives repair loop
    verifier_calls: list[dict] = []

    async def fake_nli_verifier(data: dict, ev: list[dict]) -> list[str]:
        verifier_calls.append(data)
        claim_text = data["claims"][0]["text"]
        if "主机功率" in claim_text:
            return ["claims[0] 语义核查失败：引文仅说明船长与航速，未提及主机功率"]
        return []

    client_sem = _QueueJsonClient(
        [
            {"data": _make_answer("该船主机功率合格。", "船舶检验证书记载该船船长为 14 米，核定航速为 12 节。")},
            {
                "data": {
                    "status": "answered",
                    "claims": [
                        {
                            "text": "该船船长为 14 米，核定航速为 12 节。",
                            "citations": ["S1"],
                            "support": [{"source": "S1", "quote_index": 0}],
                        }
                    ],
                    "limitations": "",
                }
            },
        ]
    )
    graph_sem = build_synthesis_graph(
        client_sem,
        default_max_repairs=2,
        semantic_verifier=fake_nli_verifier,
    )
    res_sem = asyncio.run(
        graph_sem.ainvoke({"question": "该船参数是什么？", "evidence": evidence})
    )
    assert res_sem["status"] == "answered"
    assert res_sem["attempt"] == 1
    assert len(verifier_calls) == 2
    assert any("语义核查失败" in err for err in res_sem["validation_errors"])
    assert any("语义核查失败" in err for err in client_sem.calls[1][1]["validation_errors"])
    assert [c["id"] for c in res_sem["citations"]] == ["S1"]

    # 4) Persistent semantic_verifier failure exhausts repairs -> finalize_insufficient with no citations
    client_sem_fail = _QueueJsonClient(
        [
            {"data": _make_answer("该船主机功率合格。", "船舶检验证书记载该船船长为 14 米，核定航速为 12 节。")},
            {"data": _make_answer("该船主机功率合格。", "船舶检验证书记载该船船长为 14 米，核定航速为 12 节。")},
        ]
    )
    writer_sem_fail = AnswerWriter(
        client_sem_fail,
        max_repairs=1,
        semantic_verifier=lambda data, _ev: ["claims[0] NLI 蕴含矛盾"],
    )
    res_sem_fail = asyncio.run(writer_sem_fail.synthesize("主机功率？", evidence))
    assert res_sem_fail["status"] == "validation_failed"
    assert res_sem_fail["citations"] == []
    assert "NLI 蕴含矛盾" in res_sem_fail["unverified_reason"]


# ── P1 #5: Catalog Revision Fingerprint Cache Invalidation Tests ────────────


class _FakeCatalogCursor:
    """Simulated PostgreSQL dict_row cursor supporting catalog fingerprint & catalog queries."""

    def __init__(self, state: dict):
        self.state = state
        self._last_result = None
        self.catalog_select_count = 0
        self.fingerprint_select_count = 0

    def execute(self, query: str, params=None) -> None:
        del params
        normalized = " ".join(query.split()).lower()
        if "as doc_count" in normalized and "as ver_updated_at" in normalized:
            self.fingerprint_select_count += 1
            self._last_result = dict(self.state["fingerprint"])
        elif "from maritime_rag_v2_lite.document_versions v" in normalized:
            self.catalog_select_count += 1
            self._last_result = [dict(row) for row in self.state["catalog"]]
        else:
            self._last_result = None

    def fetchone(self):
        return self._last_result

    def fetchall(self):
        return list(self._last_result or [])


def test_search_engine_catalog_cache_invalidates_on_fingerprint_change_same_run_id():
    t1 = datetime(2026, 12, 1, 10, 0, 0, tzinfo=timezone.utc)
    t2 = datetime(2026, 12, 8, 12, 0, 0, tzinfo=timezone.utc)
    logical_id = "11111111-2222-3333-4444-555555555555"

    db_state = {
        "fingerprint": {
            "doc_count": 1,
            "doc_updated_at": t1,
            "ver_count": 2,
            "ver_updated_at": t1,
            "alias_count": 2,
            "alias_created_at": t1,
        },
        "catalog": [
            {
                "document_id": "ver_a",
                "version_id": "ver_a",
                "logical_document_id": logical_id,
                "source_file": "COLREGs_2015.pdf",
                "title": "COLREGs 2015",
                "canonical_title": "COLREGs",
                "version_label": "2015",
                "publication_status": "current",
                "aliases": ["COLREGs", "国际海上避碰规则"],
            },
            {
                "document_id": "ver_b",
                "version_id": "ver_b",
                "logical_document_id": logical_id,
                "source_file": "COLREGs_2025.pdf",
                "title": "COLREGs 2025",
                "canonical_title": "COLREGs",
                "version_label": "2025",
                "publication_status": "unknown",
                "aliases": ["COLREGs", "国际海上避碰规则"],
            },
        ],
    }

    engine = SearchEngine(config=SimpleNamespace())
    run = {"run_id": "run-same-001"}
    cursor = _FakeCatalogCursor(db_state)

    # 1) First query loads catalog and auto-scopes to Version A (current).
    catalog_1 = engine._documents(cursor, run)
    assert cursor.catalog_select_count == 1
    assert cursor.fingerprint_select_count == 1
    _, scoped_1, reason_1 = engine._auto_scope("国际海上避碰规则第9条有什么要求？", catalog_1)
    assert scoped_1 == "ver_a"
    assert reason_1 == "verified_current_version"

    # 2) Second query under SAME run_id & SAME fingerprint hits cache (no extra catalog SELECT).
    catalog_2 = engine._documents(cursor, run)
    assert cursor.catalog_select_count == 1
    assert cursor.fingerprint_select_count == 2
    assert catalog_2 == catalog_1

    # 3) Simulate `catalog-sync --execute` promoting Version B -> current and Version A -> superseded
    #    while run_id stays identical!
    db_state["fingerprint"]["doc_updated_at"] = t2
    db_state["fingerprint"]["ver_updated_at"] = t2
    db_state["catalog"][0]["publication_status"] = "superseded"
    db_state["catalog"][1]["publication_status"] = "current"

    # 4) Next query MUST detect fingerprint change, reload catalog, and auto-scope to Version B!
    catalog_3 = engine._documents(cursor, run)
    assert cursor.catalog_select_count == 2
    assert cursor.fingerprint_select_count == 3
    _, scoped_3, reason_3 = engine._auto_scope("国际海上避碰规则第9条有什么要求？", catalog_3)
    assert scoped_3 == "ver_b"
    assert reason_3 == "verified_current_version"


def test_catalog_fingerprint_resilience_and_register_version_bumps_documents_updated_at():
    # 1) Tuple-row cursor works cleanly
    class TupleCursor:
        def execute(self, *_args):
            pass

        def fetchone(self):
            return (1, "t1", 2, "t2", 3, "t3")

    assert catalog_fingerprint(TupleCursor()) == (1, "t1", 2, "t2", 3, "t3")

    # 2) Lightweight dummy cursor that raises or returns unrelated shape degrades safely without crashing
    class BrokenDummyCursor:
        def __init__(self):
            self.calls = 0

        def execute(self, sql, params=None):
            if "doc_count" in sql:
                raise RuntimeError("dummy cursor does not support fingerprint SQL")
            self.calls += 1

        def fetchone(self):
            return None

        def fetchall(self):
            return [{"version_id": "v1", "document_id": "v1"}]

    dummy = BrokenDummyCursor()
    assert catalog_fingerprint(dummy) is None
    engine = SearchEngine(config=SimpleNamespace())
    rows = engine._documents(dummy, {"run_id": "run-dummy"})
    assert rows == [{"version_id": "v1", "document_id": "v1"}]
    assert dummy.calls == 1
    # Without fingerprint, it safely re-reads rather than serving stale cache
    engine._documents(dummy, {"run_id": "run-dummy"})
    assert dummy.calls == 2

    # 3) register_version() ALWAYS bumps documents.updated_at = now() inside the same transaction
    #    even when only aliases or publication_status changed (no canonical_title/authority override).
    executed_sql: list[tuple[str, tuple | None]] = []

    class RecordingRepoCursor:
        def __init__(self):
            self._next = None

        def execute(self, query: str, params=None):
            executed_sql.append((" ".join(query.split()), params))
            q = " ".join(query.split()).lower()
            if q.startswith("select document_id::text from"):
                # Return the deterministic uuid5 computed by register_version
                self._next = (executed_sql[0][1][0],)
            elif q.startswith("select document_id::text,source_file,source_sha256 from"):
                self._next = (executed_sql[0][1][0], "SOLAS.pdf", "a" * 64)
            else:
                self._next = None

        def fetchone(self):
            return self._next

    raw_doc = {
        "document_id": "ver-solas-2024",
        "source_file": "SOLAS.pdf",
        "source_sha256": "a" * 64,
        "title": "SOLAS 2024",
    }
    catalog = {
        "ver-solas-2024": {
            "catalog_key": "imo:solas",
            "publication_status": "current",
            "aliases": ["SOLAS", "海上人命安全公约"],
        }
    }
    details = register_version(RecordingRepoCursor(), raw_doc, catalog, allow_relink=True)
    assert any(
        "UPDATE maritime_rag_v2_lite.documents SET updated_at=now() WHERE document_id=%s"
        in sql_text
        and params == (details["document_id"],)
        for sql_text, params in executed_sql
    )
