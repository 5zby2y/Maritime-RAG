"""Unit tests for the refactored Maritime-RAG ingestion package."""

from __future__ import annotations

import json
import tempfile
from collections.abc import Iterator
from pathlib import Path
from unittest.mock import patch

import pymupdf
import pytest

from backend.app.domain.ingestion import (
    assets,
    chunker,
    cleaner,
    layout,
    parser,
    structure,
    tables,
)
from backend.app.graphs.ingestion import graph as pipeline
from backend.app.infra.token_counter import TokenCounter


@pytest.fixture
def work_dir() -> Iterator[Path]:
    with tempfile.TemporaryDirectory(prefix="maritime_rag_test_") as path:
        yield Path(path)


def _make_line(
    text: str,
    *,
    x0: float = 50.0,
    y0: float = 100.0,
    x1: float = 250.0,
    y1: float = 112.0,
    font_size: float = 10.0,
    bold_ratio: float = 0.0,
    role: str = "body",
    region_index: int = 0,
    column: str = "full",
    section_level: int | None = None,
    in_table: bool = False,
) -> layout._VisualLine:
    return layout._VisualLine(
        x0=x0,
        y0=y0,
        x1=x1,
        y1=y1,
        text=text,
        char_count=len(text),
        max_font_size=font_size,
        median_font_size=font_size,
        bold_ratio=bold_ratio,
        role=role,
        column=column,
        region_index=region_index,
        section_level=section_level,
        in_table=in_table,
        source_lines=[{"text": text, "bbox": [x0, y0, x1, y1]}],
    )


def _create_sample_pdf(pdf_path: Path, text: str) -> Path:
    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    doc = pymupdf.open()
    page = doc.new_page(width=595, height=842)
    page.insert_text((72, 100), "Chapter 1 General Provisions", fontsize=14)
    page.insert_text((72, 140), text, fontsize=11)
    doc.save(pdf_path)
    doc.close()
    return pdf_path


def _sample_sidecar(
    *,
    file_name: str,
    sha256: str,
    pages: list[dict],
    title: str = "",
) -> dict:
    return {
        "parser_version": parser.PARSER_VERSION,
        "file_name": file_name,
        "file_path": f"/tmp/{file_name}",
        "file_size_bytes": 1024,
        "sha256": sha256,
        "page_count": len(pages),
        "metadata": {"title": title or Path(file_name).stem, "author": "IMO"},
        "pages": pages,
        "body_font_size": 10.0,
        "repeated_header_footer_patterns": [],
    }


# ---------------------------------------------------------------------------
# 1. Pipeline single-file scope isolation & backward compatibility
# ---------------------------------------------------------------------------


def test_pipeline_ingest_single_file_isolates_from_stale_markdown(work_dir: Path) -> None:
    pdf_path = _create_sample_pdf(
        work_dir / "inputs" / "target_rule.pdf",
        "Every vessel shall at all times maintain a proper look-out by sight and hearing "
        "as well as by all available means appropriate in the prevailing circumstances.",
    )
    output_root = work_dir / "out"
    stale_json = output_root / "markdown" / "old_rule" / "old_rule.json"
    stale_json.parent.mkdir(parents=True, exist_ok=True)
    stale_data = _sample_sidecar(
        file_name="old_rule.pdf",
        sha256="b" * 64,
        pages=[
            {
                "page_num": 1,
                "route": "pymupdf",
                "route_reasons": [],
                "quality": {"status": "ok"},
                "text": "Stale document content that must never be chunked.",
                "blocks": [
                    {
                        "block_index": 0,
                        "x0": 50.0,
                        "y0": 100.0,
                        "x1": 500.0,
                        "y1": 120.0,
                        "text": "Stale document content that must never be chunked.",
                        "role": "body",
                    }
                ],
                "native_tables": [],
                "image_assets": [],
            }
        ],
    )
    stale_json.write_text(json.dumps(stale_data, ensure_ascii=False), encoding="utf-8")

    embed_calls: list[tuple[Path, Path]] = []
    index_calls: list[Path] = []

    def fake_build_embeddings(chunks_path: Path, embeddings_dir: Path) -> dict:
        embed_calls.append((Path(chunks_path), Path(embeddings_dir)))
        return {"status": "mocked_embedded"}

    def fake_import_vectors(embeddings_dir: Path) -> dict:
        index_calls.append(Path(embeddings_dir))
        return {"status": "mocked_indexed"}

    conservative = TokenCounter(None, "utf8_conservative")
    with (
        patch("backend.app.domain.ingestion.embedder.build_embeddings", side_effect=fake_build_embeddings),
        patch("backend.app.domain.ingestion.indexer.import_vectors", side_effect=fake_import_vectors),
        patch("backend.app.infra.token_counter.TokenCounter.load", return_value=conservative),
    ):
        result = pipeline.ingest(pdf_path, output_root=output_root, publish=False)

    assert result["documents"] == 1
    assert result["index"] is None
    assert result["embeddings"] == {"status": "mocked_embedded"}
    assert len(result["parsed_files"]) == 1
    expected_json = parser.planned_json_path(pdf_path, pdf_path, output_root / "markdown")
    assert Path(result["parsed_files"][0]) == expected_json
    assert expected_json.is_file()
    assert len(embed_calls) == 1
    assert not index_calls

    chunks_jsonl = output_root / "chunks" / "chunks.jsonl"
    assert chunks_jsonl.is_file()
    rows = [
        json.loads(line)
        for line in chunks_jsonl.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert rows
    assert {row["source_file"] for row in rows} == {"target_rule.pdf"}
    assert all("Stale document content" not in row["text"] for row in rows)
    assert len(result["chunks"]["documents"]) == 1
    assert result["chunks"]["documents"][0]["source_file"] == "target_rule.pdf"


def test_pipeline_ingest_publish_flag_invokes_indexer(work_dir: Path) -> None:
    pdf_path = _create_sample_pdf(
        work_dir / "single.pdf",
        "Every vessel shall proceed at a safe speed so that she can take proper and effective action.",
    )
    output_root = work_dir / "out"
    conservative = TokenCounter(None, "utf8_conservative")

    with (
        patch("backend.app.domain.ingestion.embedder.build_embeddings", return_value={"ok": True}),
        patch("backend.app.domain.ingestion.indexer.import_vectors", return_value={"imported": 1}) as mock_index,
        patch("backend.app.infra.token_counter.TokenCounter.load", return_value=conservative),
    ):
        result = pipeline.ingest(pdf_path, output_root=output_root, publish=True)

    mock_index.assert_called_once_with((output_root / "embeddings").resolve())
    assert set(result) >= {"documents", "parsed_files", "chunks", "embeddings", "index"}
    assert result["index"] == {"imported": 1}


def test_process_pdf_batch_preserves_return_type_and_schema(work_dir: Path) -> None:
    pdf_path = _create_sample_pdf(
        work_dir / "batch_dir" / "sub" / "doc.pdf",
        "Maritime safety regulations apply to all seagoing vessels registered under the flag state.",
    )
    out_dir = work_dir / "markdown"
    docs = parser.process_pdf_batch(work_dir / "batch_dir", out_dir)
    assert len(docs) == 1
    assert isinstance(docs[0], parser.ParsedDocument)
    payload = docs[0].to_dict()
    assert "output_json" not in payload
    assert parser.planned_json_path(pdf_path, work_dir / "batch_dir", out_dir).is_file()


# ---------------------------------------------------------------------------
# 2. Chunker: chunk_files, chunk_directory, section_path, cross-page, split_table_row
# ---------------------------------------------------------------------------


def test_chunk_files_vs_chunk_directory_scope(work_dir: Path) -> None:
    md_dir = work_dir / "markdown"
    md_dir.mkdir()
    doc_a = md_dir / "a.json"
    doc_b = md_dir / "b.json"

    for path, name, digest, body in (
        (doc_a, "a.pdf", "a" * 64, "Alpha maritime navigation rule text for document A."),
        (doc_b, "b.pdf", "b" * 64, "Bravo maritime pollution control text for document B."),
    ):
        sidecar = _sample_sidecar(
            file_name=name,
            sha256=digest,
            pages=[
                {
                    "page_num": 1,
                    "route": "pymupdf",
                    "route_reasons": [],
                    "quality": {"status": "ok"},
                    "text": body,
                    "blocks": [
                        {
                            "block_index": 0,
                            "x0": 50.0,
                            "y0": 100.0,
                            "x1": 500.0,
                            "y1": 120.0,
                            "text": body,
                            "role": "body",
                        }
                    ],
                    "native_tables": [],
                    "image_assets": [],
                }
            ],
        )
        path.write_text(json.dumps(sidecar, ensure_ascii=False), encoding="utf-8")

    counter = TokenCounter(None, "utf8_conservative")
    out_one = work_dir / "chunks_one.jsonl"
    summary_one = chunker.chunk_files([doc_a], out_one, counter=counter)
    assert summary_one["published"] is True
    assert [d["source_file"] for d in summary_one["documents"]] == ["a.pdf"]

    out_all = work_dir / "chunks_all.jsonl"
    summary_all = chunker.chunk_directory(md_dir, out_all, counter=counter)
    assert summary_all["published"] is True
    assert [d["source_file"] for d in summary_all["documents"]] == ["a.pdf", "b.pdf"]

    with pytest.raises(FileNotFoundError):
        chunker.chunk_files([work_dir / "missing.json"], work_dir / "missing.jsonl", counter=counter)


def test_chunk_document_multilevel_section_path_and_cross_page_join(work_dir: Path) -> None:
    sidecar = _sample_sidecar(
        file_name="colregs_cn.pdf",
        sha256="c" * 64,
        title="国际海上避碰规则",
        pages=[
            {
                "page_num": 1,
                "route": "pymupdf",
                "route_reasons": [],
                "quality": {"status": "ok"},
                "text": "B 部分 - 驾驶和航行规则\n第I 节 - 任何能见度\n第5 条 瞭望\n每一船舶在任何时候都应使用视觉听觉",
                "blocks": [
                    {
                        "block_index": 0,
                        "x0": 50.0,
                        "y0": 80.0,
                        "x1": 300.0,
                        "y1": 96.0,
                        "text": "B 部分 - 驾驶和航行规则",
                        "role": "heading",
                        "section_level": 2,
                    },
                    {
                        "block_index": 1,
                        "x0": 50.0,
                        "y0": 110.0,
                        "x1": 300.0,
                        "y1": 124.0,
                        "text": "第I 节 - 任何能见度",
                        "role": "heading",
                        "section_level": 3,
                    },
                    {
                        "block_index": 2,
                        "x0": 50.0,
                        "y0": 140.0,
                        "x1": 220.0,
                        "y1": 154.0,
                        "text": "第5 条 瞭望",
                        "role": "heading",
                        "section_level": 4,
                    },
                    {
                        "block_index": 3,
                        "x0": 50.0,
                        "y0": 720.0,
                        "x1": 520.0,
                        "y1": 740.0,
                        "text": "每一船舶在任何时候都应使用视觉听觉",
                        "role": "body",
                    },
                ],
                "native_tables": [],
                "image_assets": [],
            },
            {
                "page_num": 2,
                "route": "pymupdf",
                "route_reasons": [],
                "quality": {"status": "ok"},
                "text": "以及适合当时环境和情况的一切有效手段保持正规的瞭望。",
                "blocks": [
                    {
                        "block_index": 0,
                        "x0": 50.0,
                        "y0": 90.0,
                        "x1": 520.0,
                        "y1": 110.0,
                        "text": "以及适合当时环境和情况的一切有效手段保持正规的瞭望。",
                        "role": "body",
                        "continued_from_previous_page": True,
                    }
                ],
                "native_tables": [],
                "image_assets": [],
            },
        ],
    )

    counter = TokenCounter(None, "utf8_conservative")
    chunks, report = chunker.chunk_document(
        sidecar,
        work_dir / "colregs_cn.json",
        counter=counter,
    )
    assert report["status"] == "ok"
    assert len(chunks) == 1
    chunk = chunks[0]
    assert chunk["section_path"] == [
        "B 部分 - 驾驶和航行规则",
        "第I 节 - 任何能见度",
        "第5 条 瞭望",
    ]
    assert chunk["section"] == "B 部分 - 驾驶和航行规则"
    assert chunk["subsection"] == "第5 条 瞭望"
    assert chunk["pages"] == [1, 2]
    assert chunk["page_start"] == 1
    assert chunk["page_end"] == 2
    assert (
        chunk["text"]
        == "每一船舶在任何时候都应使用视觉听觉以及适合当时环境和情况的一切有效手段保持正规的瞭望。"
    )


def test_split_table_row_lossless_fragmentation_and_budget(work_dir: Path) -> None:
    counter = TokenCounter(None, "utf8_conservative")
    headers = ["Category", "Discharge Requirement"]
    long_cell = "<br>".join(f"Item {i}: discharge permitted outside special areas at >= 12 nm" for i in range(1, 25))
    row = ["Food wastes", long_cell]
    max_tokens = 320

    fragments = list(
        chunker.split_table_row(
            headers,
            row,
            row_index=0,
            prefix="Title: MARPOL Annex V",
            caption="Table 1 Overview\n\n",
            counter=counter,
            max_tokens=max_tokens,
        )
    )
    assert len(fragments) >= 3
    for text, extra in fragments:
        assert counter.count(f"Title: MARPOL Annex V\n\n{text}") <= max_tokens
        assert extra["table_row_start"] == 0
        assert extra["table_row_end"] == 0
        assert extra["table_row_fragment_count"] == len(fragments)

    reconstructed_col1 = "".join(
        cell["cell_text"]
        for _, extra in fragments
        for cell in extra["table_cell_fragments"]
        if cell["column_index"] == 1 and cell["fragment_kind"] == "value"
    )
    assert reconstructed_col1 == long_cell

    # End-to-end through chunk_document triggers oversize_table_row path cleanly.
    sidecar = _sample_sidecar(
        file_name="marpol_table.pdf",
        sha256="d" * 64,
        pages=[
            {
                "page_num": 1,
                "route": "pymupdf_table",
                "route_reasons": [],
                "quality": {"status": "ok"},
                "text": "Table 1 Overview",
                "blocks": [
                    {
                        "block_index": 0,
                        "x0": 50.0,
                        "y0": 80.0,
                        "x1": 250.0,
                        "y1": 95.0,
                        "text": "Table 1 Overview",
                        "role": "caption",
                    }
                ],
                "native_tables": [
                    {
                        "table_index": 1,
                        "bbox": [50.0, 100.0, 540.0, 350.0],
                        "headers": headers,
                        "rows": [row],
                        "markdown": "| Category | Discharge Requirement |\n| --- | --- |\n| Food wastes | ... |",
                    }
                ],
                "image_assets": [],
            }
        ],
    )
    cfg = chunker.ChunkerConfig(target_tokens=220, max_tokens=360, overlap_tokens=40, min_tokens=30)
    chunks, report = chunker.chunk_document(
        sidecar,
        work_dir / "marpol_table.json",
        config=cfg,
        counter=counter,
    )
    assert report["split_table_row_chunks"] == len(chunks)
    assert all(c["split_reason"] == "oversize_table_row" for c in chunks)
    assert all(c["token_count"] <= cfg.max_tokens for c in chunks)


# ---------------------------------------------------------------------------
# 3. Cleaner unit tests
# ---------------------------------------------------------------------------


def test_cleaner_page_numbers_captions_and_hyphenation() -> None:
    for page_num in ("12", "- 5 -", "Page 3 of 10", "Annex, page 4", "第 3 页", "iv", "3 / 12"):
        assert cleaner._looks_like_page_number(page_num), page_num
    for non_page in ("Article 5", "Chapter 2", "12345", "Section IV"):
        assert not cleaner._looks_like_page_number(non_page), non_page

    for caption in (
        "Figure 1. Ship routing layout",
        "Fig. 2a: Speed profile across channels",
        "Table 3 Summary of carbon intensity ratings",
        "图 1 航路示意图",
        "表 2 排放标准对比",
    ):
        assert cleaner._looks_like_caption(caption), caption
    for prose in (
        "Figure 10 shows the collision avoidance trajectory.",
        "Table 2 lists all vessels inspected in 2025.",
        "图 1 所示为主要航道分布。",
        "表 2 中的参数均已通过校验。",
    ):
        assert not cleaner._looks_like_caption(prose), prose

    raw = "Maritime transpor-\ntation\x00  and\u00a0safety\r\n\r\n\r\n\r\nRule 1."
    assert cleaner.normalize_text(raw) == "Maritime transportation and safety\n\nRule 1."


# ---------------------------------------------------------------------------
# 4. Structure classifier, guardrails, math detection & reflow tests
# ---------------------------------------------------------------------------


def test_structure_headings_chinese_english_and_numbered() -> None:
    # Chinese structural headings
    for text, expected in (
        ("第一章 总则", 2),
        ("第一节 船舶航行", 3),
        ("第1 条 适用范围", 4),
        ("附录一", 2),
        ("一、总体要求", 2),
    ):
        ln = _make_line(text, font_size=10.5)
        assert (
            structure._classify_heading(
                ln,
                page_num=1,
                body_font_size=10.5,
                toc_by_page={},
                isolated_vertical=True,
                wrapped_into_body=False,
            )
            == expected
        ), text

    # Chinese prose beginning with legal reference is NOT a heading
    prose_cn = _make_line("第一条规定的内容适用于所有海船", font_size=10.5)
    assert (
        structure._classify_heading(
            prose_cn,
            page_num=2,
            body_font_size=10.5,
            toc_by_page={},
            isolated_vertical=False,
            wrapped_into_body=False,
        )
        is None
    )

    # English structural headings
    for text, expected in (
        ("PART II Hours of Work", 2),
        ("Section 3 Safety Management", 3),
        ("Regulation 4 Scope", 4),
    ):
        ln = _make_line(text, font_size=10.0, bold_ratio=1.0)
        assert (
            structure._classify_heading(
                ln,
                page_num=2,
                body_font_size=10.0,
                toc_by_page={},
                isolated_vertical=True,
                wrapped_into_body=False,
            )
            == expected
        ), text

    # Lowercase prose words never match English heading regex or numbered headings
    for non_heading in (
        "part 2 of this Convention applies",
        "Regulation 3 applies to all ships",
        "1.2 applies to all cargo ships",
    ):
        ln = _make_line(non_heading, font_size=10.0)
        assert (
            structure._classify_heading(
                ln,
                page_num=3,
                body_font_size=10.0,
                toc_by_page={},
                isolated_vertical=True,
                wrapped_into_body=False,
            )
            is None
        ), non_heading

    # Numbered headings
    numbered = _make_line("1.2 Safety Requirements", font_size=10.0, bold_ratio=1.0)
    assert (
        structure._classify_heading(
            numbered,
            page_num=3,
            body_font_size=10.0,
            toc_by_page={},
            isolated_vertical=True,
            wrapped_into_body=False,
        )
        == 3
    )


def test_structure_toc_priority_and_period_guardrail() -> None:
    comma_heading = (
        "MARPOL Annex VI, Chapter 4, Regulations on Carbon Intensity, "
        "Energy Efficiency, and Operational Compliance"
    )
    assert structure._violates_heading_guardrail(comma_heading) is True

    toc_by_page = {
        5: [(2, cleaner._normalize_title_for_match(comma_heading))],
    }
    ln = _make_line(comma_heading, font_size=10.5)
    assert (
        structure._classify_heading(
            ln,
            page_num=5,
            body_font_size=10.5,
            toc_by_page=toc_by_page,
            isolated_vertical=False,
            wrapped_into_body=False,
        )
        == 2
    )

    # Trailing sentence periods must still be blocked by guardrail
    assert structure._violates_heading_guardrail("1.2 Safety Requirements.") is True
    assert structure._violates_heading_guardrail("第一章 总则。") is True


def test_structure_math_detection_and_false_positive_rejection() -> None:
    for real_math in (
        "I = 3.43 × 10^6 × T × D^2",
        "∑ x_i ≤ 100",
        "CII = M / (C × D)",
    ):
        assert structure._looks_like_math_line(_make_line(real_math)) is True, real_math

    for non_math in (
        "+44 (0)20 3817 2000",
        "- 12 -",
        "(No. 98);",
        "https://imo.org/ref?id=12",
        "This value = the total deadweight capacity",
        "航速 = 距离 / 时间",
    ):
        assert structure._looks_like_math_line(_make_line(non_math)) is False, non_math


def test_structure_standalone_enum_and_bare_label_reflow() -> None:
    # Standalone enum matches genuine list markers, not acronyms like "(MCA)"
    for marker in ("(a)", "(i)", "（一）", "1.", ".7"):
        assert structure._STANDALONE_ENUM_RE.fullmatch(marker), marker
    for acronym in ("(MCA)", "(IMO)", "(SOLAS)"):
        assert not structure._STANDALONE_ENUM_RE.fullmatch(acronym), acronym

    profile = layout._DocProfile(
        body_font_size=10.0,
        median_line_gap=3.5,
        repeated_chrome=set(),
        toc_by_page={},
    )

    # Case A: Bare label followed by short isolated subtitle -> attached with "- "
    lines_subtitle = [
        _make_line("Regulation 3", y0=100, y1=112, role="heading", section_level=4, bold_ratio=1.0),
        _make_line("Exceptions and exemptions", x0=50, y0=116, x1=210, y1=128, role="body"),
        _make_line(
            "The provisions of this Chapter shall apply to all ships on international voyages.",
            x0=50,
            y0=145,
            x1=520,
            y1=157,
            role="body",
        ),
    ]
    blocks_a = structure._reflow_page_blocks(lines_subtitle, profile=profile)
    assert blocks_a[0].role == "heading"
    assert blocks_a[0].text == "Regulation 3 - Exceptions and exemptions"

    # Case B: Bare label followed by full-width body line wrapping onto next body line -> NOT attached
    lines_wrapped_body = [
        _make_line("Regulation 3", y0=100, y1=112, role="heading", section_level=4, bold_ratio=1.0),
        _make_line(
            "Every seagoing vessel engaged in international trade must comply with",
            x0=50,
            y0=116,
            x1=520,
            y1=128,
            role="body",
        ),
        _make_line(
            "the safety standards established by the Administration under this Code.",
            x0=50,
            y0=131,
            x1=480,
            y1=143,
            role="body",
        ),
    ]
    blocks_b = structure._reflow_page_blocks(lines_wrapped_body, profile=profile)
    assert blocks_b[0].role == "heading"
    assert blocks_b[0].text == "Regulation 3"
    assert blocks_b[1].role == "body"
    assert "Every seagoing vessel engaged in international trade" in blocks_b[1].text


# ---------------------------------------------------------------------------
# 5. Re-export compatibility after module split
# ---------------------------------------------------------------------------


def test_module_split_reexports_are_backward_compatible() -> None:
    assert assets.NativeTable is tables.NativeTable
    assert assets.extract_native_tables is tables.extract_native_tables
    assert parser.NativeTable is tables.NativeTable
    assert parser.ImageAsset is assets.ImageAsset
