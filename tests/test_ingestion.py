"""Offline fixtures for the public ingestion stages."""

import hashlib
import json

import pymupdf
import pytest

from backend.app.ingestion.chunker import chunk_directory, chunk_document
from backend.app.ingestion.chunker.tables import split_table_row
from backend.app.ingestion.chunker.units import (
    ChunkerConfig,
    document_units,
    embedding_text,
)
from backend.app.ingestion.parser import engine as parser
from backend.app.ingestion.parser import process_pdf
from backend.app.models.config import TokenCounter


@pytest.mark.parametrize("include_references", [False, True])
def test_document_sections_survive_page_breaks_and_bibliography(include_references):
    def page(num, *blocks):
        return {
            "page_num": num,
            "text": "page",
            "blocks": [
                {
                    "x0": 0,
                    "y0": i * 20,
                    "x1": 100,
                    "y1": i * 20 + 10,
                    "block_index": i,
                    **block,
                }
                for i, block in enumerate(blocks)
            ],
        }

    pages = [
        page(
            1,
            {"text": "第一章", "role": "heading", "section_level": 1},
            {"text": "1.1 适用范围", "role": "heading"},
            {"text": "船舶应保持"},
        ),
        page(
            2,
            {"text": "安全航速", "continued_from_previous_page": True},
            {"text": "参考文献", "role": "title"},
            {"text": "来源", "role": "heading"},
        ),
        page(
            3,
            {"text": "附录 A", "role": "heading", "section_level": 1},
            {"text": "速度表"},
            {"text": "附录正文"},
        ),
    ]
    config = ChunkerConfig(include_references=include_references)
    units, skipped = document_units({"pages": pages}, config, "doc")
    assert not skipped
    assert units[0].text == "船舶应保持安全航速"
    assert units[0].pages == [1, 2]
    assert units[0].section_path == ("第一章", "1.1 适用范围")
    assert units[-1].section_path == ("附录 A - 速度表",)
    assert units[-1].text == "附录正文"
    assert len(units) == (3 if include_references else 2)
    if include_references:
        assert units[1].section_path == ("参考文献",)
        assert units[1].text == "来源"


def test_oversized_table_preserves_raw_header_and_cell_offsets():
    header = "船舶类型" * 100
    raw = "集装箱船<br>散货船\n" * 60
    counter = TokenCounter()
    fragments = list(
        split_table_row(
            [header],
            [raw],
            row_index=4,
            prefix="Title",
            caption="Table 1",
            counter=counter,
            max_tokens=256,
        )
    )
    assert all(
        counter.count(embedding_text("Title", text)) <= 256 for text, _ in fragments
    )
    cells = [meta["table_cell_fragments"][0] for _, meta in fragments]
    assert "".join(cell.get("header_text", "") for cell in cells) == header
    assert "".join(cell.get("cell_text", "") for cell in cells) == raw
    for cell in cells:
        if cell["fragment_kind"] == "value":
            assert raw[cell["char_start"] : cell["char_end"]] == cell["cell_text"]


def test_pdf_to_chunks_keeps_provenance(tmp_path):
    source = tmp_path / "rules.pdf"
    with pymupdf.open() as pdf:
        for i in range(2):
            page = pdf.new_page()
            page.insert_text((72, 80), f"Section {i + 1}", fontsize=18)
            page.insert_text(
                (72, 115), "A vessel shall maintain a proper lookout at all times."
            )
        pdf.save(source)

    output = tmp_path / "rules.md"
    document = process_pdf(source, output)
    data = json.loads(output.with_suffix(".json").read_text(encoding="utf-8"))
    assert document.page_count == len(data["pages"]) == 2
    assert all(not page.error for page in document.pages)
    assert "proper lookout" in output.read_text(encoding="utf-8")
    rows, report = chunk_document(
        data, output.with_suffix(".json"), counter=TokenCounter()
    )
    assert report["document_id"] == hashlib.sha256(source.read_bytes()).hexdigest()
    assert {p for row in rows for p in row["pages"]} == {1, 2}
    assert all(row["chunk_id"].startswith(report["document_id"][:16]) for row in rows)


def test_page_failure_keeps_original_page_numbers_and_skips_bad_text(
    tmp_path, monkeypatch
):
    source = tmp_path / "three-pages.pdf"
    with pymupdf.open() as pdf:
        for number, topic in enumerate(("navigation", "visibility", "weather"), 1):
            page = pdf.new_page()
            page.insert_text(
                (72, 350),
                f"The section on page {number} describes {topic} observations.",
            )
        pdf.save(source)

    classify = parser.classify_page_lines

    def fail_second_page(lines, **kwargs):
        if kwargs["page_num"] == 2:
            raise ValueError("page layout error")
        return classify(lines, **kwargs)

    monkeypatch.setattr(parser, "classify_page_lines", fail_second_page)
    document = parser.parse_pdf(source, extract_tables=False)
    assert [page.page_num for page in document.pages] == [1, 2, 3]
    assert document.pages[1].error == "page layout error"
    assert document.pages[1].quality.status == "error"
    assert "page 3" in document.pages[2].text
    units, skipped = document_units(
        document.to_dict(), ChunkerConfig(), document.sha256
    )
    assert skipped == [{"page": 2, "reason": "page layout error"}]
    assert {page for unit in units for page in unit.pages} == {1, 3}


def test_sidecar_without_checksum_has_stable_ids(tmp_path):
    data = {"file_name": "rules.pdf", "pages": [{"page_num": 1, "text": "安全航速"}]}
    expected = hashlib.sha256(
        json.dumps(data, sort_keys=True, ensure_ascii=False).encode()
    ).hexdigest()
    first, report = chunk_document(data, tmp_path / "x.json", counter=TokenCounter())
    second, _ = chunk_document(
        dict(reversed(data.items())), tmp_path / "x.json", counter=TokenCounter()
    )
    assert first == second
    assert first[0]["document_id"] == report["document_id"] == expected


def test_failed_batch_does_not_replace_published_chunks(tmp_path):
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    output = tmp_path / "chunks.jsonl"
    output.write_text("published", encoding="utf-8")
    (inputs / "fail.json").write_text("{", encoding="utf-8")
    with pytest.raises(RuntimeError):
        chunk_directory(inputs, output, counter=TokenCounter())
    assert output.read_text(encoding="utf-8") == "published"
