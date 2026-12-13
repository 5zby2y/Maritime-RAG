"""Offline fixtures for the public ingestion stages."""

import hashlib
import json

import pymupdf
import pytest

from backend.app.infra.token_counter import TokenCounter
from backend.app.ingestion.chunker import chunk_directory, chunk_document
from backend.app.ingestion.parser import process_pdf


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
