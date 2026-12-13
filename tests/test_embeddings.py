"""Exercise publication, caching and pre-import checks without a model or database."""

import hashlib
import json
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest

from backend.app.infra.embedding_client import EmbeddingConfig
from backend.app.infra.token_counter import TokenCounter
from backend.app.ingestion import indexer
from backend.app.ingestion.chunker import chunk_document
from backend.app.ingestion.embedder import build_embeddings

IDENTITY = {"name": "离线测试", "identity_version": 2}


@pytest.fixture
def chunks(tmp_path):
    source = tmp_path / "chunks.jsonl"
    rows, _ = chunk_document(
        {"file_name": "rules.pdf", "pages": [{"page_num": 1, "text": "安全航速"}]},
        tmp_path / "rules.json",
        counter=TokenCounter(),
    )
    source.write_text(json.dumps(rows[0]) + "\n", encoding="utf-8")
    return source


def publish(chunks, output, encoder, identity=IDENTITY):
    return build_embeddings(
        chunks,
        output,
        backend=encoder,
        config=EmbeddingConfig(batch_size=1, work_window=2),
        identity=identity,
        counter=TokenCounter(),
    )


def test_published_cache_and_checked_generation(tmp_path, chunks):
    output = tmp_path / "embeddings"
    encoder = Mock()
    encoder.encode.return_value = np.ones((1, 1024), dtype=np.float32)
    first = publish(chunks, output, encoder)
    second = publish(chunks, output, encoder)
    assert first["new_vectors"] == second["cache_hits"] == 1
    assert second["new_vectors"] == 0
    encoder.encode.assert_called_once()
    # Existing model caches use this exact UTF-8 serialization.
    assert (
        second["cache_namespace"]
        == hashlib.sha256(
            json.dumps(IDENTITY, sort_keys=True, ensure_ascii=False).encode()
        ).hexdigest()
    )
    with indexer.validated_generation(output) as (run, manifest, rows, vectors):
        assert str(run) == second["output_run"] != first["output_run"]
        assert len(rows) == manifest["rows"] == 1
        assert rows[0]["vector_row"] == 0
        assert vectors.shape == (1, 1024)
        np.testing.assert_allclose(np.linalg.norm(vectors[0]), 1.0)
    assert publish(chunks, output, encoder, {"name": "other"})["new_vectors"] == 1
    config = Mock()
    with pytest.raises(RuntimeError, match="批次已切换"):
        indexer.import_vectors(output, config=config, expected_run=second["output_run"])
    config.connect.assert_not_called()


def test_failed_publication_preserves_previous_pointer(tmp_path, chunks):
    output = tmp_path / "embeddings"
    encoder = Mock()
    encoder.encode.return_value = np.ones((1, 1024), dtype=np.float32)
    publish(chunks, output, encoder)
    pointer = output / "current.json"
    previous = pointer.read_bytes()
    chunks.write_text(chunks.read_text(encoding="utf-8") * 2, encoding="utf-8")
    with pytest.raises(ValueError, match="重复 chunk_id"):
        publish(chunks, output, encoder)
    encoder.encode.assert_called_once()
    assert pointer.read_bytes() == previous
    assert not list(output.glob(".building-*"))


def test_import_pins_one_generation_before_database_check(
    tmp_path, chunks, monkeypatch
):
    output = tmp_path / "embeddings"
    encoder = Mock()
    encoder.encode.return_value = np.ones((1, 1024), dtype=np.float32)
    report = publish(chunks, output, encoder)
    published = Mock(wraps=indexer.published_run)
    inspect = Mock(return_value={"ready": False})
    monkeypatch.setattr(indexer, "published_run", published)
    monkeypatch.setattr(indexer, "inspect_database", inspect)
    config = Mock()
    with pytest.raises(RuntimeError, match="数据库未初始化"):
        indexer.import_vectors(output, config=config)
    published.assert_called_once_with(output)
    (Path(report["output_run"]) / "chunks.jsonl").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="校验失败"):
        indexer.import_vectors(output, config=config)
    inspect.assert_called_once_with(config)
    config.connect.assert_not_called()
