"""Exercise search on a single simulated PostgreSQL snapshot without loading a model."""

from unittest.mock import MagicMock, Mock

import pytest

from backend.app.rag import retriever


@pytest.fixture
def engine(monkeypatch):
    config = MagicMock()
    cursor = config.connect.return_value.__enter__.return_value.cursor.return_value.__enter__.return_value
    cursor.fetchone.side_effect = [
        {"name": "vector", "extversion": "0.8.0"},
        {
            "run_id": "r",
            "model_id": "m",
            "dimension": 1024,
            "manifest": {"config": {"model": "m"}, "cache_namespace": "m"},
        },
        {"exists": True},
    ]
    cursor.fetchall.return_value = []
    search = retriever.SearchEngine(config)
    monkeypatch.setattr(search, "_encode_query", Mock(return_value="[0]"))
    row = {"chunk_id": "a", "document_id": "v", "title": "SOLAS"}
    monkeypatch.setattr(
        retriever, "vector_search", Mock(return_value=[dict(row, score=0.8)])
    )
    monkeypatch.setattr(
        retriever, "keyword_search", Mock(return_value=[dict(row, lexical_score=0.3)])
    )
    return search, cursor


@pytest.mark.parametrize("strategy", ["dense", "lexical", "hybrid"])
def test_search_channels(engine, strategy):
    search, _ = engine
    result = search.search("SOLAS", strategy=strategy, top_k=1, neighbor_window=0)
    assert search.config.connect.call_count == 1
    assert result["strategy"] == result["results"][0]["retrieval_method"] == strategy
    assert result["results"][0]["rank"] == 1
    assert result["channel_counts"] == {
        "dense": int(strategy != "lexical"),
        "lexical": int(strategy != "dense"),
    }
    assert bool(result["fusion"]) == (strategy == "hybrid")
    assert bool(result["lexical_query"]) == (strategy != "dense")


def test_hnsw_falls_back_to_exact(engine):
    search, _ = engine
    result = search.search(
        "SOLAS", strategy="dense", mode="hnsw", top_k=2, neighbor_window=0
    )
    assert result["mode"] == "exact_fallback"
    assert [c.kwargs["mode"] for c in retriever.vector_search.call_args_list] == [
        "hnsw",
        "exact",
    ]


@pytest.mark.parametrize("strategy", ["lexical", "hybrid"])
def test_missing_lexical_index(engine, strategy):
    search, cursor = engine
    extension, run, _ = cursor.fetchone.side_effect
    cursor.fetchone.side_effect = [extension, run, None]
    if strategy == "lexical":
        with pytest.raises(RuntimeError, match="词法索引"):
            search.search("SOLAS", strategy=strategy)
    else:
        result = search.search("SOLAS", strategy=strategy, neighbor_window=0)
        assert result["strategy"] == "dense_fallback_no_lexical_index"
        assert result["results"][0]["retrieval_method"] == "dense"
        assert result["fusion"] is None


def test_hybrid_threshold_applies_to_original_dense_score(engine):
    search, _ = engine
    assert search.search("SOLAS", min_score=0.85)["results"] == []


@pytest.mark.parametrize("strategy", ["hybrid", "lexical", "dense"])
def test_lexical_summary_reuses_channel_terms(engine, monkeypatch, strategy):
    search, cursor = engine
    build = Mock(wraps=retriever.build_lexical_terms)
    monkeypatch.setattr(retriever, "build_lexical_terms", build)
    result = search.search("SOLAS 安全航速", strategy=strategy, neighbor_window=0)
    if strategy == "dense":
        build.assert_not_called()
        assert not any(
            "information_schema.columns" in str(c.args[0])
            for c in cursor.execute.call_args_list
        )
    else:
        build.assert_called_once()
        terms = retriever.keyword_search.call_args.kwargs["terms"]
        assert result["lexical_query"] == " | ".join(
            f"{t.display}({t.kind}:{t.weight:g})" for t in terms[:12]
        )


def test_catalog_refreshes_when_same_batch_is_relabelled(engine):
    search, cursor = engine
    extension, run, _ = cursor.fetchone.side_effect
    cursor.fetchone.side_effect = [extension, run, extension, run, extension, run]
    document = {
        "document_id": "v",
        "version_id": "v",
        "logical_document_id": "d",
        "source_file": "rules.pdf",
    }
    cursor.fetchall.side_effect = [
        [dict(document, canonical_title=title)]
        for title in ("Old version", "New version")
    ]
    for title in ("Old version", "New version"):
        response = search.search(title, strategy="dense", neighbor_window=0)
        assert response["filters"]["document_id"] == "v"
        assert response["matched_documents"][0]["canonical_title"] == title
    search.search(
        "question", source_file="rules.pdf", strategy="dense", neighbor_window=0
    )
    assert cursor.fetchall.call_count == 2


@pytest.mark.parametrize("ids", [[{}], [["C1"]], ["C1", "C1"], ["unknown"]])
def test_invalid_rerank_selection_keeps_baseline(ids):
    from backend.app.rag.comparison import _llm_rerank

    client = Mock()
    client.complete_planning_json.return_value = {"data": {"ids": ids}}
    rows = [{"source_file": name} for name in ("a", "b", "c")]
    assert _llm_rerank(client, "question", rows, 2) == (rows[:2], False)
