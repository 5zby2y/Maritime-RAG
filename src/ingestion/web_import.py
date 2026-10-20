"""Save selected public pages and optionally rebuild a full corpus using cached vectors."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from runtime import PROJECT_ROOT
import argparse
import hashlib
import json
from tool_server import read_webpage
from embeddings import _atomic_json, _published_run, build_embeddings, EmbeddingConfig
from document_chunker import chunk_document, ChunkerConfig
from token_counter import TokenCounter


def save_page(source, root=PROJECT_ROOT / "data/web"):
    if not source.get("url") or not source.get("text", "").strip():
        raise ValueError("网页缺少URL或正文")
    if source.get("truncated"):
        raise ValueError("网页正文已截断，不能保存为完整入库资料")
    key = hashlib.sha256(source["url"].encode()).hexdigest()[:20]
    path = Path(root) / key
    path.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256((source["url"] + "\n" + source["text"]).encode()).hexdigest()
    sidecar = {
        "file_name": "web_" + key + ".html",
        "file_path": None,
        "sha256": digest,
        "parser_version": "web_text_v1",
        "metadata": {
            "title": source.get("title") or source["url"],
            "source_url": source["url"],
            "retrieved_at": source.get("retrieved_at"),
            "source_type": "webpage",
        },
        "pages": [{"page_num": 1, "route": "paddle", "text": source["text"]}],
    }
    _atomic_json(path / "document.json", sidecar)
    (path / "document.md").write_text(source["text"], encoding="utf-8")
    return path / "document.json"


def merged_chunks(base, additions):
    # Snapshot corpus: preserve every existing document; replace only a webpage
    # whose stable filename has a new content hash. Never publish a web-only run.
    replaced = {r["source_file"] for r in additions}
    return [r for r in base if r["source_file"] not in replaced] + additions


def prepare_corpus(root=PROJECT_ROOT):
    from embeddings import read_chunks

    run, manifest = _published_run(root / "data/embeddings")
    base = list(read_chunks(run / "chunks.jsonl"))
    config = EmbeddingConfig(**manifest["config"])
    counter = TokenCounter.load(
        manifest.get("resolved_model") or config.model_name,
        local_files_only=True,
        require_exact=True,
    )
    additions = []
    for path in sorted((root / "data/web").glob("*/document.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        chunks, _ = chunk_document(data, path, ChunkerConfig(require_exact_tokens=True), counter)
        for row in chunks:
            row.update(
                source_url=data["metadata"]["source_url"],
                source_type="webpage",
                retrieved_at=data["metadata"].get("retrieved_at"),
            )
        additions.extend(chunks)
    if not additions:
        raise ValueError("没有可入库网页")
    output = root / "data/web/combined_chunks.jsonl"
    temporary = output.with_suffix(".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        for row in merged_chunks(base, additions):
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    temporary.replace(output)
    return output, config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("url", nargs="?")
    parser.add_argument("--publish", action="store_true", help="合并全部现有资料，向量化并事务入库")
    args = parser.parse_args()
    if args.url:
        sources = read_webpage(args.url, max_chars=2_000_000).get("sources") or []
        if not sources:
            raise ValueError("网页未返回可保存的正文")
        source = sources[0]
        print("已保存：", save_page(source))
    if args.publish:
        from import_vectors import import_vectors

        chunks, config = prepare_corpus()
        build_embeddings(chunks, PROJECT_ROOT / "data/embeddings", config=config)
        print(import_vectors())
    elif not args.url:
        parser.error("请提供URL或使用--publish")


if __name__ == "__main__":
    main()
