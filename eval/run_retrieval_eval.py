"""检索层消融评测脚本：批量对比 dense / lexical / hybrid 的 Recall@K、Hit@K、MRR 与延迟。

用法：
  python -m eval.run_retrieval_eval
  python -m eval.run_retrieval_eval --strategies dense lexical hybrid --top-k 5
"""

from __future__ import annotations

import argparse
import datetime
import json
import statistics
import time
from pathlib import Path
from typing import Any

from backends.app.config.settings import Settings
from backends.app.rag.retriever import HybridRetriever
from backends.app.repository.postgres_repo import DatabaseConfig

DEFAULT_DATASET = Path(__file__).resolve().parent / "datasets" / "maritime_benchmark_200.jsonl"
RESULTS_DIR = Path(__file__).resolve().parent / "results"


def load_dataset(path: Path) -> list[dict[str, Any]]:
    rows = [
        json.loads(line)
        for line in path.read_text(encoding="utf-8-sig").splitlines()
        if line.strip()
    ]
    return [r for r in rows if r.get("expected_docs")]


def _doc_matches(row: dict[str, Any], needle: str) -> bool:
    hay = " ".join(
        str(row.get(k) or "")
        for k in ("canonical_title", "title", "source_file")
    ).lower()
    return needle.lower() in hay


def evaluate_strategy(
    retriever: HybridRetriever,
    cases: list[dict[str, Any]],
    *,
    strategy: str,
    top_k: int,
) -> dict[str, Any]:
    hits, recalls, mrrs, latencies = [], [], [], []
    details: list[dict[str, Any]] = []

    for case in cases:
        t0 = time.perf_counter()
        payload = retriever.search(case["question"], top_k=top_k, strategy=strategy)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        rows = payload.get("results") or []
        latencies.append(elapsed_ms)

        expected = [str(d) for d in case["expected_docs"]]
        matched_expected = [d for d in expected if any(_doc_matches(r, d) for r in rows)]
        first_rank = next(
            (idx for idx, r in enumerate(rows, 1) if any(_doc_matches(r, d) for d in expected)),
            None,
        )
        hit = 1.0 if first_rank is not None else 0.0
        recall = len(matched_expected) / len(expected)
        mrr = (1.0 / first_rank) if first_rank is not None else 0.0

        hits.append(hit)
        recalls.append(recall)
        mrrs.append(mrr)
        details.append({
            "id": case["id"],
            "question": case["question"],
            "expected_docs": expected,
            "matched_docs": matched_expected,
            "first_rank": first_rank,
            "hit": hit,
            "recall": round(recall, 4),
            "mrr": round(mrr, 4),
            "latency_ms": round(elapsed_ms, 1),
            "top_sources": [r.get("canonical_title") or r.get("source_file") for r in rows[:3]],
        })

    n = max(len(cases), 1)
    multi = [d for d in details if len(d["expected_docs"]) >= 2]
    return {
        "strategy": strategy,
        "top_k": top_k,
        "cases": len(cases),
        "hit_at_k": round(sum(hits) / n, 4),
        "doc_recall_at_k": round(sum(recalls) / n, 4),
        "full_recall_rate": round(sum(1 for d in details if d["recall"] >= 1.0) / n, 4),
        "multi_doc_full_recall": round(sum(1 for d in multi if d["recall"] >= 1.0) / len(multi), 4) if multi else None,
        "mrr": round(sum(mrrs) / n, 4),
        "avg_latency_ms": round(statistics.mean(latencies), 1) if latencies else 0.0,
        "details": details,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--strategies", nargs="+", default=["dense", "lexical", "hybrid"])
    parser.add_argument("--top-k", type=int, default=5)
    args = parser.parse_args()

    cases = load_dataset(args.dataset)
    if not cases:
        raise SystemExit(f"评测集中没有包含 expected_docs 的检索题：{args.dataset}")

    cfg = Settings.load()
    retriever = HybridRetriever(DatabaseConfig.from_settings(cfg))
    try:
        reports = [
            evaluate_strategy(retriever, cases, strategy=s, top_k=args.top_k)
            for s in args.strategies
        ]
    finally:
        retriever.close()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    out_file = RESULTS_DIR / f"retrieval_{ts}.json"
    out_file.write_text(json.dumps(reports, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"\n检索消融结果（{len(cases)} 题，Top-{args.top_k}）：")
    print(f"{'Strategy':<10} | {'Hit@K':>7} | {'Recall@K':>8} | {'FullRec':>7} | {'MultiFull':>9} | {'MRR':>7} | {'Avg ms':>8}")
    print("-" * 74)
    for r in reports:
        mf = f"{r['multi_doc_full_recall']:>9.3f}" if r.get("multi_doc_full_recall") is not None else f"{'-':>9}"
        print(
            f"{r['strategy']:<10} | {r['hit_at_k']:>7.3f} | {r['doc_recall_at_k']:>8.3f} | "
            f"{r['full_recall_rate']:>7.3f} | {mf} | {r['mrr']:>7.3f} | {r['avg_latency_ms']:>8.1f}"
        )
    print(f"\n详细报告已保存：{out_file}")


if __name__ == "__main__":
    main()
