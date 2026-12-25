"""Ragas 0.4.x 评测适配器：DeepSeek 裁判模型 + 本地 BGE-M3 向量编码（零 OpenAI Key 依赖）。"""

from __future__ import annotations

import asyncio
import logging
import math
from typing import Any

from backends.app.client.embedding_client import QueryEncoder
from backends.app.config.settings import DATA_DIR, Settings

logger = logging.getLogger(__name__)


def _build_ragas_embedding() -> tuple[Any, QueryEncoder]:
    """将项目本地 BGE-M3 QueryEncoder 适配为 Ragas BaseRagasEmbedding（CPU 运行，避免抢占显存）。"""
    from ragas.embeddings import BaseRagasEmbedding

    encoder = QueryEncoder(DATA_DIR / "embeddings", device="cpu")

    class _LocalBGEEmbedding(BaseRagasEmbedding):
        def embed_text(self, text: str, **kwargs: Any) -> list[float]:
            return encoder.encode(text).tolist()

        async def aembed_text(self, text: str, **kwargs: Any) -> list[float]:
            return await asyncio.to_thread(self.embed_text, text)

        def embed_texts(self, texts: list[str], **kwargs: Any) -> list[list[float]]:
            return [self.embed_text(t) for t in texts]

        async def aembed_texts(self, texts: list[str], **kwargs: Any) -> list[list[float]]:
            return await asyncio.to_thread(self.embed_texts, texts)

    return _LocalBGEEmbedding(), encoder


class RagasScorer:
    """基于 Ragas 0.4 collections 指标的异步评分器。"""

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        judge_model: str | None = None,
        enable_relevancy: bool = True,
    ) -> None:
        from openai import AsyncOpenAI
        from ragas.llms import llm_factory
        from ragas.metrics.collections import (
            AnswerRelevancy,
            ContextPrecisionWithReference,
            ContextRecall,
            Faithfulness,
        )

        cfg = settings or Settings.load()
        api_key = cfg.deepseek_api_key.get_secret_value().strip()
        if not api_key:
            raise ValueError("运行 Ragas 评分需要配置 DEEPSEEK_API_KEY")

        model = (judge_model or cfg.fast_model or cfg.deepseek_model).strip()
        client = AsyncOpenAI(api_key=api_key, base_url=cfg.deepseek_base_url.strip().rstrip("/"))
        self.llm = llm_factory(model, provider="openai", client=client, max_tokens=8192)

        self.faithfulness = Faithfulness(llm=self.llm)
        self.context_recall = ContextRecall(llm=self.llm)
        self.context_precision = ContextPrecisionWithReference(llm=self.llm)
        self._encoder: QueryEncoder | None = None
        if enable_relevancy:
            emb, self._encoder = _build_ragas_embedding()
            self.answer_relevancy = AnswerRelevancy(llm=self.llm, embeddings=emb, strictness=2)
        else:
            self.answer_relevancy = None

    def close(self) -> None:
        if self._encoder is not None:
            self._encoder.close()
            self._encoder = None

    async def score_one(
        self,
        *,
        question: str,
        answer: str,
        contexts: list[str],
        reference: str = "",
    ) -> dict[str, float]:
        """对单条样本并发计算可用的 Ragas 指标，单个指标异常不影响其他指标。"""
        scores: dict[str, float] = {}
        ctxs = [c[:2500] for c in contexts[:8] if c.strip()]

        async def run_metric(name: str, coro: Any) -> None:
            try:
                res = await coro
                val = float(getattr(res, "value", res))
                if math.isfinite(val):
                    scores[name] = round(val, 4)
            except Exception as exc:  # noqa: BLE001
                logger.warning("Ragas 指标 %s 计算失败：%s", name, exc)

        tasks = []
        if ctxs and answer.strip():
            tasks.append(run_metric("ragas_faithfulness", self.faithfulness.ascore(user_input=question, response=answer, retrieved_contexts=ctxs)))
        if self.answer_relevancy is not None and answer.strip():
            tasks.append(run_metric("ragas_answer_relevancy", self.answer_relevancy.ascore(user_input=question, response=answer)))
        if ctxs and reference.strip():
            tasks.append(run_metric("ragas_context_recall", self.context_recall.ascore(user_input=question, retrieved_contexts=ctxs, reference=reference)))
            tasks.append(run_metric("ragas_context_precision", self.context_precision.ascore(user_input=question, reference=reference, retrieved_contexts=ctxs)))

        if tasks:
            await asyncio.gather(*tasks)
        return scores
