"""Shared token counting and lossless text splitting for ingestion."""

from __future__ import annotations

import logging
from functools import lru_cache
from typing import Any

from .model_cache import CACHE_HUB, local_model_path

logger = logging.getLogger(__name__)


class TokenCounter:
    def __init__(self, tokenizer: Any = None, model_name: str = "BAAI/bge-m3"):
        self.tokenizer = tokenizer
        self.model_name = model_name
        self.mode = "bge_tokenizer" if tokenizer is not None else "utf8_conservative"
        self._count_cached = lru_cache(maxsize=8192)(self._count_uncached)

    @classmethod
    def load(
        cls,
        model_name: str = "BAAI/bge-m3",
        *,
        require_exact: bool = False,
    ) -> TokenCounter:
        try:
            from transformers import AutoTokenizer

            resolved = str(local_model_path(model_name))
            tokenizer = AutoTokenizer.from_pretrained(
                resolved,
                local_files_only=True,
                trust_remote_code=False,
                cache_dir=str(CACHE_HUB),
            )
            return cls(tokenizer, model_name)
        except (ImportError, OSError) as exc:
            if require_exact:
                raise RuntimeError(
                    "BGE tokenizer 无法加载，请检查依赖并提供完整的本地模型目录。"
                ) from exc
            logger.warning(
                "没有可用的 BGE tokenizer，使用 UTF-8 字节数保守计数；切块会偏短。原因：%s",
                exc,
            )
            return cls(None, model_name)

    def _count_uncached(self, text: str) -> int:
        if self.tokenizer is None:
            return len(text.encode("utf-8")) + 2
        return len(
            self.tokenizer.encode(text, add_special_tokens=True, truncation=False)
        )

    def count(self, text: str) -> int:
        return self._count_cached(text)

    def prefix_length(self, text: str, budget: int) -> int:
        low, high = 0, len(text)
        while low < high:
            mid = (low + high + 1) // 2
            if self.count(text[:mid]) <= budget:
                low = mid
            else:
                high = mid - 1
        while low and self.count(text[:low]) > budget:
            low -= 1
        return low

    def split(self, text: str, budget: int) -> list[str]:
        if budget < 8:
            raise ValueError("切块内容预算过小，请增大 max_tokens 或减少标题上下文。")
        result = []
        remaining = text.strip()
        while remaining:
            if self.count(remaining) <= budget:
                result.append(remaining)
                break
            end = self.prefix_length(remaining, budget)
            if end == 0:
                raise ValueError("单个字符超过 token 预算。")
            floor = max(1, int(end * 0.65))
            candidates = [
                i + 1
                for i, c in enumerate(remaining[:end])
                if i + 1 >= floor and c in "\n。！？.!?;； "
            ]
            if candidates:
                end = candidates[-1]
            part = remaining[:end].strip()
            if part:
                result.append(part)
            remaining = remaining[end:].lstrip()
        return result

    def tail(self, text: str, budget: int) -> str:
        if budget <= 2:
            return ""
        low, high = 0, len(text)
        while low < high:
            mid = (low + high + 1) // 2
            if self.count(text[-mid:]) <= budget:
                low = mid
            else:
                high = mid - 1
        result = text[-low:].strip() if low else ""
        while result and self.count(result) > budget:
            result = result[1:]
        return result
