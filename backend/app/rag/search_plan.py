"""Query validation, candidate limits and channel selection."""

from dataclasses import dataclass

from .neighbors import MAX_NEIGHBOR_WINDOW

CONTENT_TYPES = ("text", "table", "figure")
STRATEGIES = ("hybrid", "dense", "lexical")
VECTOR_MODES = ("exact", "hnsw")


@dataclass(frozen=True, slots=True, kw_only=True)
class SearchPlan:
    query: str
    top_k: int
    content_type: str | None
    document_id: str | None
    source_file: str | None
    min_score: float | None
    mode: str
    strategy: str
    candidate_k: int | None
    dense_weight: float
    lexical_weight: float
    rrf_k: int
    auto_scope: bool
    bilingual: bool
    neighbor_window: int

    def __post_init__(self) -> None:
        if not self.query or not self.query.strip():
            raise ValueError("查询不能为空")
        if not 1 <= self.top_k <= 1000:
            raise ValueError("top_k 必须是 1 到 1000 的整数")
        if self.content_type is not None and self.content_type not in CONTENT_TYPES:
            raise ValueError("content_type 必须是 text、table 或 figure")
        if self.min_score is not None:
            if self.strategy == "lexical":
                raise ValueError("lexical 检索没有 dense 相似度，不能使用 min_score")
            if not -1 <= self.min_score <= 1:
                raise ValueError("min_score 必须在 -1 到 1 之间")
        if self.mode not in VECTOR_MODES:
            raise ValueError("mode 必须是 exact 或 hnsw")
        if self.strategy not in STRATEGIES:
            raise ValueError("strategy 必须是 hybrid、dense 或 lexical")
        if self.candidate_k is not None and not self.top_k <= self.candidate_k <= 1000:
            raise ValueError("candidate_k 必须是不小于 top_k、且不超过 1000 的整数")
        if self.dense_weight < 0 or self.lexical_weight < 0:
            raise ValueError("检索权重必须是非负数")
        if (
            self.strategy == "hybrid"
            and self.dense_weight == 0
            and self.lexical_weight == 0
        ):
            raise ValueError("hybrid 至少一个检索权重必须大于 0")
        if not 1 <= self.rrf_k <= 10000:
            raise ValueError("rrf_k 必须是 1 到 10000 的整数")
        if not 0 <= self.neighbor_window <= MAX_NEIGHBOR_WINDOW:
            raise ValueError(
                f"neighbor_window 必须是 0 到 {MAX_NEIGHBOR_WINDOW} 的整数"
            )

    @property
    def pool(self) -> int:
        return self.candidate_k or min(1000, max(20, self.top_k * 4))

    @property
    def channel_k(self) -> int:
        # Hybrid fallback keeps the original candidate pool.
        return self.pool if self.strategy == "hybrid" else self.top_k

    def use_dense(self, strategy: str) -> bool:
        return strategy in {"dense", "dense_fallback_no_lexical_index"} or (
            strategy == "hybrid" and self.dense_weight > 0
        )

    def use_lexical(self, strategy: str) -> bool:
        return strategy == "lexical" or (
            strategy == "hybrid" and self.lexical_weight > 0
        )
