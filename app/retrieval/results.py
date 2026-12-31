"""Shared immutable retrieval response types."""
from dataclasses import dataclass, asdict


@dataclass(frozen=True)
class SearchHit:
    passage_id: int
    text: str
    retrieval_score: float
    rerank_score: float | None
    retrieval_rank: int
    rank: int


@dataclass(frozen=True)
class SearchResponse:
    query: str
    use_reranker: bool
    requested_retrieve_top_k: int
    requested_result_top_k: int
    candidate_count: int
    results: tuple[SearchHit, ...]
    timings_ms: dict[str, float]
    dense_candidate_ids: tuple[int, ...] | None = None

    def to_dict(self) -> dict:
        return asdict(self)


