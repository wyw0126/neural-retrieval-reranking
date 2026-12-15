"""Per-invocation Agent state. No clients, credentials or private reasoning."""
from operator import add
from typing import Annotated, TypedDict
from typing_extensions import NotRequired

from app.schemas import SearchResponse, SearchHitResponse
from app.rag.context import ContextResult, Evidence
from app.rag.schemas import RAGAnswer
from app.rag.citations import CitationReport
from app.llm.schemas import TokenUsage
from app.agent.grader import GradeDecision


class TraceEvent(TypedDict):
    node: str
    elapsed_ms: float
    status: str


class ToolEvent(TypedDict):
    name: str
    retrieve_top_k: int
    top_k: int
    result_count: int


class AgentState(TypedDict):
    query: str
    search_query: str
    retrieve_top_k: int
    rerank_top_k: int
    use_reranker: bool
    retry_count: int
    trace: Annotated[list[TraceEvent], add]
    tool_calls: Annotated[list[ToolEvent], add]
    auto_route: bool
    rewrite_enabled: bool
    grader_enabled: bool
    iterative_enabled: bool
    max_retries: int
    pending_queries: list[str]
    retry_stop: NotRequired[str | None]
    retry_model: NotRequired[str | None]
    retry_usage: NotRequired[TokenUsage | None]
    retry_attempts: NotRequired[int]
    grade_history: Annotated[list[dict], add]
    grade: NotRequired[GradeDecision | None]
    grader_model: NotRequired[str | None]
    grader_usage: NotRequired[TokenUsage | None]
    grader_attempts: NotRequired[int]
    search_queries: list[str]
    rewrite_model: NotRequired[str | None]
    rewrite_usage: NotRequired[TokenUsage | None]
    rewrite_attempts: NotRequired[int]
    search_runs: NotRequired[list[SearchResponse]]
    fused_hits: NotRequired[list[SearchHitResponse]]
    fusion_scores: NotRequired[dict[int, float]]
    route: NotRequired[str]
    route_source: NotRequired[str]
    router_model: NotRequired[str | None]
    router_usage: NotRequired[TokenUsage | None]
    router_attempts: NotRequired[int]
    direct_text: NotRequired[str]
    search: NotRequired[SearchResponse]
    context: NotRequired[ContextResult]
    answer: NotRequired[RAGAnswer]
    cited_evidence: NotRequired[tuple[Evidence, ...]]
    citation_report: NotRequired[CitationReport]
    refusal_reason: NotRequired[str | None]
    model: NotRequired[str | None]
    usage: NotRequired[TokenUsage | None]
    attempts: NotRequired[int]
    judge_model: NotRequired[str | None]
    judge_usage: NotRequired[TokenUsage | None]
    judge_attempts: NotRequired[int]
    prompt_bytes: NotRequired[int]

    citation_first_pass_valid: NotRequired[bool]
    citation_error_code: NotRequired[str | None]
    citation_repair_status: NotRequired[str]
    citation_repair_attempts: NotRequired[int]
    citation_repair_usage: NotRequired[TokenUsage | None]

    evidence_rounds: Annotated[list[dict], add]

    query_strategy: NotRequired[str]

    evidence_retention: NotRequired[bool]
    protected_passage_ids: NotRequired[list[int]]
