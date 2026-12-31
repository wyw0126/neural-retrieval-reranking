"""Authenticated single-owner Agent API; shared engine and bounded in-flight work."""
import asyncio
import hashlib
import hmac
import logging
from typing import Annotated, Literal
from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from pydantic import Field, StringConstraints
from app.schemas import SearchRequest, ResponseModel, ErrorResponse
from app.api.rag import EvidenceResponse, CitationReportResponse, NonNegative, Duration
from app.api.errors import error_response
from app.llm.exceptions import LLMConfigurationError, LLMCircuitOpen, LLMRequestError, LLMResponseError
from app.llm.schemas import TokenUsage
from app.rag.prompts import PromptBudgetError
from app.rag.citations import RAGCitationError

router=APIRouter(prefix="/agent",tags=["agent"])
bearer=HTTPBearer(auto_error=False)
ThreadID=Annotated[str,StringConstraints(pattern=r"^[A-Za-z0-9_-]{1,64}$",min_length=1,max_length=64)]


class ChatRequest(SearchRequest):
    thread_id: ThreadID
    auto_route: bool | None=None
    rewrite: bool | None=None
    query_strategy: Literal["original","adaptive","single_rewrite","multi_query"] | None=None
    grade: bool | None=None
    iterative: bool | None=None
    evidence_retention: bool=False
    max_retries: Annotated[int,Field(strict=True,ge=0,le=2)] | None=None


class Answer(ResponseModel):
    answer: str
    citations: list[int]
    insufficient_evidence: bool


class MemoryStats(ResponseModel):
    history_turns_used: NonNegative
    history_turns_retained: NonNegative
    resolution_model: str | None
    resolution_usage: TokenUsage | None
    resolution_attempts: NonNegative
    resolution_ms: Duration


class ChatResponse(ResponseModel):
    thread_id: str
    query: str
    resolved_question: str
    answer: Answer
    answer_mode: Literal["social","refusal","grounded_rag"]
    evidence: list[EvidenceResponse]
    cited_evidence: list[EvidenceResponse]
    citation_report: CitationReportResponse
    citation_first_pass_valid: bool | None=None
    citation_error_code: str | None=None
    citation_repair_status: str="not_run"
    citation_repair_attempts: NonNegative=0
    citation_repair_usage: TokenUsage | None=None
    refusal_reason: str | None
    route: str
    query_strategy: str | None=None
    evidence_retention: bool=False
    search_queries: list[str]
    retry_count: NonNegative
    retry_stop: str | None
    evidence_rounds: list[dict]=Field(default_factory=list)
    grade_history: list[dict]
    evidence_grade: dict | None
    tool_calls: list[dict]
    trace: list[dict]
    candidate_count: NonNegative
    retrieved_count: NonNegative
    retrieval_timings_ms: dict[str,Duration]
    retrieval_runs: list[dict]
    router_usage: TokenUsage | None
    rewrite_usage: TokenUsage | None
    grader_usage: TokenUsage | None
    retry_usage: TokenUsage | None
    usage: TokenUsage | None
    judge_usage: TokenUsage | None
    router_attempts: NonNegative
    rewrite_attempts: NonNegative
    grader_attempts: NonNegative
    retry_attempts: NonNegative
    attempts: NonNegative
    judge_attempts: NonNegative
    total_ms: Duration
    conversation_total_ms: Duration
    memory: MemoryStats


class HistoryTurn(ResponseModel):
    question: str
    resolved_question: str
    answer: str
    insufficient_evidence: bool


class HistoryResponse(ResponseModel):
    thread_id: str
    history: list[HistoryTurn]


async def authorized(request: Request, credentials: Annotated[HTTPAuthorizationCredentials | None,Depends(bearer)]):
    state=request.app.state
    if not getattr(state,"ready",False) or getattr(state,"conversation",None) is None:
        raise HTTPException(503,"Agent unavailable")
    key=state.settings.agent_api_key.get_secret_value()
    if not credentials or not hmac.compare_digest(credentials.credentials.encode("utf-8"),key.encode("utf-8")):
        raise HTTPException(401,"Invalid Agent credentials",headers={"WWW-Authenticate":"Bearer"})
    # One configured operator key. Namespace API threads away from CLI threads.
    # Stable across restarts with same key; rotation intentionally changes namespace.
    return key


Auth=Annotated[str,Depends(authorized)]


def internal_thread(key,thread_id):
    return hmac.new(key.encode("utf-8"),b"agent-http-v1:"+thread_id.encode("ascii"),hashlib.sha256).hexdigest()


def project_response(result,thread_id):
    data={name:result[name] for name in ChatResponse.model_fields if name!="thread_id" and name in result}
    return ChatResponse.model_validate({**data,"thread_id":thread_id})


async def start_agent_task(request, operation):
    """Acquire a slot and transfer its lifetime to the actual operation task."""
    state = request.app.state
    slots = state.agent_slots
    metrics = getattr(state, "metrics", None)
    if slots.locked():
        if metrics is not None:
            metrics.rejected.labels("agent").inc()
        return None
    await slots.acquire()
    try:
        task = asyncio.create_task(operation())
    except BaseException:
        slots.release()
        raise

    started = metrics.begin("agent") if metrics is not None else None

    def finished(done):
        slots.release()
        if metrics is not None:
            metrics.task_done("agent", started, done)
        state.agent_tasks.discard(done)
        if not done.cancelled():
            done.exception()

    state.agent_tasks.add(task)
    task.add_done_callback(finished)
    return task


def agent_busy(request):
    return error_response(request,429,"AGENT_BUSY","Agent concurrency limit reached",headers={"Retry-After":"1"})


async def bounded(request, operation):
    task = await start_agent_task(request, operation)
    if task is None:
        return agent_busy(request)
    return await await_agent_task(request, task)


async def await_agent_task(request, task, *, timeout=None):
    """Shared HTTP error mapping; timing out or cancelling a waiter leaves work running."""
    if timeout is None:
        timeout = request.app.state.settings.agent_request_timeout
    try:
        return await asyncio.wait_for(asyncio.shield(task), timeout=max(0.0, timeout))
    except asyncio.TimeoutError:
        return error_response(request,504,"AGENT_TIMEOUT","Agent deadline exceeded; submitted turn may still complete")
    except PromptBudgetError:
        return error_response(request,422,"AGENT_PROMPT_BUDGET","Agent prompt budget exceeded")
    except RAGCitationError as exc:
        logging.getLogger(__name__).warning("Agent citation validation failed: %s", exc.code)
        return error_response(request,502,"AGENT_CITATION_INVALID","Generated answer failed citation validation")
    except LLMConfigurationError:
        return error_response(request,503,"AGENT_UNAVAILABLE","Model configuration unavailable")
    except LLMCircuitOpen as exc:
        return error_response(request,503,"LLM_CIRCUIT_OPEN","Generation service temporarily isolated",
                              headers={"Retry-After":str(exc.retry_after)})
    except LLMRequestError as exc:
        status=503 if exc.status_code in (429,503) else 502
        return error_response(request,status,"LLM_UNAVAILABLE" if status==503 else "LLM_REQUEST_FAILED","Generation service request failed")
    except LLMResponseError:
        return error_response(request,502,"LLM_RESPONSE_INVALID","Generation service returned invalid response")


@router.get("/health")
async def health(request: Request,key: Auth):
    s=request.app.state.settings
    return {"status":"ok","ready":True,"memory_backend":s.agent_memory_backend,
            "semantic_validation":s.rag_semantic_validation,"evaluation_trace":s.agent_evaluation_trace,
            "llm_model":s.llm_model,"llm_temperature":s.llm_temperature,"llm_max_tokens":s.llm_max_tokens,
            "context_strategy":s.rag_context_strategy,"context_budget":s.rag_context_budget,
            "document_budget":s.rag_document_budget,"max_evidence":s.rag_max_evidence}


ERRORS={code:{"model":ErrorResponse} for code in (401,422,429,502,503,504)}


@router.post("/chat",response_model=ChatResponse,responses=ERRORS)
async def chat(body: ChatRequest,request: Request,key: Auth):
    state=request.app.state
    s=state.settings
    k=s.retrieve_top_k if body.retrieve_top_k is None else body.retrieve_top_k
    n=min(s.rerank_top_k,k) if body.rerank_top_k is None else body.rerank_top_k
    grade=s.agent_grader_enabled if body.grade is None else body.grade
    iterative=s.agent_iterative_enabled if body.iterative is None else body.iterative
    if (body.query_strategy is not None and body.rewrite is not None
            and body.rewrite != (body.query_strategy!="original")):
        return error_response(request,422,"VALIDATION_ERROR","Conflicting rewrite and query strategy")
    if n>k or (iterative and not grade) or (body.evidence_retention and not iterative):
        return error_response(request,422,"VALIDATION_ERROR","Invalid top-k or iterative retrieval without grading")
    async def run():
        result=await state.conversation.answer(internal_thread(key,body.thread_id),body.query,
            retrieve_top_k=k,rerank_top_k=n,use_reranker=body.use_reranker,auto_route=body.auto_route,
            rewrite=body.rewrite,grade=grade,iterative=iterative,max_retries=body.max_retries,
            evidence_retention=body.evidence_retention,
            **({"query_strategy":body.query_strategy} if body.query_strategy is not None else {}))
        return project_response(result,body.thread_id)
    return await bounded(request,run)


@router.get("/threads/{thread_id}/history",response_model=HistoryResponse,responses=ERRORS)
async def history(thread_id: ThreadID,request: Request,key: Auth):
    async def run():
        turns=await request.app.state.conversation.history(internal_thread(key,thread_id))
        return HistoryResponse(thread_id=thread_id,history=turns)
    return await bounded(request,run)
