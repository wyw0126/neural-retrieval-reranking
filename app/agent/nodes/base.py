"""Thin graph nodes reusing the existing RAG components."""
import asyncio
from time import perf_counter

from app.agent.state import AgentState
from app.config import Settings
from app.rag.chain import SearchBackend, GenerationBackend
from app.rag.context import ContextBuilder
from app.rag.prompts import PromptBuilder
from app.rag.citations import CitationValidator, CitationReport, RAGCitationError
from app.llm.schemas import ChatMessage
from app.llm.client import message_bytes, prepare_json_messages
from app.llm.exceptions import LLMRequestError, LLMResponseError
from app.rag.schemas import RAGAnswer
from app.agent.tools import ToolRegistry
from app.agent.router import choose_route, social_reply
from app.agent.rewrite import rewrite_query
from app.agent.fusion import fuse_results, retain_evidence
from app.agent.grader import grade_evidence
from app.agent.iterative import plan_retry, accumulate_usage


def event(node, started, status="ok"):
    return [{"node":node,"elapsed_ms":(perf_counter()-started)*1000,"status":status}]


class AgentNodes:
    def __init__(self, settings: Settings, retrieval: SearchBackend, llm: GenerationBackend, *, private_corpus=False):
        self.settings=settings
        self.private_corpus=private_corpus
        self.retrieval=retrieval
        self.tools=ToolRegistry(settings,retrieval)
        self.llm=llm
        self.context_builder=ContextBuilder(settings)
        self.prompt_builder=PromptBuilder(settings)
        self.validator=CitationValidator(settings,llm)

    async def route(self,state: AgentState):
        t=perf_counter()
        decision,result=await choose_route(state["query"],self.tools.definitions(),
            self.llm,self.settings.rag_prompt_budget_bytes)
        route=decision.route
        source="llm"
        if route=="direct" and social_reply(state["query"]) is None:
            route="reranked_search"
            source="direct_guard_fallback"
        return {"route":route,"route_source":source,
                "use_reranker":route=="reranked_search",
                "router_model":result.model,"router_usage":result.usage,
                "router_attempts":result.attempts,"trace":event("route",t)}

    async def direct(self,state: AgentState):
        t=perf_counter()
        text=social_reply(state["query"])
        if text is None:
            raise ValueError("Direct route is restricted to standalone social utterances")
        return {"direct_text":text,"trace":event("direct",t)}

    async def unsupported(self,state: AgentState):
        t=perf_counter()
        return {"answer":RAGAnswer(answer="当前系统仅支持知识检索与问答，无法执行该任务。 / This task is outside the available knowledge retrieval tools.",
                                  citations=[],insufficient_evidence=True),
                "refusal_reason":"unsupported_task","trace":event("unsupported",t,"refused")}

    async def rewrite(self,state: AgentState):
        t=perf_counter()
        queries,result=await rewrite_query(state["query"],self.llm,self.settings.rag_prompt_budget_bytes,strategy=state.get("query_strategy","adaptive"), preserve_language=self.private_corpus)
        return {"search_query":queries[0],"search_queries":queries,"pending_queries":queries,
                "rewrite_model":result.model,"rewrite_usage":result.usage,
                "rewrite_attempts":result.attempts,"trace":event("rewrite",t)}

    async def retrieve(self,state: AgentState):
        t=perf_counter()
        name="reranked_search" if state["use_reranker"] else "dense_search"
        runs=list(state.get("search_runs",[]))
        calls=[]
        for query in state["pending_queries"]:
            search=await self.tools.invoke(name,{"query":query,
                "retrieve_top_k":state["retrieve_top_k"],"top_k":state["rerank_top_k"]})
            runs.append(search)
            calls.append({"name":name,"retrieve_top_k":search.requested_retrieve_top_k,
                "top_k":search.requested_result_top_k,"result_count":len(search.results)})
        protected=[]
        if state.get("evidence_retention",False) and state["retry_count"]>0 and state.get("grade") is not None:
            hits,scores,protected=retain_evidence(runs,state["rerank_top_k"],state["context"],state["grade"],
                self.settings.rag_max_evidence,self.settings.rag_context_budget)
        else:
            hits,scores=fuse_results(runs,state["rerank_top_k"])
        return {"search":runs[0],"search_runs":runs,"fused_hits":hits,"fusion_scores":scores,"protected_passage_ids":protected,
                "tool_calls":calls,"trace":event("retrieve",t)}

    async def retry(self,state: AgentState):
        t=perf_counter()
        queries,result=await plan_retry(state["query"],state["grade"].missing_information,
            state["search_queries"],self.llm,self.settings.rag_prompt_budget_bytes,
            preserve_language=self.private_corpus)
        attempts=state["retry_attempts"]
        return {"pending_queries":queries,
                "search_queries":state["search_queries"]+queries,
                "retry_count":state["retry_count"]+int(bool(queries)),
                "retry_stop":None if queries else "no_new_queries",
                "retry_model":result.model,
                "retry_usage":accumulate_usage(state["retry_usage"],attempts,result),
                "retry_attempts":attempts+result.attempts,
                "trace":event("retry",t,"ok" if queries else "no_new_queries")}

    async def context(self,state: AgentState):
        t=perf_counter()
        context=await asyncio.to_thread(self.context_builder.build,state["fused_hits"],query=state["query"])
        rounds=[]
        if self.settings.agent_evaluation_trace:
            rounds.append({"round":state["retry_count"],"run_count":len(state["search_runs"]),
                "fusion_result_ids":[h.passage_id for h in state["fused_hits"]],
                "context_evidence_ids":[e.passage_id for e in context.evidence],
                "context_dropped":list(context.dropped_items),
                "protected_passage_ids":state.get("protected_passage_ids",[]),
                "retained_protected_ids":[e.passage_id for e in context.evidence if e.passage_id in state.get("protected_passage_ids",[])],
                "context_bytes":context.estimated_tokens})
        return {"context":context,"evidence_rounds":rounds,"trace":event("context",t)}

    async def grade(self,state: AgentState):
        t=perf_counter()
        decision,result=await grade_evidence(state["query"],state["context"],self.llm,
                                              self.settings.rag_prompt_budget_bytes)
        attempts=state["grader_attempts"]
        return {"grade":decision,"grader_model":result.model if result else state["grader_model"],
                "grader_usage":accumulate_usage(state["grader_usage"],attempts,result),
                "grader_attempts":attempts+(result.attempts if result else 0),
                "grade_history":[{"round":state["retry_count"],"decision":decision.model_dump(mode="json"),
                                  "evidence_mapping":[{"evidence_id":e.evidence_id,"passage_id":e.passage_id}
                                                      for e in state["context"].evidence]}],
                "trace":event("grade",t,decision.verdict)}

    async def generate(self,state: AgentState):
        t=perf_counter()
        prompt=self.prompt_builder.build(state["query"],state["context"])
        answer,result=await self.llm.chat_json(list(prompt.messages),RAGAnswer,
                                               max_message_bytes=prompt.budget)
        answer=RAGAnswer.model_validate(answer.model_dump() if isinstance(answer,RAGAnswer) else answer,strict=True)
        return {"answer":answer,"model":result.model,"usage":result.usage,
                "attempts":result.attempts,"prompt_bytes":prompt.message_bytes,
                "trace":event("generate",t)}

    async def validate(self,state: AgentState):
        t=perf_counter()
        answer=state["answer"]
        first_error=None
        repair_attempts=0
        repair_usage=None
        repair_status="not_needed"
        try:
            cited,report=self.validator.validate(answer,state["context"].evidence)
        except RAGCitationError as exc:
            if exc.code not in {"INVALID_CITATION_FORMAT","REFUSAL_WITH_CITATIONS",
                               "UNKNOWN_EVIDENCE_ID","INLINE_CITATION_MISMATCH"}:
                raise
            first_error=exc.code
            # Regenerate from original evidence, never trust or publish the invalid answer.
            prompt=self.prompt_builder.build(state["query"],state["context"])
            messages=[*prompt.messages,ChatMessage(role="user",content=
                "Previous answer violated the citation contract ("+first_error+
                "). Generate a new complete answer from the original evidence. "
                "If insufficient, return a refusal without any citation markers.")]
            repair_status="budget_skipped"
            if message_bytes(prepare_json_messages(messages,RAGAnswer))+prompt.retry_reserve_bytes<=prompt.budget:
                repair_status="failed"
                repair_attempts=1
                try:
                    answer,result=await self.llm.chat_json(messages,RAGAnswer,max_message_bytes=prompt.budget)
                    repair_attempts=result.attempts
                    repair_usage=result.usage
                    answer=RAGAnswer.model_validate(answer.model_dump(),strict=True)
                    cited,report=self.validator.validate(answer,state["context"].evidence)
                    repair_status="passed"
                except RAGCitationError as repair_error:
                    if repair_error.code=="INVALID_EVIDENCE_MAPPING":
                        raise
                except LLMRequestError:
                    # With resilience enabled, an outage is a retryable service
                    # failure, not an answer about evidence sufficiency.
                    if self.settings.llm_resilience_enabled:
                        raise
                    repair_status="upstream_failed"
                except LLMResponseError:
                    repair_status="upstream_failed"
            if repair_status!="passed":
                answer=RAGAnswer(answer="当前证据无法形成符合引用要求的回答。 / A valid cited answer could not be generated.",
                                 citations=[],insufficient_evidence=True)
                cited,report=self.validator.validate(answer,state["context"].evidence)
        reason=("citation_repair_failed" if first_error and repair_status!="passed" else
                "model_insufficient_evidence" if answer.insufficient_evidence else None)
        judge=None
        if self.settings.rag_semantic_validation and not answer.insufficient_evidence:
            report,judge=await self.validator.judge(state["query"],answer,cited,report)
            if report.semantic_status!="supported":
                answer=RAGAnswer(answer="当前证据未能充分支持回答。 / The answer could not be verified against the evidence.",
                                 citations=[],insufficient_evidence=True)
                cited=()
                reason="semantic_"+report.semantic_status
        return {"answer":answer,"cited_evidence":cited,"citation_report":report,
                "citation_first_pass_valid":first_error is None,"citation_error_code":first_error,
                "citation_repair_status":repair_status,"citation_repair_attempts":repair_attempts,
                "citation_repair_usage":repair_usage,
                "refusal_reason":reason,"judge_model":judge.model if judge else None,
                "judge_usage":judge.usage if judge else None,"judge_attempts":judge.attempts if judge else 0,
                "trace":event("validate",t,"refused" if reason else "ok")}

    async def refuse(self,state: AgentState):
        t=perf_counter()
        grade=state.get("grade")
        reason=("no_evidence" if not state["context"].evidence else
                "grader_"+grade.verdict if grade is not None else "no_evidence")
        stop=state.get("retry_stop")
        if state["iterative_enabled"] and stop is None and state["retry_count"]>=state["max_retries"]:
            stop="max_retries"
        return {"retry_stop":stop,"answer":RAGAnswer(answer="当前检索证据不足，无法回答。 / The retrieved evidence is insufficient.",
                                   citations=[],insufficient_evidence=True),
                "cited_evidence":(),"citation_report":CitationReport("not_applicable","not_run",()),
                "refusal_reason":reason,"model":None,"usage":None,"attempts":0,
                "judge_model":None,"judge_usage":None,"judge_attempts":0,"prompt_bytes":0,
                "trace":event("refuse",t,"refused")}
