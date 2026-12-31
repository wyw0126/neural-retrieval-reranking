"""Compile the bounded Agentic RAG workflow."""
from dataclasses import asdict
from time import perf_counter

from langgraph.graph import StateGraph, START, END

from app.agent.state import AgentState
from app.agent.progress import instrument
from app.agent.nodes.base import AgentNodes
from app.config import Settings
from app.rag.chain import SearchBackend, GenerationBackend
from app.schemas import SearchRequest


def entry_route(state: AgentState):
    return "route" if state["auto_route"] else retrieval_entry(state)


def retrieval_entry(state: AgentState):
    return "rewrite" if state["rewrite_enabled"] else "retrieve"


def after_route(state: AgentState):
    return state["route"] if state["route"] in ("direct","unsupported") else retrieval_entry(state)


def after_context(state: AgentState):
    if state["grader_enabled"]:
        return "grade"
    return "generate" if state["context"].evidence else "refuse"


def after_grade(state: AgentState):
    if state["grade"].verdict=="sufficient":
        return "generate"
    if state["iterative_enabled"] and state["retry_count"]<state["max_retries"]:
        return "retry"
    return "refuse"


def after_retry(state: AgentState):
    return "retrieve" if state["pending_queries"] else "refuse"


class AgentEngine:
    def __init__(self,settings: Settings,retrieval: SearchBackend,llm: GenerationBackend, *, private_corpus=False):
        self.settings=settings
        nodes=AgentNodes(settings,retrieval,llm,private_corpus=private_corpus)
        builder=StateGraph(AgentState)
        for name in ("route","direct","unsupported","rewrite","retrieve","context","grade","retry","generate","validate","refuse"):
            builder.add_node(name,instrument(name,getattr(nodes,name)))
        builder.add_conditional_edges(START,entry_route,{"route":"route","retrieve":"retrieve","rewrite":"rewrite"})
        builder.add_conditional_edges("route",after_route,{"retrieve":"retrieve","rewrite":"rewrite","direct":"direct","unsupported":"unsupported"}
        )
        builder.add_edge("rewrite","retrieve")
        builder.add_edge("direct",END)
        builder.add_edge("unsupported",END)
        builder.add_edge("retrieve","context")
        builder.add_conditional_edges("context",after_context,{"grade":"grade","generate":"generate","refuse":"refuse"})
        builder.add_conditional_edges("grade",after_grade,{"generate":"generate","retry":"retry","refuse":"refuse"})
        builder.add_conditional_edges("retry",after_retry,{"retrieve":"retrieve","refuse":"refuse"})
        builder.add_edge("generate","validate")
        builder.add_edge("validate",END)
        builder.add_edge("refuse",END)
        self.graph=builder.compile()

    async def answer(self,query: str,*,retrieve_top_k: int | None=None,
                     rerank_top_k: int | None=None,use_reranker: bool=True,auto_route: bool | None=None,rewrite: bool | None=None,grade: bool | None=None,iterative: bool | None=None,max_retries: int | None=None,query_strategy: str | None=None,evidence_retention: bool=False):
        body=SearchRequest(query=query,retrieve_top_k=retrieve_top_k,
                           rerank_top_k=rerank_top_k,use_reranker=use_reranker)
        k=self.settings.retrieve_top_k if body.retrieve_top_k is None else body.retrieve_top_k
        n=min(self.settings.rerank_top_k,k) if body.rerank_top_k is None else body.rerank_top_k
        if n>k:
            raise ValueError("rerank_top_k must not exceed retrieve_top_k")
        auto=self.settings.agent_router_enabled if auto_route is None else auto_route
        if type(auto) is not bool:
            raise ValueError("auto_route must be a boolean")
        rewrite_enabled=self.settings.agent_rewrite_enabled if rewrite is None else rewrite
        if type(rewrite_enabled) is not bool:
            raise ValueError("rewrite must be a boolean")
        strategy=query_strategy if query_strategy is not None else ("adaptive" if rewrite_enabled else "original")
        if strategy not in ("original","adaptive","single_rewrite","multi_query"):
            raise ValueError("Invalid query strategy")
        if query_strategy is not None:
            if rewrite is not None and rewrite != (strategy!="original"):
                raise ValueError("Conflicting rewrite and query strategy")
            rewrite_enabled=strategy!="original"
        grader_enabled=self.settings.agent_grader_enabled if grade is None else grade
        if type(grader_enabled) is not bool:
            raise ValueError("grade must be a boolean")
        iterative_enabled=self.settings.agent_iterative_enabled if iterative is None else iterative
        limit=self.settings.agent_max_retries if max_retries is None else max_retries
        if type(iterative_enabled) is not bool:
            raise ValueError("iterative must be a boolean")
        if type(limit) is not int or not 0<=limit<=2:
            raise ValueError("max_retries must be an integer between 0 and 2")
        if iterative_enabled and not grader_enabled:
            raise ValueError("Iterative retrieval requires evidence grading")
        if type(evidence_retention) is not bool or (evidence_retention and not iterative_enabled):
            raise ValueError("Evidence retention requires iterative retrieval")
        initial: AgentState={"query":body.query,"search_query":body.query,"retrieve_top_k":k,
            "rerank_top_k":n,"use_reranker":body.use_reranker,"retry_count":0,"trace":[],"tool_calls":[],"auto_route":auto,
            "route":"reranked_search" if body.use_reranker else "dense_search",
            "route_source":"fixed","router_model":None,"router_usage":None,"router_attempts":0,
            "query_strategy":strategy,"rewrite_enabled":rewrite_enabled,"search_queries":[body.query],
            "rewrite_model":None,"rewrite_usage":None,"rewrite_attempts":0,
            "grader_enabled":grader_enabled,"grade":None,"grader_model":None,"grader_usage":None,"grader_attempts":0,
            "iterative_enabled":iterative_enabled,"max_retries":limit,"evidence_retention":evidence_retention,
            "pending_queries":[body.query],"retry_stop":None,"retry_model":None,
            "retry_usage":None,"retry_attempts":0,"grade_history":[],"evidence_rounds":[]}
        started=perf_counter()
        final=await self.graph.ainvoke(initial,config={"recursion_limit":32})
        # Publish only final validated output and bounded operational trace.
        # Intermediate generation is not exposed through a public stream.
        routing={"route":final["route"],"route_source":final["route_source"],
                 "router_model":final["router_model"],"router_attempts":final["router_attempts"],
                 "router_usage":final["router_usage"].model_dump(mode="json") if final["router_usage"] else None}
        routing.update(evidence_retention=evidence_retention,query_strategy=strategy,search_queries=final["search_queries"],rewrite_model=final["rewrite_model"],
                       rewrite_attempts=final["rewrite_attempts"],
                       rewrite_usage=final["rewrite_usage"].model_dump(mode="json") if final["rewrite_usage"] else None)
        routing.update(evidence_grade=final["grade"].model_dump(mode="json") if final["grade"] is not None else None,
                       grader_model=final["grader_model"],grader_attempts=final["grader_attempts"],
                       grader_usage=final["grader_usage"].model_dump(mode="json") if final["grader_usage"] else None)
        routing.update(retry_stop=final["retry_stop"],retry_model=final["retry_model"],
                       retry_attempts=final["retry_attempts"],max_retries=limit,
                       retry_usage=final["retry_usage"].model_dump(mode="json") if final["retry_usage"] else None,
                       grade_history=final["grade_history"], evidence_rounds=final["evidence_rounds"])
        routing.update(citation_first_pass_valid=final.get("citation_first_pass_valid"),
                       citation_error_code=final.get("citation_error_code"),
                       citation_repair_status=final.get("citation_repair_status","not_run"),
                       citation_repair_attempts=final.get("citation_repair_attempts",0),
                       citation_repair_usage=final["citation_repair_usage"].model_dump(mode="json") if final.get("citation_repair_usage") else None)
        if final["route"] in ("direct","unsupported"):
            direct=final["route"]=="direct"
            # Direct social replies are explicitly non-grounded, not RAGAnswer objects.
            answer={"answer":final["direct_text"],"citations":[],"insufficient_evidence":False} if direct else final["answer"].model_dump(mode="json")
            return {"query":final["query"],"search_query":final["search_query"],
                    "answer":answer,"answer_mode":"social" if direct else "refusal",
                    "evidence":[],"cited_evidence":[],"citation_report":{"structural_status":"not_applicable","semantic_status":"not_run","inline_ids":[],"reason":None},
                    "refusal_reason":final.get("refusal_reason"),"retry_count":0,
                    "candidate_count":0,"retrieved_count":0,"dropped":{},"context_budget_units":0,
                    "context_count_method":None,"prompt_bytes":0,"model":None,"usage":None,"attempts":0,
                    "judge_model":None,"judge_usage":None,"judge_attempts":0,"trace":final["trace"],
                    "tool_calls":[],"retrieval_runs":[],"fusion_scores":{},"retrieval_timings_ms":{},"total_ms":(perf_counter()-started)*1000,**routing}
        context=final["context"]
        runs=final["search_runs"]
        timings={}
        for run in runs:
            for key,value in run.timings_ms.items():
                timings[key]=timings.get(key,0.0)+value
        return {**routing,"answer_mode":"grounded_rag","query":final["query"],"search_query":final["search_query"],
                "answer":final["answer"].model_dump(mode="json"),
                "evidence":[asdict(e) for e in context.evidence],
                "cited_evidence":[asdict(e) for e in final["cited_evidence"]],
                "citation_report":asdict(final["citation_report"]),
                "refusal_reason":final["refusal_reason"],"retry_count":final["retry_count"],
                "candidate_count":sum(run.candidate_count for run in runs),"retrieved_count":context.input_count,
                "dropped":context.dropped,"context_budget_units":context.estimated_tokens,
                "context_count_method":context.count_method,
                "prompt_bytes":final["prompt_bytes"],"model":final["model"],
                "usage":final["usage"].model_dump(mode="json") if final["usage"] else None,
                "attempts":final["attempts"],"judge_model":final["judge_model"],
                "judge_usage":final["judge_usage"].model_dump(mode="json") if final["judge_usage"] else None,
                "judge_attempts":final["judge_attempts"],"trace":final["trace"],
                "tool_calls":final["tool_calls"],
                "retrieval_timings_ms":timings,
                "retrieval_runs":[{"query":r.query,"candidate_count":r.candidate_count,"result_count":len(r.results),"timings_ms":r.timings_ms, **({"dense_candidate_ids":r.dense_candidate_ids,"ranked_result_ids":[h.passage_id for h in r.results]} if self.settings.agent_evaluation_trace else {})} for r in runs],
                "fusion_scores":{str(k):v for k,v in final["fusion_scores"].items()},
                "total_ms":(perf_counter()-started)*1000}
