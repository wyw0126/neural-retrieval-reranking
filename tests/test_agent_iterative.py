import asyncio
import json
import pytest
from app.agent.graph import AgentEngine
from app.agent.grader import GradeDecision
from app.agent.iterative import RetryDecision, accumulate_usage
from app.config import Settings
from app.llm.schemas import ChatResult, TokenUsage
from app.rag.schemas import RAGAnswer
from app.schemas import SearchResponse


class Search:
    def __init__(self):
        self.calls=[]
    def search(self,query,*,retrieve_top_k,rerank_top_k,use_reranker):
        self.calls.append(query)
        pid=len(self.calls)
        return SearchResponse(query=query,requested_retrieve_top_k=retrieve_top_k,
            requested_result_top_k=rerank_top_k,use_reranker=use_reranker,candidate_count=1,
            results=[dict(passage_id=pid,text="Distinct passage about "+query,
                retrieval_score=.5,rerank_score=2. if use_reranker else None,rank=1,retrieval_rank=1)],
            timings_ms={"total":1.})


class LLM:
    def __init__(self,grades,retries):
        self.grades=iter(grades)
        self.retries=iter(retries)
        self.calls=[]
        self.inputs=[]
    async def chat_json(self,messages,schema,*,max_message_bytes=None):
        self.calls.append(schema)
        if schema is GradeDecision:
            verdict=next(self.grades)
            parsed=schema(verdict=verdict,relevant_evidence_ids=[1],
                          missing_information=[] if verdict=="sufficient" else ["Need more facts"])
        elif schema is RetryDecision:
            self.inputs.append(json.loads(messages[-1].content))
            parsed=schema(queries=next(self.retries))
        else:
            parsed=RAGAnswer(answer="Answer [1].",citations=[1],insufficient_evidence=False)
        return parsed,ChatResult(content=parsed.model_dump_json(),model="fake",elapsed_ms=1.,attempts=1,
            finish_reason="stop",usage=TokenUsage(prompt_tokens=10,completion_tokens=5,total_tokens=15))


def run(grades,retries,**kwargs):
    s,l=Search(),LLM(grades,retries)
    a=AgentEngine(Settings(_env_file=None,agent_router_enabled=False,agent_rewrite_enabled=False,
        agent_grader_enabled=True,agent_iterative_enabled=False,rag_semantic_validation=False),s,l)
    options={"iterative":True,"max_retries":2}
    options.update(kwargs)
    return asyncio.run(a.answer("Original question",**options)),s,l


def test_first_round_success():
    r,s,l=run(["sufficient"],[])
    assert r["retry_count"]==0 and len(s.calls)==1
    assert l.calls==[GradeDecision,RAGAnswer]


def test_recovery():
    r,s,l=run(["insufficient","sufficient"],[["new facts"]])
    assert s.calls==["Original question","new facts"]
    assert r["retry_count"]==1 and not r["answer"]["insufficient_evidence"]
    assert len(r["grade_history"])==2
    assert {e["passage_id"] for e in r["evidence"]}=={1,2}
    assert r["grader_usage"]["total_tokens"]==30 and r["grader_attempts"]==2
    assert r["retry_usage"]["total_tokens"]==15 and r["retry_attempts"]==1
    assert r["candidate_count"]==2 and r["retrieval_timings_ms"]["total"]==2
    assert l.inputs[0]["previous_queries"]==["Original question"]
    assert l.inputs[0]["missing_information"]==["Need more facts"]
    assert r["grade_history"][0]["evidence_mapping"]==[{"evidence_id":1,"passage_id":1}]


def test_limit():
    r,s,l=run(["insufficient","uncertain","insufficient"],[["facts A"],["facts B"]])
    assert r["retry_count"]==2 and len(s.calls)==3
    assert r["retry_stop"]=="max_retries" and r["answer"]["insufficient_evidence"]
    assert RAGAnswer not in l.calls and r["grader_attempts"]==3


@pytest.mark.parametrize("queries",[[],[" ORIGINAL  QUESTION "]])
def test_no_new_queries(queries):
    r,s,l=run(["insufficient"],[queries])
    assert len(s.calls)==1 and r["retry_count"]==0
    assert r["retry_stop"]=="no_new_queries" and r["retry_attempts"]==1


def test_dedup_new_queries():
    r,s,l=run(["uncertain","sufficient"],[["Original question","new facts"," NEW FACTS "]])
    assert s.calls==["Original question","new facts"]


def test_disabled():
    r,s,l=run(["insufficient"],[],iterative=False)
    assert r["retry_count"]==0 and r["retry_stop"] is None
    assert l.calls==[GradeDecision]


def test_zero_limit():
    r,s,l=run(["insufficient"],[],max_retries=0)
    assert r["retry_stop"]=="max_retries" and len(s.calls)==1


@pytest.mark.parametrize("kwargs",[{"grade":False},{"max_retries":3},{"max_retries":True},{"iterative":1}])
def test_invalid_options(kwargs):
    with pytest.raises(ValueError):
        run([],[],**kwargs)


def test_unknown_usage():
    from types import SimpleNamespace
    known=TokenUsage(prompt_tokens=1,completion_tokens=1,total_tokens=2)
    assert accumulate_usage(known,1,SimpleNamespace(usage=None)) is None
    assert accumulate_usage(None,1,SimpleNamespace(usage=known)) is None
    assert accumulate_usage(known,1,None)==known


def test_retention_preserves_previous_visible_text():
    from app.agent.fusion import retain_evidence, fuse_results
    from app.rag.context import ContextBuilder
    def response(query,k,n,rerank,ids):
        return SearchResponse(query=query,requested_retrieve_top_k=k,
            requested_result_top_k=n,use_reranker=rerank,candidate_count=len(ids),
            timings_ms={"total":1.},results=[
                dict(passage_id=pid,text=f"Distinct factual content {pid} "+str(pid)*40,
                     retrieval_score=.5,rerank_score=2.,rank=i,retrieval_rank=i)
                for i,pid in enumerate(ids,1)])
    settings=Settings(_env_file=None)
    initial=response("cost",10,2,True,[10,20])
    context=ContextBuilder(settings).build(initial.results)
    grade=GradeDecision(verdict="insufficient",relevant_evidence_ids=[1],missing_information=["environment"])
    runs=[initial,response("environment",10,2,True,[30,40]),
          response("impact",10,2,True,[30,40])]
    baseline,_=fuse_results(runs,2)
    assert [h.passage_id for h in baseline]==[30,40]
    hits,_,protected=retain_evidence(runs,2,context,grade,10,6000)
    assert protected==[10]
    assert [h.passage_id for h in hits]==[10,30]
    final=ContextBuilder(settings).build(hits)
    assert final.evidence[0].text==context.evidence[0].text
    assert final.estimated_tokens<=6000


def test_retention_graph():
    r,s,l=run(["insufficient","sufficient"],[["new facts"]],evidence_retention=True)
    assert r["evidence_retention"] is True
    assert {e["passage_id"] for e in r["evidence"]}=={1,2}


def test_retention_requires_iteration():
    with pytest.raises(ValueError):
        run([],[],iterative=False,evidence_retention=True)
