import asyncio
import json
import pytest
from app.agent.graph import AgentEngine
from app.agent.grader import GradeDecision, grade_evidence
from app.agent.router import RouteDecision
from app.config import Settings
from app.llm.schemas import ChatResult, TokenUsage
from app.rag.context import ContextBuilder
from app.rag.prompts import PromptBudgetError
from app.rag.schemas import RAGAnswer
from app.schemas import SearchResponse


class Search:
    def __init__(self,empty=False):
        self.empty=empty
        self.calls=[]
    def search(self,query,*,retrieve_top_k,rerank_top_k,use_reranker):
        self.calls.append(query)
        hits=[] if self.empty else [dict(passage_id=42,text="Machine learning learns patterns from data.",
            retrieval_score=.5,rerank_score=2. if use_reranker else None,rank=1,retrieval_rank=1)]
        return SearchResponse(query=query,requested_retrieve_top_k=retrieve_top_k,
            requested_result_top_k=rerank_top_k,use_reranker=use_reranker,
            candidate_count=len(hits),results=hits,timings_ms={"total":1.})


class LLM:
    def __init__(self,decision=None,route="direct",error=None):
        self.decision=decision or {"verdict":"sufficient","relevant_evidence_ids":[1],"missing_information":[]}
        self.route=route
        self.error=error
        self.calls=[]
        self.grade_input=None
    async def chat_json(self,messages,schema,*,max_message_bytes=None):
        self.calls.append(schema)
        if schema is GradeDecision:
            self.grade_input=json.loads(messages[-1].content)
            if self.error:
                raise self.error
            parsed=schema.model_validate(self.decision)
        elif schema is RouteDecision:
            parsed=schema(route=self.route)
        else:
            parsed=RAGAnswer(answer="ML learns patterns [1].",citations=[1],insufficient_evidence=False)
        return parsed,ChatResult(content=parsed.model_dump_json(),model="fake",elapsed_ms=1.,
            attempts=1,finish_reason="stop",usage=TokenUsage(prompt_tokens=10,completion_tokens=5,total_tokens=15))


def run(llm=None,empty=False,grade=True,auto=False,query="什么是机器学习？",**kwargs):
    s=Search(empty)
    l=llm or LLM()
    settings=Settings(_env_file=None,agent_router_enabled=False,agent_rewrite_enabled=False,
                      rag_semantic_validation=False,**kwargs)
    a=AgentEngine(settings,s,l)
    return asyncio.run(a.answer(query,grade=grade,auto_route=auto)),s,l


def test_sufficient():
    r,s,l=run()
    assert l.calls==[GradeDecision,RAGAnswer]
    assert l.grade_input=={"question":"什么是机器学习？","evidence":[{"evidence_id":1,"text":"Machine learning learns patterns from data."}]}
    assert r["evidence_grade"]["verdict"]=="sufficient"
    assert r["grader_usage"]["total_tokens"]==15 and r["usage"]["total_tokens"]==15
    assert r["grader_attempts"]==1 and r["retry_count"]==0
    assert [t["node"] for t in r["trace"]]==["retrieve","context","grade","generate","validate"]


@pytest.mark.parametrize("verdict",["insufficient","uncertain"])
def test_refuse(verdict):
    r,s,l=run(LLM({"verdict":verdict,"relevant_evidence_ids":[1],
                   "missing_information":["Need a definition of training data."]}))
    assert l.calls==[GradeDecision]
    assert r["answer"]["insufficient_evidence"] and not r["cited_evidence"]
    assert r["refusal_reason"]=="grader_"+verdict
    assert r["attempts"]==r["judge_attempts"]==0 and r["retry_count"]==0
    assert r["trace"][-1]["node"]=="refuse"


def test_empty():
    r,s,l=run(empty=True)
    assert not l.calls
    assert r["refusal_reason"]=="no_evidence"
    assert r["evidence_grade"]["verdict"]=="insufficient"
    assert r["grader_attempts"]==0 and r["grader_usage"] is None


def test_disabled():
    r,s,l=run(grade=False)
    assert l.calls==[RAGAnswer]
    assert r["evidence_grade"] is None and r["grader_attempts"]==0


def test_settings_default():
    r,s,l=run(grade=None,agent_grader_enabled=True)
    assert l.calls==[GradeDecision,RAGAnswer]


@pytest.mark.parametrize("route,query",[("direct","Hello"),("unsupported","Send email")])
def test_skip_nonsearch(route,query):
    r,s,l=run(LLM(route=route),auto=True,query=query)
    assert l.calls==[RouteDecision] and not s.calls
    assert r["evidence_grade"] is None


@pytest.mark.parametrize("data",[
    {"verdict":"yes","relevant_evidence_ids":[1],"missing_information":[]},
    {"verdict":"sufficient","relevant_evidence_ids":[],"missing_information":[]},
    {"verdict":"sufficient","relevant_evidence_ids":[1],"missing_information":["gap"]},
    {"verdict":"insufficient","relevant_evidence_ids":[],"missing_information":[]},
    {"verdict":"uncertain","relevant_evidence_ids":[1],"missing_information":[" "]},
    {"verdict":"sufficient","relevant_evidence_ids":[1,1],"missing_information":[]},
    {"verdict":"sufficient","relevant_evidence_ids":[True],"missing_information":[]},
    {"verdict":"insufficient","relevant_evidence_ids":[],"missing_information":["gap"," GAP "]},
])
def test_invalid_schema(data):
    with pytest.raises(ValueError):
        GradeDecision.model_validate(data)


def test_unknown_id():
    with pytest.raises(ValueError,match="unknown evidence ID"):
        run(LLM({"verdict":"sufficient","relevant_evidence_ids":[9],"missing_information":[]}))


def test_budget():
    s=Settings(_env_file=None)
    context=ContextBuilder(s).build(Search().search("Q",retrieve_top_k=100,rerank_top_k=10,use_reranker=True).results)
    l=LLM()
    with pytest.raises(PromptBudgetError):
        asyncio.run(grade_evidence("Q",context,l,100))
    assert not l.calls


def test_upstream_error():
    with pytest.raises(RuntimeError,match="upstream"):
        run(LLM(error=RuntimeError("upstream")))


def test_invalid_flag():
    with pytest.raises(ValueError,match="grade must be"):
        run(grade=1)
