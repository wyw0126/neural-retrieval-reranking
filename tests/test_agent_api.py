import asyncio
import json
import pytest
from fastapi.testclient import TestClient
from app.config import Settings
from app.main import create_app
from app.schemas import SearchResponse
from app.llm.schemas import ChatResult,TokenUsage
from app.llm.exceptions import LLMRequestError
from app.agent.memory import ResolvedQuestion
from app.agent.router import RouteDecision
from app.rag.schemas import RAGAnswer

KEY="a"*48
HEAD={"Authorization":"Bearer "+KEY}


class Search:
    def __init__(self):
        self.calls=[]
    def search(self,query,*,retrieve_top_k,rerank_top_k,use_reranker):
        self.calls.append(query)
        return SearchResponse(query=query,requested_retrieve_top_k=retrieve_top_k,
            requested_result_top_k=rerank_top_k,use_reranker=use_reranker,candidate_count=1,
            results=[dict(passage_id=42,text="ML learns patterns from data.",retrieval_score=.5,
            rerank_score=2. if use_reranker else None,rank=1,retrieval_rank=1)],timings_ms={"total":1.})


class LLM:
    def __init__(self,delay=0,error=None):
        self.delay=delay
        self.error=error
        self.entered=self.closed=0
    async def __aenter__(self):
        self.entered+=1
        return self
    async def __aexit__(self,*exc):
        self.closed+=1
    async def chat_json(self,messages,schema,*,max_message_bytes=None):
        if self.delay:
            await asyncio.sleep(self.delay)
        if self.error:
            raise self.error
        if schema is ResolvedQuestion:
            payload=json.loads(messages[-1].content)
            parsed=schema(question=payload["question"]+" about "+payload["history"][-1]["question"])
        elif schema is RouteDecision:
            parsed=schema(route="direct")
        else:
            parsed=RAGAnswer(answer="ML learns patterns [1].",citations=[1],insufficient_evidence=False)
        return parsed,ChatResult(content=parsed.model_dump_json(),model="fake",elapsed_ms=1.,attempts=1,
            usage=TokenUsage(prompt_tokens=10,completion_tokens=5,total_tokens=15))


def make(llm=None,**kwargs):
    options=dict(agent_enabled=True,agent_api_key=KEY,agent_memory_backend="memory",
        agent_router_enabled=False,agent_rewrite_enabled=False,agent_grader_enabled=False,
        agent_iterative_enabled=False,rag_enabled=False,rag_semantic_validation=False)
    options.update(kwargs)
    s,l=Search(),llm or LLM()
    return create_app(Settings(_env_file=None,**options),engine_factory=lambda _:s,llm_factory=lambda _:l),s,l


def chat(client,thread="a",query="ML",**options):
    return client.post("/agent/chat",headers=HEAD,json={"thread_id":thread,"query":query,**options})


def test_lifecycle_and_followup():
    app,s,l=make(rag_enabled=True)
    with TestClient(app) as c:
        assert l.entered==1
        assert app.state.conversation.agent.settings is app.state.settings
        assert app.state.rag_engine.retrieval is s
        assert c.get("/agent/health",headers=HEAD).status_code==200
        first=chat(c)
        assert first.status_code==200,first.text
        second=chat(c,query="How does it work?")
        assert second.status_code==200,second.text
        data=second.json()
        assert data["resolved_question"]=="How does it work? about ML"
        assert data["thread_id"]=="a" and data["memory"]["history_turns_used"]==1
        assert data["cited_evidence"][0]["passage_id"]==42
        assert len(c.get("/agent/threads/a/history",headers=HEAD).json()["history"])==2
        assert chat(c,thread="b").json()["memory"]["history_turns_used"]==0
        assert c.get("/agent/threads/unknown/history",headers=HEAD).json()["history"]==[]
    assert l.closed==1 and app.state.conversation is None


@pytest.mark.parametrize("headers",[{},{"Authorization":"Bearer wrong"},{"Authorization":"Basic abc"}])
def test_auth(headers):
    app,s,l=make()
    with TestClient(app) as c:
        assert c.post("/agent/chat",headers=headers,json={"thread_id":"a","query":"ML"}).status_code==401
        assert c.get("/agent/threads/a/history",headers=headers).status_code==401
    assert not s.calls


def test_disabled():
    app,s,l=make(agent_enabled=False)
    with TestClient(app) as c:
        assert c.get("/health").status_code==200
        assert c.get("/agent/health",headers=HEAD).status_code==503
    assert l.entered==0


@pytest.mark.parametrize("options",[{"thread_id":"bad/id"},{"query":" "},{"max_retries":3},
    {"iterative":True,"grade":False},{"retrieve_top_k":2,"rerank_top_k":3},{"rewrite":"true"},{"extra":1}])
def test_validation(options):
    app,s,l=make()
    with TestClient(app) as c:
        data={"thread_id":"a","query":"ML",**options}
        r=c.post("/agent/chat",headers=HEAD,json=data)
        assert r.status_code==422,r.text
        assert r.json()["request_id"]==r.headers["x-request-id"]
    assert not s.calls


def test_social():
    app,s,l=make()
    with TestClient(app) as c:
        r=chat(c,query="Hello",auto_route=True)
        assert r.status_code==200,r.text
        assert r.json()["answer_mode"]=="social"
    assert not s.calls


def test_timeout_drains():
    app,s,l=make(LLM(delay=.25),agent_request_timeout=.01,agent_max_concurrent_requests=1)
    with TestClient(app) as c:
        assert chat(c).status_code==504
        assert chat(c,thread="b").status_code==429
    assert l.closed==1 and not app.state.agent_tasks


def test_upstream():
    app,s,l=make(LLM(error=LLMRequestError(429)))
    with TestClient(app) as c:
        r=chat(c)
        assert r.status_code==503 and r.json()["code"]=="LLM_UNAVAILABLE"


def test_openapi():
    app,_,_=make()
    op=app.openapi()["paths"]["/agent/chat"]["post"]
    assert op["responses"]["200"]["content"]["application/json"]["schema"]["$ref"].endswith("/ChatResponse")
    assert op["security"]
