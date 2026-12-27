import asyncio
import hashlib
import json
import threading
from concurrent.futures import ThreadPoolExecutor

from fastapi.testclient import TestClient
from app.llm.exceptions import LLMRequestError
from scripts.evaluation.evaluate_hybrid import rrf, ranking_metrics
from scripts.evaluation.score_agent_review import aggregate
from test_agent_api import LLM, make, chat, HEAD


def test_equal_candidate_fusion():
    assert rrf([1,2,3],[4,2,5],3)==[2,1,4]
    assert len(rrf([1,2,3],[4,2,5],3))==3
    assert ranking_metrics([1,2],[2])["mrr_at_10"]==.5
    assert ranking_metrics([1,2],[2])["recall_candidates"]==1


def test_semantic_metrics_do_not_turn_missing_reviews_into_failures():
    m={"run_id":"r","groups":{"B1":{}}}
    row=dict(group="B1",case={"case_id":"a"},repeat=0,status="ok",
             result={"answer":{"insufficient_evidence":False},"cited_evidence":[1]})
    rid=hashlib.sha256(json.dumps(["r","B1","a",0]).encode()).hexdigest()[:24]
    assert aggregate(m,[row],{})["B1"]["task_success"]["mean"] is None
    v=aggregate(m,[row],{rid:{"answer_correct":True,"citation_precision":.5}})["B1"]
    assert v["task_success"]["mean"]==1
    assert v["citation_precision"]["mean"]==.5
    assert v["citation_recall"]["reviewed"]==0


class GatedLLM(LLM):
    def __init__(self, target):
        super().__init__()
        self.target=target
        self.admitted=0
        self.peak=0
        self.active=0
        self.ready=threading.Event()
        self.release=threading.Event()

    async def chat_json(self,*args,**kwargs):
        self.admitted+=1
        self.active+=1
        self.peak=max(self.peak,self.active)
        if self.admitted==self.target:
            self.ready.set()
        try:
            if not await asyncio.to_thread(self.release.wait,10):
                raise RuntimeError("test gate timed out")
            return await super().chat_json(*args,**kwargs)
        finally:
            self.active-=1


def test_eight_concurrent_requests_four_slots_and_recovery():
    llm=GatedLLM(4)
    app,search,_=make(llm,agent_max_concurrent_requests=4)
    with TestClient(app) as client, ThreadPoolExecutor(max_workers=8) as pool:
        running=[pool.submit(chat,client,thread=f"admitted-{i}") for i in range(4)]
        try:
            assert llm.ready.wait(10)
            overflow=[pool.submit(chat,client,thread=f"overflow-{i}") for i in range(4)]
            rejected=[f.result(timeout=5) for f in overflow]
            assert [r.status_code for r in rejected]==[429]*4
            assert all(r.json()["code"]=="AGENT_BUSY" for r in rejected)
            assert llm.peak==4
        finally:
            llm.release.set()
        assert [f.result(timeout=10).status_code for f in running]==[200]*4
        assert chat(client,thread="after").status_code==200
        assert len(search.calls)==5
        assert len(client.get("/agent/threads/after/history",headers=HEAD).json()["history"])==1


def test_upstream_failure_releases_slot_for_next_thread():
    llm=LLM(error=LLMRequestError(500))
    app,_,_=make(llm,agent_max_concurrent_requests=1)
    with TestClient(app) as client:
        failed=chat(client,thread="failed")
        assert failed.status_code==502
        llm.error=None
        assert chat(client,thread="new").status_code==200


def test_hybrid_replay_on_tiny_fts_fixture():
    import sqlite3
    import httpx
    from types import SimpleNamespace
    from app.config import Settings
    from app.rag.context import ContextBuilder
    from scripts.evaluation.evaluate_hybrid import evaluate_case
    from scripts.evaluation.evaluate_rag import Case

    docs={i:f"Unrelated example number {i}." for i in range(1,11)}
    docs[11]="Jamaica official language is English."
    conn=sqlite3.connect(":memory:")
    conn.execute("CREATE VIRTUAL TABLE passages USING fts5(text,content='')")
    conn.executemany("INSERT INTO passages(rowid,text) VALUES (?,?)",
                     [(pid+1,body) for pid,body in docs.items()])
    query="Jamaica official language"
    def handler(req):
        body=json.loads(req.content)
        if req.url.path=="/retrieve":
            result=[dict(passage_id=pid,text=docs[pid],rank=i,retrieval_rank=i,
                         retrieval_score=1/i,rerank_score=None) for i,pid in enumerate(range(1,11),1)]
            return httpx.Response(200,json=dict(query=query,use_reranker=False,
                requested_retrieve_top_k=10,requested_result_top_k=10,candidate_count=10,
                results=result,timings_ms={"total":1}))
        ordered=sorted(enumerate(body["documents"],1),key=lambda pair:pair[1]["passage_id"]!=11)
        result=[dict(**doc,rank=i,original_rank=old,rerank_score=1/i) for i,(old,doc) in enumerate(ordered,1)]
        return httpx.Response(200,json=dict(query=query,candidate_count=len(ordered),results=result,elapsed_ms=1))
    store=SimpleNamespace(get_many=lambda ids,strict:[SimpleNamespace(passage_id=i,text=docs[i]) for i in ids])
    case=Case(case_id="fixture",query=query,gold_passage_ids=[11],expected_answerable=True,label_source="fixture")
    builders={p:ContextBuilder(Settings(_env_file=None,rag_context_strategy=p)) for p in ("prefix","query_window")}
    try:
        with httpx.Client(base_url="http://localhost",transport=httpx.MockTransport(handler)) as client:
            row=evaluate_case(client,conn,store,case,10,builders)
        assert row["rankings"]["dense"]["recall_candidates"]==0
        assert row["rankings"]["hybrid_rerank"]["mrr_at_10"]==1
        assert row["contexts"]["hybrid_rerank_prefix"]["gold_pid_recall"]==1
    finally:
        conn.close()
