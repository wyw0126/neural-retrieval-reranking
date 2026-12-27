"""Paired Agent ablations over HTTP; no local model initialization."""
import argparse
import hashlib
import json
import os
import random
import subprocess
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from urllib.parse import urlsplit

import httpx

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from app.api.agent import ChatResponse
from scripts.evaluation.evaluate_rag import load_cases

GROUPS={
    "A0":dict(use_reranker=False,auto_route=False,rewrite=False,grade=False,iterative=False,max_retries=0),
    "A1":dict(use_reranker=True,auto_route=False,rewrite=False,grade=False,iterative=False,max_retries=0),
    "A2":dict(use_reranker=True,auto_route=False,rewrite=True,grade=False,iterative=False,max_retries=0),
    "A3":dict(use_reranker=True,auto_route=False,rewrite=True,grade=True,iterative=False,max_retries=0),
    "A4":dict(use_reranker=True,auto_route=False,rewrite=True,grade=True,iterative=True,max_retries=2),
    "A5":dict(use_reranker=True,auto_route=True,rewrite=True,grade=True,iterative=True,max_retries=2),
}


# Explicit strategy controls; retain legacy A groups for regression tests.
GROUPS.update({
    "B0":{**GROUPS["A0"],"query_strategy":"original"},
    "B1":{**GROUPS["A1"],"query_strategy":"original"},
    "B2":{**GROUPS["A2"],"query_strategy":"single_rewrite"},
    "B3":{**GROUPS["A2"],"query_strategy":"multi_query"},
    "B4":{**GROUPS["A3"],"query_strategy":"multi_query"},
    "B5":{**GROUPS["A4"],"query_strategy":"multi_query"},
    "C0":{**GROUPS["A4"],"query_strategy":"multi_query","evidence_retention":False},
    "C1":{**GROUPS["A4"],"query_strategy":"multi_query","evidence_retention":True},
})


def plan(cases,groups,repeat,seed):
    rng=random.Random(seed)
    for rep in range(repeat):
        ordered=list(cases)
        rng.shuffle(ordered)
        for case in ordered:
            gs=list(groups)
            rng.shuffle(gs)
            for group in gs:
                yield case,group,rep


def run_one(client,case,group,rep,k,n,run_id,judge):
    thread=hashlib.sha256(json.dumps([run_id,case.case_id,group,rep]).encode()).hexdigest()
    payload=dict(query=case.query,thread_id=thread,retrieve_top_k=k,rerank_top_k=n,**GROUPS[group])
    row=dict(case=case.model_dump(),group=group,repeat=rep,thread_id=thread,status="error")
    start=perf_counter()
    try:
        response=client.post("/agent/chat",json=payload)
        row.update(http_status=response.status_code,request_id=response.headers.get("x-request-id"))
        if response.status_code!=200:
            try:
                error=response.json()
                row["error_code"]=error.get("code","HTTP_ERROR") if isinstance(error,dict) else "HTTP_ERROR"
            except ValueError:
                row["error_code"]="HTTP_ERROR"
        else:
            result=ChatResponse.model_validate(response.json())
            if result.thread_id!=thread or result.query!=case.query.strip() or result.memory.history_turns_used!=0:
                raise ValueError("Unexpected query/thread or contaminated history")
            if result.resolved_question!=case.query.strip():
                raise ValueError("Fresh thread unexpectedly resolved")
            if not GROUPS[group]["auto_route"] and result.route!=("reranked_search" if GROUPS[group]["use_reranker"] else "dense_search"):
                raise ValueError("Fixed route mismatch")
            if result.evidence_retention!=GROUPS[group].get("evidence_retention",False):
                raise ValueError("Evidence retention setting mismatch")
            strategy=GROUPS[group].get("query_strategy")
            if strategy is not None and result.query_strategy!=strategy:
                raise ValueError("Query strategy mismatch")
            if strategy=="single_rewrite" and len(result.search_queries)!=1:
                raise ValueError("Single rewrite returned multiple queries")
            if not GROUPS[group]["rewrite"] and result.rewrite_attempts:
                raise ValueError("Rewrite unexpectedly ran")
            if not GROUPS[group]["grade"] and result.grader_attempts:
                raise ValueError("Grader unexpectedly ran")
            if result.retry_count>GROUPS[group]["max_retries"]:
                raise ValueError("Retry limit exceeded")
            if not judge and result.judge_attempts:
                raise ValueError("Judge unexpectedly ran")
            if judge and result.answer_mode=="grounded_rag" and not result.answer.insufficient_evidence and result.citation_report.semantic_status!="supported":
                raise ValueError("Expected semantic validation")
            row.update(status="ok",result=result.model_dump(mode="json"))
    except (httpx.HTTPError,ValueError) as exc:
        row["error_code"]=type(exc).__name__
    row["client_ms"]=(perf_counter()-start)*1000
    return row


def run(client,cases,sha,out,groups,k,n,repeat,seed,judge,experiment_label):
    health=client.get("/agent/health")
    health.raise_for_status()
    h=health.json()
    if h.get("ready") is not True or h.get("semantic_validation") is not judge:
        raise ValueError("Agent readiness/Judge setting mismatch")
    models=client.get("/models")
    models.raise_for_status()
    run_id=uuid.uuid4().hex
    out=Path(out)
    out.mkdir(parents=True,exist_ok=False)
    manifest=dict(run_id=run_id,dataset_sha256=sha,case_ids=[c.case_id for c in cases],
        groups={g:GROUPS[g] for g in groups},retrieve_top_k=k,top_k=n,repeat=repeat,seed=seed,
        judge=judge,agent_health=h,evaluation_trace=h.get("evaluation_trace",False),memory_backend=h["memory_backend"],models=models.json(),experiment_label=experiment_label,
        client_git_commit=subprocess.run(["git","rev-parse","HEAD"],cwd=ROOT,capture_output=True,text=True,check=False).stdout.strip(),
        started_utc=datetime.now(timezone.utc).isoformat(),expected_requests=len(cases)*len(groups)*repeat)
    (out/"manifest.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8")
    with (out/"rows.jsonl").open("x",encoding="utf-8") as f:
        for case,group,rep in plan(cases,groups,repeat,seed):
            row=run_one(client,case,group,rep,k,n,run_id,judge)
            f.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+"\n")
            f.flush()
            print(group,case.case_id,row["status"],f'{row["client_ms"]:.1f} ms',flush=True)
            if row.get("http_status")==401:
                raise RuntimeError("Agent authentication failed; incomplete run retained")
    (out/"complete.json").write_text(json.dumps({"requests":manifest["expected_requests"]}),encoding="utf-8")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--groups",nargs="+",choices=list(GROUPS),default=["A0","A1","A2","A3","A4","A5"])
    p.add_argument("--judge",choices=["off","on"],default="off")
    p.add_argument("--experiment-label",required=True,help="Record server commit, LLM/settings/hardware in a non-secret label")
    p.add_argument("--base-url",default="http://127.0.0.1:8000")
    p.add_argument("--retrieve-top-k",type=int,default=100)
    p.add_argument("--top-k",type=int,default=10)
    p.add_argument("--repeat",type=int,default=1)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--timeout",type=float,default=210)
    p.add_argument("--dry-run",action="store_true",help="Validate data and print plan; no HTTP requests")
    a=p.parse_args()
    if not 1<=a.top_k<=a.retrieve_top_k<=200 or a.repeat<1 or a.timeout<=0 or len(set(a.groups))!=len(a.groups):
        p.error("Invalid top-k/repeat/timeout/groups")
    cases,sha=load_cases(a.dataset)
    if a.dry_run:
        print(json.dumps(dict(dataset_sha256=sha,cases=len(cases),groups={g:GROUPS[g] for g in a.groups},
            requests=len(cases)*len(a.groups)*a.repeat),indent=2))
        return
    url=urlsplit(a.base_url)
    if url.hostname not in ("127.0.0.1","localhost","::1") or url.scheme not in ("http","https") or url.username or url.password:
        p.error("Use a local service or SSH tunnel")
    key=os.environ.get("AGENT_API_KEY","")
    if not key:
        p.error("Set AGENT_API_KEY in environment")
    with httpx.Client(base_url=a.base_url,timeout=a.timeout,trust_env=False,headers={"Authorization":"Bearer "+key},follow_redirects=False) as client:
        run(client,cases,sha,a.output,a.groups,a.retrieve_top_k,a.top_k,a.repeat,a.seed,a.judge=="on",a.experiment_label)


if __name__=="__main__":
    main()
