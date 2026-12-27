"""Opt-in paid Agent concurrency benchmark; unique fresh threads, no retries."""
import argparse
import json
import os
import sys
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter
from urllib.parse import urlsplit

import httpx

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from scripts.evaluation.evaluate_agent import GROUPS, run_one
from scripts.evaluation.evaluate_rag import load_cases
from scripts.evaluation.summarize_agent import metrics


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--group",choices=["B1","C1"],default="B1")
    p.add_argument("--concurrency",nargs="+",type=int,default=[1,4,8])
    p.add_argument("--count",type=int,default=8)
    p.add_argument("--base-url",default="http://127.0.0.1:8000")
    p.add_argument("--timeout",type=float,default=210)
    p.add_argument("--judge",choices=["on","off"],default="off")
    p.add_argument("--execute",action="store_true",help="Explicitly enable paid calls")
    a=p.parse_args()
    url=urlsplit(a.base_url)
    if (url.scheme not in ("http","https") or url.hostname not in ("localhost","127.0.0.1","::1")
            or url.username or url.password or a.timeout<=0 or not 1<=a.count<=100
            or any(not 1<=c<=32 for c in a.concurrency) or len(set(a.concurrency))!=len(a.concurrency)):
        p.error("Invalid local URL or bounded workload")
    cases,sha=load_cases(a.dataset)
    if a.count>len(cases):
        p.error("Not enough distinct cases")
    cases=cases[:a.count]
    manifest=dict(dataset_sha256=sha,case_ids=[c.case_id for c in cases],group=a.group,
        settings=GROUPS[a.group],concurrency=a.concurrency,expected_requests=a.count*len(a.concurrency))
    print(json.dumps(manifest,indent=2))
    if not a.execute:
        return
    key=os.environ.get("AGENT_API_KEY","")
    if not key:
        p.error("Set AGENT_API_KEY")
    headers={"Authorization":"Bearer "+key}
    judge=a.judge=="on"
    with httpx.Client(base_url=a.base_url,timeout=a.timeout,trust_env=False,headers=headers,
        limits=httpx.Limits(max_connections=max(a.concurrency),max_keepalive_connections=max(a.concurrency))) as client:
        h=client.get("/agent/health");h.raise_for_status()
        if not h.json()["ready"] or h.json()["semantic_validation"] is not judge:
            raise ValueError("Agent readiness or judge mismatch")
        manifest["health"]=h.json()
        m=client.get("/models");m.raise_for_status();manifest["models"]=m.json()
        a.output.mkdir(parents=True,exist_ok=False)
        (a.output/"manifest.json").write_text(json.dumps(manifest,indent=2))
        summaries={}
        for c in a.concurrency:
            run_id=uuid.uuid4().hex
            start=perf_counter()
            with ThreadPoolExecutor(max_workers=c) as pool:
                rows=list(pool.map(lambda case:run_one(client,case,a.group,0,100,10,run_id,judge),cases))
            seconds=perf_counter()-start
            with (a.output/f"c{c}.jsonl").open("x") as f:
                for row in rows:
                    f.write(json.dumps(row,allow_nan=False)+"\n")
            summary=metrics(rows)
            summary.update(wall_seconds=seconds,attempt_qps=len(rows)/seconds,
                           success_qps=summary["successes"]/seconds)
            summaries[str(c)]=summary
            (a.output/"summary.json").write_text(json.dumps(summaries,indent=2))
            print(json.dumps({"concurrency":c,**summary},indent=2))
            # 504 may leave background work. Do not contaminate the next group.
            if any(r.get("http_status") in (401,504) or "http_status" not in r for r in rows):
                raise RuntimeError("Authentication/timeout/transport failure: inspect and drain before next group")
        (a.output/"complete.json").write_text(json.dumps({"requests":manifest["expected_requests"]}))


if __name__=="__main__":
    main()
