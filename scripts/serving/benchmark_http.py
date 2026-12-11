"""Bounded closed-loop HTTP retrieval benchmark; dry plan by default."""
import argparse
import asyncio
import hashlib
import json
import math
import random
import sys
from collections import Counter
from pathlib import Path
from time import perf_counter
from urllib.parse import urlsplit

import httpx

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from app.schemas import QueryText, SearchResponse, HealthResponse, ModelInfoResponse
from pydantic import TypeAdapter
from app.retrieval.timing import DETAIL_KEYS
from scripts.serving.smoke_search import validate_response, percentile

COARSE = ("queue", "retrieval", "document_lookup", "reranking", "result_assembly", "total")
REQUIRED = set(COARSE) | set(DETAIL_KEYS)


def workload(path, count, seed):
    adapter = TypeAdapter(QueryText)
    queries = []
    ids = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        qid, text = line.split("\t", 1)
        qid = int(qid)
        if qid < 0 or qid in ids:
            raise ValueError("Invalid/duplicate query ID")
        ids.add(qid)
        queries.append((qid, adapter.validate_python(text, strict=True)))
    if not queries or not 1 <= count <= len(queries):
        raise ValueError("Need enough distinct query IDs; no replacement sampling")
    return random.Random(seed).sample(queries, count)


def distribution(values):
    if not values:
        return None
    return {"count":len(values), "mean":sum(values)/len(values),
            **{f"p{p}":percentile(values,p) for p in (50,95,99)}}


def summarize(rows, seconds):
    if seconds <= 0 or not rows:
        raise ValueError("Empty or invalid measurement")
    ok = [r for r in rows if r["status"] == "ok"]
    return {"requests":len(rows), "successes":len(ok), "wall_seconds":seconds,
            "attempt_qps":len(rows)/seconds, "success_qps":len(ok)/seconds,
            "success_rate":len(ok)/len(rows),
            "timeout_rate":sum(r.get("error")=="timeout" for r in rows)/len(rows),
            "errors":dict(Counter(r["error"] for r in rows if r["status"]!="ok")),
            "http_status":dict(Counter(str(r.get("http_status")) for r in rows)),
            "latency_all_ms":distribution([r["client_ms"] for r in rows]),
            "latency_success_ms":distribution([r["client_ms"] for r in ok]),
            "phases_success_ms":{k:distribution([r["timings_ms"][k] for r in ok])
                                  for k in sorted(REQUIRED | {"http_server"})}}


async def request(client, item, k, n, rerank, timeout):
    qid, query = item
    row = {"qid":qid, "status":"error"}
    started = perf_counter()
    try:
        response = await asyncio.wait_for(client.post("/search", json={
            "query":query, "retrieve_top_k":k, "rerank_top_k":n,
            "use_reranker":rerank}), timeout=timeout)
        row["client_ms"] = (perf_counter()-started)*1000
        row["http_status"] = response.status_code
        row["request_id"] = response.headers.get("x-request-id")
        if response.status_code != 200:
            row["error"] = "http_" + str(response.status_code)
            return row
        result = SearchResponse.model_validate(response.json())
        validate_response(result,k,n,rerank)
        if (result.query != query or result.use_reranker != rerank
            or result.requested_retrieve_top_k != k or result.requested_result_top_k != n
            or result.candidate_count != k or not row["request_id"]
            or not REQUIRED <= result.timings_ms.keys()):
            raise ValueError("Response identity or timing contract mismatch")
        t = result.timings_ms
        if not math.isclose(sum(t[key] for key in COARSE[:-1]),t["total"],abs_tol=.01):
            raise ValueError("Engine timing mismatch")
        server = float(response.headers["x-process-time-ms"])
        if not math.isfinite(server) or server < 0:
            raise ValueError("Invalid server timing")
        row.update(status="ok",timings_ms={**{key:t[key] for key in REQUIRED},"http_server":server},
                   passage_ids=[h.passage_id for h in result.results])
    except (asyncio.TimeoutError,httpx.TimeoutException):
        row["error"]="timeout"
    except httpx.HTTPError:
        row["error"]="transport"
    except (ValueError,KeyError,RuntimeError):
        row["error"]="invalid_response"
    row.setdefault("client_ms",(perf_counter()-started)*1000)
    return row


async def run_group(client, items, concurrency, k, n, rerank, timeout):
    iterator = iter(enumerate(items))
    rows = [None]*len(items)
    async def worker():
        for i,item in iterator:
            rows[i] = await request(client,item,k,n,rerank,timeout)
    start = perf_counter()
    await asyncio.gather(*(worker() for _ in range(min(concurrency,len(items)))))
    return rows,perf_counter()-start


async def execute(a, items, warm, plan):
    a.output.mkdir(parents=True,exist_ok=False)
    (a.output/"manifest.json").write_text(json.dumps(plan,indent=2),encoding="utf-8")
    reports=[]
    async with httpx.AsyncClient(base_url=a.base_url,trust_env=False,follow_redirects=False,
            timeout=a.timeout,limits=httpx.Limits(max_connections=max(a.concurrency),
            max_keepalive_connections=max(a.concurrency))) as client:
        h=await client.get("/health")
        h.raise_for_status()
        if not HealthResponse.model_validate(h.json()).ready:
            raise RuntimeError("Service not ready")
        m=await client.get("/models")
        m.raise_for_status()
        model=ModelInfoResponse.model_validate(m.json()).model_dump()
        (a.output/"models.json").write_text(json.dumps(model,indent=2))
        for group in plan["groups"]:
            c,rerank,rep=group["concurrency"],group["rerank"],group["repeat"]
            if warm:
                rows,_=await run_group(client,warm,c,a.retrieve_top_k,a.top_k,rerank,a.timeout)
                if any(r["status"]!="ok" for r in rows):
                    raise RuntimeError("Warmup failed; stop rather than measure invalid service")
            rows,seconds=await run_group(client,items,c,a.retrieve_top_k,a.top_k,rerank,a.timeout)
            label=f'{"rerank" if rerank else "dense"}_c{c}_r{rep}'
            with (a.output/(label+".jsonl")).open("x",encoding="utf-8") as f:
                for r in rows:
                    f.write(json.dumps(r,allow_nan=False)+"\n")
            report={**group,**summarize(rows,seconds)}
            reports.append(report)
            print(json.dumps(report,allow_nan=False),flush=True)
            # A timeout may leave server-side work running; stop subsequent groups.
            if any(r.get("error") in ("timeout","transport") for r in rows):
                (a.output/"aborted.json").write_text(json.dumps({"group":label,"reason":"possible_inflight_work"}))
                raise RuntimeError("Timeout/transport failure: inspect server and drain before restarting")
        m=await client.get("/models")
        m.raise_for_status()
        if ModelInfoResponse.model_validate(m.json()).model_dump()!=model:
            raise RuntimeError("Model metadata changed during run")
    (a.output/"summary.json").write_text(json.dumps(reports,indent=2,allow_nan=False))
    (a.output/"complete.json").write_text(json.dumps({"groups":len(reports)}))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--queries",type=Path,default=Path("data/raw/msmarco/queries.dev.small.tsv"))
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--count",type=int,default=200)
    p.add_argument("--warmup",type=int,default=32)
    p.add_argument("--concurrency",nargs="+",type=int,default=[1,2,4,8,16,32])
    p.add_argument("--mode",choices=["dense","rerank","both"],default="both")
    p.add_argument("--repeat",type=int,default=3)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--retrieve-top-k",type=int,default=100)
    p.add_argument("--top-k",type=int,default=10)
    p.add_argument("--timeout",type=float,default=60)
    p.add_argument("--base-url",default="http://127.0.0.1:8000")
    p.add_argument("--server-label",required=True,help="Non-secret operator recorded commit/hardware/config")
    p.add_argument("--execute",action="store_true")
    a=p.parse_args()
    url=urlsplit(a.base_url)
    if (url.scheme not in ("http","https") or url.hostname not in ("127.0.0.1","localhost","::1")
        or url.username or url.password or url.query or url.fragment or url.path not in ("","/")):
        p.error("Use local service or SSH tunnel")
    if (not 1<=a.top_k<=a.retrieve_top_k<=200 or not 1<=a.count<=100000
        or not 1<=a.repeat<=20 or not 0<=a.warmup<=1000 or not math.isfinite(a.timeout)
        or a.timeout<=0 or len(set(a.concurrency))!=len(a.concurrency)
        or any(not 1<=c<=64 or c>a.count for c in a.concurrency)):
        p.error("Invalid workload bounds")
    modes=[False,True] if a.mode=="both" else [a.mode=="rerank"]
    groups=[{"concurrency":c,"rerank":mode,"repeat":rep}
            for rep in range(a.repeat) for c in a.concurrency for mode in modes]
    random.Random(a.seed).shuffle(groups)
    plan={"groups":groups,"requests_per_group":a.count,"warmup_per_group":a.warmup,
          "total_measured_requests":len(groups)*a.count,"seed":a.seed,"queries":str(a.queries),
          "retrieve_top_k":a.retrieve_top_k,"top_k":a.top_k,"timeout":a.timeout,
          "server_label":a.server_label,"base_url":a.base_url,"protocol":"closed_loop_fixed_count_v1"}
    if not a.execute:
        print(json.dumps(plan,indent=2))
        return
    items=workload(a.queries,a.count+a.warmup,a.seed)
    plan.update(query_file_sha256=hashlib.sha256(a.queries.read_bytes()).hexdigest(),
                measured_qids=[q for q,_ in items[:a.count]],warmup_qids=[q for q,_ in items[a.count:]])
    asyncio.run(execute(a,items[:a.count],items[a.count:],plan))


if __name__=="__main__":
    main()
