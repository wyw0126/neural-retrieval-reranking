"""Evaluate actual online dense and two-stage quality, one server index at a time."""
import argparse
import json
import random
import sys
from pathlib import Path
from statistics import mean
from time import perf_counter

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from app.api.client import RetrievalClient
from app.schemas import SearchResponse, ModelInfoResponse, HealthResponse
from scripts.evaluation.freeze_retrieval_split import queries,qrels,digest
from scripts.evaluation.evaluate_bm25 import evaluate_one
from scripts.serving.smoke_search import validate_response

def evaluate(client, qs, labels, ids):
    rows=[]
    for i,q in enumerate(ids,1):
        data,dt=client.search(qs[q],100,100,False)
        dense=SearchResponse.model_validate(data)
        validate_response(dense,100,100,False)
        data,rt=client.search(qs[q],100,100,True)
        ranked=SearchResponse.model_validate(data)
        validate_response(ranked,100,100,True)
        for r,mode in ((dense,False),(ranked,True)):
            if (r.query!=qs[q].strip() or r.use_reranker!=mode or r.requested_retrieve_top_k!=100
                or r.requested_result_top_k!=100):
                raise ValueError("Response identity mismatch")
        d=[h.passage_id for h in dense.results]
        r=[h.passage_id for h in ranked.results]
        if set(d)!=set(r):
            raise ValueError("Dense and reranked candidate sets differ")
        rows.append({"qid":q,"dense_ids":d,"reranked_ids":r,
            "dense":evaluate_one([{"pid":p} for p in d],labels[q]),
            "reranked":evaluate_one([{"pid":p} for p in r],labels[q]),
            "short":len(d)<100,"dense_client_ms":dt["client_ms"],"rerank100_client_ms":rt["client_ms"]})
        if i%100==0 or i==len(ids):
            print(f"Online quality: {i}/{len(ids)}",flush=True)
    return rows

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--queries",type=Path,default=Path("data/raw/msmarco/queries.dev.small.tsv"))
    p.add_argument("--qrels",type=Path,default=Path("data/raw/msmarco/qrels.dev.small.tsv"))
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--base-url",default="http://127.0.0.1:8000")
    p.add_argument("--count",type=int,default=200)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--index-type",choices=["flat","ivf_flat"],required=True)
    p.add_argument("--nprobe",type=int)
    p.add_argument("--parallel-mode",type=int,choices=[0,1,2,3])
    p.add_argument("--threads",type=int)
    p.add_argument("--execute",action="store_true")
    a=p.parse_args()
    from urllib.parse import urlsplit
    u=urlsplit(a.base_url)
    if u.hostname not in ("localhost","127.0.0.1","::1") or u.scheme not in ("http","https") or u.username or u.password:
        p.error("Use a local service or SSH tunnel")
    if a.count<1 or (a.index_type=="ivf_flat" and (a.nprobe is None or a.nprobe<1)) or (a.index_type=="flat" and a.nprobe is not None):
        p.error("Invalid index configuration")
    if (a.parallel_mode is not None and a.index_type!="ivf_flat") or (a.threads is not None and a.threads<1):
        p.error("Invalid parallel configuration")
    if not a.execute:
        print("Dry plan:",a)
        return
    qs,labels=queries(a.queries),qrels(a.qrels)
    ids=random.Random(a.seed).sample(sorted(q for q in labels if q in qs and any(v>0 for v in labels[q].values())),a.count)
    a.output.mkdir(parents=True,exist_ok=False)
    with RetrievalClient(a.base_url) as client:
        h,_=client.request("GET","/health")
        if not HealthResponse.model_validate(h).ready:
            raise RuntimeError("Server not ready")
        data,_=client.request("GET","/models")
        # Require explicit metadata from new server; schema defaults alone are not identity.
        if data.get("faiss_index_type")!=a.index_type or data.get("faiss_nprobe")!=a.nprobe:
            raise ValueError("Server index configuration mismatch")
        if a.parallel_mode is not None and data.get("faiss_parallel_mode")!=a.parallel_mode:
            raise ValueError("Server parallel mode mismatch")
        if a.threads is not None and data.get("faiss_num_threads")!=a.threads:
            raise ValueError("Server thread configuration mismatch")
        info=ModelInfoResponse.model_validate(data).model_dump()
        rows=evaluate(client,qs,labels,ids)
        after,_=client.request("GET","/models")
        if after!=data:
            raise ValueError("Server metadata changed")
    with (a.output/"rows.jsonl").open("x") as f:
        for row in rows:
            f.write(json.dumps(row,allow_nan=False)+"\n")
    report={"models":info,"queries_sha256":digest(a.queries),"qrels_sha256":digest(a.qrels),
            "query_ids":ids,"seed":a.seed,"short_results":sum(r["short"] for r in rows),
            "metrics":{mode:{k:mean(r[mode][k] for r in rows) for k in rows[0][mode]} for mode in ("dense","reranked")},
            "rows_sha256":digest(a.output/"rows.jsonl"),
            "limitations":["Rerank returns 100 for candidate identity checks; not production Top10 latency.","No automatic held-out provenance claim.","Fail-fast; incomplete runs lack report."]}
    (a.output/"report.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    print(json.dumps(report,indent=2))

if __name__=="__main__":
    main()
