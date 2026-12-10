"""Validate matched reranker runs and compute paired query bootstrap intervals."""
import argparse
import hashlib
import json
import math
import random
from pathlib import Path
from statistics import mean

METRICS=("MRR@10","NDCG@10","Recall@10","Recall@100")
MATCH=("candidate_cache_hash","collection_hash","queries_hash","qrels_hash","query_ids_hash","biencoder_hash","biencoder_full_hash","index_hash","query_count","top_k","split","seed","reranker_max_length","reranker_activation","rerank_batch_size","reranker_device")


def interval(values,reps=2000,seed=42):
    if not values or reps<1:
        raise ValueError("Empty paired sample or invalid bootstrap")
    rng=random.Random(seed)
    samples=sorted(mean(rng.choices(values,k=len(values))) for _ in range(reps))
    return {"mean_delta":mean(values),"ci95":[samples[math.floor(.025*(reps-1))],samples[math.ceil(.975*(reps-1))]],"n":len(values)}


def load_pair(report_path,rank_path):
    m=json.loads(report_path.read_text())
    raw=rank_path.read_bytes()
    if hashlib.sha256(raw).hexdigest()!=m["rankings_sha256"]:
        raise ValueError("Ranking hash mismatch")
    rows={}
    for line in raw.splitlines():
        r=json.loads(line)
        q=r["query_id"]
        if q in rows or len(r["retrieved_ids"])!=m["top_k"] or len(set(r["retrieved_ids"]))!=m["top_k"] or sorted(r["retrieved_ids"])!=sorted(r["reranked_ids"]):
            raise ValueError("Invalid candidate permutation")
        if not math.isclose(r["retrieval_metrics"]["Recall@100"],r["reranked_metrics"]["Recall@100"],abs_tol=1e-12):
            raise ValueError("Recall@100 changed")
        for k in METRICS:
            for field in ("retrieval_metrics","reranked_metrics"):
                if not 0<=r[field][k]<=1:
                    raise ValueError("Invalid metric")
        rows[q]=r
    if len(rows)!=m["query_count"]:
        raise ValueError("Incomplete rankings")
    for k in METRICS:
        for field,summary in (("retrieval_metrics","first_stage_metrics"),("reranked_metrics","reranked_metrics")):
            if not math.isclose(mean(r[field][k] for r in rows.values()),m[summary][k],abs_tol=1e-10):
                raise ValueError("Report aggregate mismatch")
    return m,rows


def compare(runs,reference="E3",reps=2000):
    base,br=runs[reference]
    out={}
    for name,(m,rows) in runs.items():
        if any(m[k]!=base[k] for k in MATCH) or rows.keys()!=br.keys():
            raise ValueError("Incompatible comparison")
        for k in ("device_name","precision","warmup_queries","torch_version","cuda_version"):
            if m["benchmark_timing"][k]!=base["benchmark_timing"][k]:
                raise ValueError("Timing settings mismatch")
        if any(rows[q]["retrieved_ids"]!=br[q]["retrieved_ids"] or rows[q]["query"]!=br[q]["query"] or rows[q]["relevant_passage_ids"]!=br[q]["relevant_passage_ids"] for q in br):
            raise ValueError("Candidate/query mismatch")
        out[name]={"metrics":m["reranked_metrics"],"timing":m["benchmark_timing"],
            "model_hash":m["reranker_hash"],
            "paired_vs_reference":{k:interval([rows[q]["reranked_metrics"][k]-br[q]["reranked_metrics"][k] for q in sorted(br)],reps) for k in METRICS}}
    return {"reference":reference,"dense":base["first_stage_metrics"],"groups":out,
        "limitations":["Query bootstrap intervals are descriptive, not multiplicity-adjusted.","dev.small is development data already used for model selection.","Rerank timing excludes retrieval, document lookup and HTTP.","GPU memory is PyTorch allocator peak, not total GPU memory."]}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--reference",default="E3")
    p.add_argument("--bootstrap",type=int,default=2000)
    a=p.parse_args()
    groups=json.loads((a.run/"complete.json").read_text())["groups"]
    if len(groups)!=len(set(groups)) or a.reference not in groups:
        p.error("Invalid completed group list")
    runs={g:load_pair(a.run/(g+".json"),a.run/(g+".jsonl")) for g in groups}
    result=compare(runs,a.reference,a.bootstrap)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    with a.output.open("x") as f:
        json.dump(result,f,indent=2,allow_nan=False)
    print(json.dumps(result,indent=2,allow_nan=False))


if __name__=="__main__":
    main()
