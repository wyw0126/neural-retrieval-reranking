"""Replay weighted RRF and candidate quota fusion from cached rankings, without retrieval/LLM calls.

The weights are Dense shares, with BM25 share = 1 - alpha.
Optional --quotas reserves slots for BM25-only passages.
Optional --rerank uses the existing /rerank endpoint on the fixed candidate budget.
This is exploratory tuning on the cached dataset, not an independent test.
"""
import argparse
import hashlib
import json
import math
import sys
from pathlib import Path
from statistics import mean
from time import perf_counter

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def weighted_rrf(dense, sparse, k, alpha, constant=60):
    if not 0 <= alpha <= 1 or k < 1 or constant <= 0:
        raise ValueError("Invalid RRF parameters")
    scores = {}
    for ids, weight in ((dense, alpha), (sparse, 1-alpha)):
        if weight == 0:
            continue
        for rank, pid in enumerate(dict.fromkeys(ids), 1):
            scores[pid] = scores.get(pid, 0.) + weight / (constant + rank)
    return sorted(scores, key=lambda pid: (-scores[pid], pid))[:k]


def quota_fusion(dense, sparse, k, quota):
    """Reserve up to quota BM25-only slots, backfill with dense candidates.

    BM25-only means absent from the entire cached dense list; overlapping
    passages cannot occupy the reserved slots. The result is a candidate
    pool, not a comparable pre-rerank ranking (dense candidates first).
    """
    if type(quota) is not int or not 0 <= quota <= k or k < 1:
        raise ValueError("Invalid sparse quota")
    dense = list(dict.fromkeys(dense))[:k]
    dense_set = set(dense)
    added = [pid for pid in dict.fromkeys(sparse) if pid not in dense_set][:quota]
    return dense[:k-len(added)] + added


def ranking_metrics(ids, gold):
    hits = [i for i, pid in enumerate(ids[:10], 1) if pid in gold]
    return dict(recall_candidates=len(set(ids)&gold)/len(gold),
                recall_at_10=len(hits)/len(gold),
                mrr_at_10=1/hits[0] if hits else 0.,
                ndcg_at_10=sum(1/math.log2(i+1) for i in hits) /
                sum(1/math.log2(i+1) for i in range(1,min(10,len(gold))+1)))


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def validate_ranking(ids, limit):
    if (not isinstance(ids,list) or len(ids)>limit
            or any(type(pid) is not int or pid<0 for pid in ids)
            or len(set(ids))!=len(ids)):
        raise ValueError("Invalid cached ranking")


def load_cache(run, dataset):
    manifest=json.loads((run/"manifest.json").read_text())
    complete=json.loads((run/"complete.json").read_text())
    raw=dataset.read_bytes()
    if hashlib.sha256(raw).hexdigest()!=manifest["dataset_sha256"]:
        raise ValueError("Dataset SHA256 mismatch")
    all_cases=read_jsonl(dataset)
    if len({c["case_id"] for c in all_cases})!=len(all_cases):
        raise ValueError("Duplicate dataset case")
    cases={c["case_id"]:c for c in all_cases if c["gold_passage_ids"]}
    rows=read_jsonl(run/"rows.jsonl")
    ids=[r["case_id"] for r in rows]
    if (not rows or complete["cases"]!=len(rows) or len(set(ids))!=len(ids)
            or ids!=manifest["case_ids"] or set(ids)!=set(cases)):
        raise ValueError("Incomplete or mismatched hybrid cache")
    k=manifest["k"]
    if type(k) is not int or not 10<=k<=200:
        raise ValueError("Invalid cached candidate budget")
    for r in rows:
        c=cases[r["case_id"]]
        gold=c["gold_passage_ids"]
        if (not gold or any(type(pid) is not int or pid<0 for pid in gold)
                or len(set(gold))!=len(gold)):
            raise ValueError("Invalid qrels")
        rankings=r["rankings"]
        d,s,h=(rankings[name]["ids"] for name in ("dense","bm25","hybrid"))
        for ranking in (d,s,h):
            validate_ranking(ranking,k)
        if len(d)!=k or weighted_rrf(d,s,k,.5)!=h:
            raise ValueError("Cached equal-weight baseline mismatch")
        for name,candidates in (("dense_rerank",d),("hybrid_rerank",h)):
            out=rankings[name]["ids"]
            validate_ranking(out,10)
            if len(out)!=min(10,len(candidates)) or not set(out)<=set(candidates):
                raise ValueError("Invalid cached rerank output")
    return manifest, rows, cases


def evaluate(rows, cases, k, weights, reranker=None, *, quotas=()):
    report=[]
    for row in rows:
        c=cases[row["case_id"]]
        gold=set(c["gold_passage_ids"])
        d,s=(row["rankings"][name]["ids"] for name in ("dense","bm25"))
        groups={}
        candidates = [(str(a),weighted_rrf(d,s,k,a)) for a in weights]
        candidates += [(f"quota_{q}",quota_fusion(d,s,k,q)) for q in quotas]
        for name,ids in candidates:
            result=dict(ids=ids, **ranking_metrics(ids,gold),
                        bm25_only_count=len(set(ids)-set(d)),
                        dense_removed_count=len(set(d)-set(ids)),
                        rescued_gold=len((set(ids)-set(d))&gold),
                        lost_gold=len((set(d)-set(ids))&gold))
            if name.startswith("quota_"):
                # The ordering is an implementation convenience, not a ranking.
                for metric in ("recall_at_10","mrr_at_10","ndcg_at_10"):
                    del result[metric]
            if reranker is not None:
                start=perf_counter()
                ranked=reranker(c["query"],ids)
                ms=(perf_counter()-start)*1000
                result["rerank"]=dict(ids=ranked,stage_ms=ms,**ranking_metrics(ranked,gold))
            groups[name]=result
        report.append(dict(case_id=c["case_id"], groups=groups))
    return report


def summarize(rows):
    summary={}
    for a in rows[0]["groups"]:
        group=[r["groups"][a] for r in rows]
        out={k:mean(r[k] for r in group) for k in group[0]
             if k not in ("ids","rerank","rescued_gold","lost_gold")}
        for key in ("rescued_gold","lost_gold"):
            out[key+"_total"]=sum(r[key] for r in group)
            out[key+"_cases"]=sum(r[key]>0 for r in group)
        if "rerank" in group[0]:
            ranks=[r["rerank"] for r in group]
            out["rerank"]={k:mean(r[k] for r in ranks) for k in ranks[0] if k!="ids"}
            times=sorted(r["stage_ms"] for r in ranks)
            out["rerank"]["stage_p95_ms"]=times[math.ceil(.95*len(times))-1]
        summary[a]=out
    return summary


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run",type=Path,required=True)
    p.add_argument("--dataset",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--weights",nargs="+",type=float,default=[0,.25,.5,.65,.75,.85,.9,.95,1])
    p.add_argument("--quotas",nargs="+",type=int,default=[],help="BM25-only slots; dense backfills unused slots")
    p.add_argument("--rerank",action="store_true",help="Run the existing local Cross-Encoder API")
    p.add_argument("--base-url",default="http://127.0.0.1:8000")
    p.add_argument("--timeout",type=float,default=60)
    a=p.parse_args()
    if any(not 0<=w<=1 for w in a.weights) or len(set(a.weights))!=len(a.weights) or a.timeout<=0:
        p.error("Weights must be distinct Dense shares in [0,1]; timeout must be positive")
    m,rows,cases=load_cache(a.run,a.dataset)
    if any(not 0<=q<=m["k"] for q in a.quotas) or len(set(a.quotas))!=len(a.quotas):
        p.error("Quotas must be distinct integers between 0 and cached k")
    if a.output.exists():
        p.error("Output directory already exists")
    if a.rerank:
        from urllib.parse import urlsplit
        import httpx
        from app.config import load_settings
        from app.retrieval.document_store import DocumentStore
        from scripts.evaluation.evaluate_hybrid import rerank
        url=urlsplit(a.base_url)
        if url.scheme not in ("http","https") or url.hostname not in ("localhost","127.0.0.1","::1") or url.username or url.password:
            p.error("Use a local service or SSH tunnel")
        settings=load_settings()
        store=DocumentStore(settings.document_store,expected_sha256=settings.collection_sha256)
        with httpx.Client(base_url=a.base_url,timeout=a.timeout,trust_env=False) as client:
            def model_info():
                r=client.get("/models");r.raise_for_status();return r.json()
            if (model_info()!=m["models"] or store.document_count!=m["models"]["document_count"]
                    or store.collection_sha256!=m["models"]["collection_sha256"].lower()):
                raise ValueError("Current model/document store does not match cached run")
            def rank(query,ids):
                return [r.passage_id for r in rerank(client,query,ids,store)]
            result=evaluate(rows,cases,m["k"],a.weights,rank,quotas=a.quotas)
            if model_info()!=m["models"]:
                raise ValueError("Model metadata changed during reranking")
    else:
        result=evaluate(rows,cases,m["k"],a.weights,quotas=a.quotas)
    summary=summarize(result)
    report=dict(cases=len(result),candidate_k=m["k"],weights={k:v for k,v in summary.items() if not k.startswith("quota_")},
        quotas={k.removeprefix("quota_"):v for k,v in summary.items() if k.startswith("quota_")},
        cached_retrieval_ms={name:mean(r["rankings"][name]["latency_ms"] for r in rows)
                             for name in ("dense","bm25")},
        limitations=["Exploratory sweep on the original dataset; use independent queries for final selection.",
          "No fresh retrieval timings; cached BM25 cost remains even if its weight is small.",
          "Optional rerank timings cover document load and HTTP rerank only, not end-to-end retrieval.",
          "Qrels are relevance labels, not answer correctness.",
          "Quota pools have no comparable pre-rerank ordering; only candidate recall and post-rerank metrics are reported."])
    a.output.mkdir(parents=True,exist_ok=False)
    (a.output/"manifest.json").write_text(json.dumps(dict(source_run=str(a.run),dataset_sha256=m["dataset_sha256"],
        case_ids=m["case_ids"],models=m["models"],k=m["k"],weights=a.weights,quotas=a.quotas,rerank=a.rerank),indent=2))
    with (a.output/"rows.jsonl").open("x") as f:
        for row in result:
            f.write(json.dumps(row,allow_nan=False)+"\n")
    (a.output/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    (a.output/"complete.json").write_text(json.dumps({"cases":len(result)}))
    print(json.dumps(report,indent=2,allow_nan=False))


if __name__=="__main__":
    main()
