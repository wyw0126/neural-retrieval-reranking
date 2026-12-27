"""Paired BM25/dense/RRF retrieval replay over the existing local HTTP service.

No LLM calls. The serving search API is unchanged. Context extraction is
evaluated on identical ranked candidates; gold PID recall is not QA accuracy.
"""
import argparse
import json
import math
import sqlite3
import sys
from contextlib import closing
from pathlib import Path
from statistics import mean
from time import perf_counter
from urllib.parse import urlsplit

import httpx

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from app.config import load_settings
from app.schemas import SearchResponse, RerankResponse, SearchHitResponse
from app.retrieval.document_store import DocumentStore
from app.rag.context import ContextBuilder, query_terms
from scripts.evaluation.evaluate_bm25 import search as sparse_search
from scripts.evaluation.evaluate_rag import load_cases


def rrf(dense, sparse, k, constant=60):
    scores = {}
    for ids in (dense, sparse):
        for rank, pid in enumerate(dict.fromkeys(ids), 1):
            scores[pid] = scores.get(pid, 0.) + 1. / (constant + rank)
    return sorted(scores, key=lambda pid: (-scores[pid], pid))[:k]


def ranking_metrics(ids, gold):
    gold = set(gold)
    ranked = ids[:10]
    hits = [i for i, pid in enumerate(ranked, 1) if pid in gold]
    return dict(recall_candidates=len(set(ids)&gold)/len(gold),
                recall_at_10=len(hits)/len(gold),
                mrr_at_10=1/hits[0] if hits else 0.,
                ndcg_at_10=sum(1/math.log2(i+1) for i in hits) /
                sum(1/math.log2(i+1) for i in range(1,min(10,len(gold))+1)))


def get(client, path, data, schema):
    r = client.post(path, json=data)
    r.raise_for_status()
    return schema.model_validate(r.json())


def rerank(client, query, ids, store):
    if not ids:
        return []
    docs = store.get_many(ids, strict=True)
    result = get(client, "/rerank", dict(query=query, top_k=min(10,len(ids)),
        documents=[dict(passage_id=d.passage_id,text=d.text) for d in docs]), RerankResponse)
    if (result.query != query or result.candidate_count != len(ids)
            or len(result.results) != min(10,len(ids))
            or len({r.passage_id for r in result.results}) != len(result.results)):
        raise ValueError("Rerank response mismatch")
    texts = {d.passage_id:d.text for d in docs}
    if any(r.passage_id not in texts or r.text != texts[r.passage_id]
           or r.original_rank != ids.index(r.passage_id)+1 or r.rank != i
           for i,r in enumerate(result.results,1)):
        raise ValueError("Rerank changed input identity")
    return [SearchHitResponse(passage_id=r.passage_id, text=r.text,
        retrieval_score=1/r.original_rank, rerank_score=r.rerank_score,
        retrieval_rank=r.original_rank, rank=r.rank) for r in result.results]


def context_metrics(context, query, gold):
    terms = query_terms(query)
    visible = set().union(*(query_terms(e.text) for e in context.evidence))
    return dict(context_bytes=context.estimated_tokens,
                evidence_count=len(context.evidence),
                truncated_count=sum(e.truncated for e in context.evidence),
                gold_pid_recall=len(set(gold)&{e.passage_id for e in context.evidence})/len(gold),
                lexical_query_coverage=len(terms&visible)/len(terms) if terms else None)


def evaluate_case(client, conn, store, case, k, builders):
    t = perf_counter()
    dense = get(client, "/retrieve", dict(query=case.query,top_k=k), SearchResponse)
    dense_ms = (perf_counter()-t)*1000
    if (dense.query != case.query or dense.use_reranker or dense.requested_result_top_k != k
            or len(dense.results)!=k or len({h.passage_id for h in dense.results})!=k):
        raise ValueError("Unexpected dense response")
    d = [h.passage_id for h in dense.results]
    t = perf_counter()
    s = [r["pid"] for r in sparse_search(conn,case.query,k)]
    sparse_ms = (perf_counter()-t)*1000
    t = perf_counter()
    h = rrf(d,s,k)
    fusion_ms = (perf_counter()-t)*1000
    row = dict(case_id=case.case_id, rankings={}, contexts={})
    groups = {"dense": (d,dense_ms), "bm25": (s,sparse_ms),
              "hybrid": (h,dense_ms+sparse_ms+fusion_ms)}
    for name,(ids,ms) in groups.items():
        row["rankings"][name] = dict(ids=ids, latency_ms=ms,
                                     **ranking_metrics(ids,case.gold_passage_ids))
    for name, ids in (("dense_rerank",d),("hybrid_rerank",h)):
        t = perf_counter()
        ranked = rerank(client,case.query,ids,store)
        elapsed = (perf_counter()-t)*1000
        out = [x.passage_id for x in ranked]
        row["rankings"][name] = dict(ids=out, latency_ms=elapsed+groups[name.removesuffix("_rerank")][1],
            **ranking_metrics(out,case.gold_passage_ids))
        for policy,builder in builders.items():
            t = perf_counter()
            ctx = builder.build(ranked,query=case.query)
            row["contexts"][name+"_"+policy] = dict(
                **context_metrics(ctx,case.query,case.gold_passage_ids),
                build_ms=(perf_counter()-t)*1000)
    return row


def summarize(rows):
    report = {}
    for kind in ("rankings","contexts"):
        report[kind] = {}
        for name in rows[0][kind]:
            records = [r[kind][name] for r in rows]
            report[kind][name] = {key:mean(vals) if vals else None
                for key in records[0] if key!="ids"
                for vals in [[x[key] for x in records if x[key] is not None]]}
            if kind=="rankings":
                v=sorted(r["latency_ms"] for r in records)
                report[kind][name]["p95_ms"]=v[math.ceil(.95*len(v))-1]
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset",type=Path,required=True)
    p.add_argument("--bm25-index",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--base-url",default="http://127.0.0.1:8000")
    p.add_argument("--k",type=int,default=100)
    p.add_argument("--timeout",type=float,default=60)
    a=p.parse_args()
    url=urlsplit(a.base_url)
    if url.scheme not in ("http","https") or url.hostname not in ("localhost","127.0.0.1","::1") or url.username or url.password or not 10<=a.k<=200 or a.timeout<=0:
        p.error("Use local service and 10 <= k <= 200")
    cases,sha=load_cases(a.dataset)
    cases=[c for c in cases if c.gold_passage_ids]
    if not cases:
        p.error("Need positive qrels cases")
    settings=load_settings()
    store=DocumentStore(settings.document_store,expected_sha256=settings.collection_sha256)
    builders={policy:ContextBuilder(settings.model_copy(update={"rag_context_strategy":policy}))
              for policy in ("prefix","query_window")}
    if not a.bm25_index.is_file():
        p.error("BM25 index missing; build it first")
    with closing(sqlite3.connect(a.bm25_index.resolve().as_uri()+"?mode=ro",uri=True)) as conn, httpx.Client(base_url=a.base_url,timeout=a.timeout,trust_env=False) as client:
        meta=dict(conn.execute("SELECT key,value FROM index_meta"))
        if (meta.get("status")!="ready" or meta.get("max_docs")!="all"
                or meta.get("tokenizer")!="porter unicode61"
                or int(meta.get("documents",0))!=store.document_count
                or meta.get("source")!=str(settings.collection_path)):
            raise ValueError("BM25 provenance mismatch: require full ready index on same collection path/count")
        m=client.get("/models");m.raise_for_status();models=m.json()
        if (models["document_count"]!=store.document_count or models["collection_sha256"].lower()!=store.collection_sha256):
            raise ValueError("Service and local document store mismatch")
        a.output.mkdir(parents=True,exist_ok=False)
        manifest=dict(dataset_sha256=sha,case_ids=[c.case_id for c in cases],k=a.k,
            models=models,bm25_meta=meta,context_budget=settings.rag_context_budget,
            document_budget=settings.rag_document_budget,max_evidence=settings.rag_max_evidence,
            min_document_budget=settings.rag_min_document_budget,dedup_threshold=settings.rag_dedup_threshold,
            limitations=["Legacy BM25 metadata checks path/count, not an index content hash.",
                         "Latency uses sequential stages and shared replay; not live hybrid throughput.",
                         "Qrels and lexical coverage are proxies, not QA correctness."])
        (a.output/"manifest.json").write_text(json.dumps(manifest,indent=2))
        rows=[]
        with (a.output/"rows.jsonl").open("x") as f:
            for case in cases:
                row=evaluate_case(client,conn,store,case,a.k,builders)
                f.write(json.dumps(row,allow_nan=False)+"\n");f.flush()
                rows.append(row)
                print(case.case_id,flush=True)
        m=client.get("/models");m.raise_for_status()
        if m.json()!=models:
            raise RuntimeError("Model metadata changed")
        summary=summarize(rows)
        (a.output/"summary.json").write_text(json.dumps(summary,indent=2,allow_nan=False))
        (a.output/"complete.json").write_text(json.dumps({"cases":len(rows)}))
        print(json.dumps(summary,indent=2))


if __name__=="__main__":
    main()
