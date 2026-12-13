"""Compare IVF probes against exact CPU FlatIP using identical E2 query vectors."""
import argparse
import json
import random
import sys
from pathlib import Path
from statistics import mean
from time import perf_counter

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from scripts.evaluation.freeze_retrieval_split import queries,qrels,digest
from scripts.evaluation.evaluate_bm25 import evaluate_one
from scripts.serving.smoke_search import percentile

def sample_query_ids(eligible,count,warmup,seed):
    """Preserve historical sampling; reuse evaluation IDs only for full runs."""
    if count<1 or count>len(eligible) or warmup<0:
        raise ValueError("Invalid query count or warmup")
    rng=random.Random(seed)
    if count==len(eligible):
        if warmup>count:
            raise ValueError("Warmup exceeds eligible query count")
        evaluation=rng.sample(eligible,count)
        return evaluation,evaluation[:warmup]
    if count+warmup>len(eligible):
        raise ValueError("Not enough distinct queries for evaluation and warmup")
    ids=rng.sample(eligible,count+warmup)
    return ids[:count],ids[count:]

def overlap(exact,approx,k):
    return len(set(exact)&set(approx))/k

def search(index,vector,k):
    import numpy as np
    t=perf_counter()
    scores,ids=index.search(vector,k)
    ms=(perf_counter()-t)*1000
    result=[{"pid":int(p),"score":float(s)} for p,s in zip(ids[0],scores[0]) if p!=-1]
    if len({r["pid"] for r in result})!=len(result) or any(r["pid"]<0 or not np.isfinite(r["score"]) for r in result):
        raise ValueError("Invalid ranking")
    return result,ms

def summary(rows):
    keys=rows[0]["metrics"]
    ms=[r["search_ms"] for r in rows]
    return {"metrics":{k:mean(r["metrics"][k] for r in rows) for k in keys},
            "overlap_at_100":mean(r["overlap_at_100"] for r in rows),
            "short_results":sum(len(r["ranking"])<100 for r in rows),
            "search_ms":{"mean":mean(ms),**{f"p{p}":percentile(ms,p) for p in (50,95,99)}}}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path,default=Path("data/indexes/faiss/minilm_e2_flatip.faiss"))
    p.add_argument("--ivf",type=Path,required=True)
    p.add_argument("--model",type=Path,default=Path("models/minilm-msmarco-e2-hn"))
    p.add_argument("--queries",type=Path,default=Path("data/raw/msmarco/queries.dev.small.tsv"))
    p.add_argument("--qrels",type=Path,default=Path("data/raw/msmarco/qrels.dev.small.tsv"))
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--nprobe",type=int,nargs="+",default=[1,4,8,16,32,64,128])
    p.add_argument("--count",type=int,default=200)
    p.add_argument("--warmup",type=int,default=5)
    p.add_argument("--threads",type=int,default=16)
    p.add_argument("--parallel-mode",type=int,choices=[0,1,2,3],default=0,
        help="IVF CPU parallel mode; 1 parallelizes inverted lists for single-query search")
    p.add_argument("--progress-every",type=int,default=200,
        help="Print progress every N evaluated queries; 0 disables periodic messages")
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--device",default="cpu",help="Query encoder only; FAISS stays on CPU")
    p.add_argument("--execute",action="store_true")
    a=p.parse_args()
    if min(a.count,a.threads,*a.nprobe)<1 or a.warmup<0 or a.progress_every<0 or len(set(a.nprobe))!=len(a.nprobe):
        p.error("Invalid evaluation configuration")
    print(json.dumps({k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()},indent=2))
    if not a.execute:
        return
    import faiss
    import numpy as np
    from sentence_transformers import SentenceTransformer
    from scripts.indexing.encode_corpus import model_identity
    print("Validating index and model hashes...",flush=True)
    m=json.loads((a.ivf/"manifest.json").read_text())
    ip=a.ivf/"index.faiss"
    if digest(a.source)!=m["source_sha256"] or digest(ip)!=m["index_sha256"]:
        raise ValueError("Index hash mismatch")
    if model_identity(a.model.resolve())!=m["source_metadata"]["embedding_model_hash"]:
        raise ValueError("Model hash mismatch")
    faiss.omp_set_num_threads(a.threads)
    print("Loading FlatIP and IVF indexes...",flush=True)
    exact=faiss.read_index(str(a.source))
    ivf=faiss.read_index(str(ip))
    if (not isinstance(exact,faiss.IndexIDMap2) or not isinstance(faiss.downcast_index(exact.index),faiss.IndexFlatIP)
        or not isinstance(ivf,faiss.IndexIVFFlat) or ivf.metric_type!=faiss.METRIC_INNER_PRODUCT
        or exact.ntotal!=ivf.ntotal or exact.ntotal!=m["document_count"] or exact.d!=ivf.d
        or ivf.nlist!=m["nlist"] or not ivf.is_trained or max(a.nprobe)>ivf.nlist or exact.ntotal<100):
        raise ValueError("Incompatible index pair")
    ivf.parallel_mode=a.parallel_mode
    print(f"IVF parallel_mode={ivf.parallel_mode}, OpenMP threads={faiss.omp_get_max_threads()}",flush=True)
    qs,labels=queries(a.queries),qrels(a.qrels)
    eligible=sorted(q for q in labels if q in qs and any(v>0 for v in labels[q].values()))
    evaluation_ids,warmup_ids=sample_query_ids(eligible,a.count,a.warmup,a.seed)
    ids=evaluation_ids+warmup_ids
    print("Loading query encoder...",flush=True)
    model=SentenceTransformer(str(a.model.resolve()),device=a.device,local_files_only=True)
    model.eval()
    encode_ids=list(dict.fromkeys(ids))
    print(f"Encoding {len(encode_ids)} unique queries...",flush=True)
    vectors=np.ascontiguousarray(model.encode([qs[q] for q in encode_ids],normalize_embeddings=True,
        convert_to_numpy=True,show_progress_bar=True),dtype=np.float32)
    if vectors.shape!=(len(encode_ids),exact.d) or not np.isfinite(vectors).all() or not np.allclose(np.linalg.norm(vectors,axis=1),1,atol=1e-4):
        raise ValueError("Invalid query vectors")
    vector_positions={q:j for j,q in enumerate(encode_ids)}
    vectors=vectors[[vector_positions[q] for q in ids]]
    a.output.mkdir(parents=True,exist_ok=False)
    refs={}
    groups=[0]+a.nprobe
    rows={p:[] for p in groups}
    # Exact reference first; randomized probe group order, same query order.
    rng=random.Random(a.seed)
    probes=list(a.nprobe)
    rng.shuffle(probes)
    for probe in [0]+probes:
        index=exact if probe==0 else ivf
        if probe:
            ivf.nprobe=probe
        group_name="FlatIP" if probe==0 else f"IVF nprobe={probe}, parallel_mode={ivf.parallel_mode}"
        print(f"Starting {group_name}: {a.warmup} warmup, {a.count} evaluation queries",flush=True)
        for j in range(a.count,len(ids)):
            search(index,vectors[j:j+1],100)
        for j,q in enumerate(ids[:a.count]):
            ranking,ms=search(index,vectors[j:j+1],100)
            pids=[r["pid"] for r in ranking]
            if probe==0:
                if len(pids)!=100:
                    raise ValueError("Incomplete exact reference")
                refs[q]=pids
            rows[probe].append({"qid":q,"ranking":ranking,"search_ms":ms,
                "metrics":evaluate_one(ranking,labels[q]),"overlap_at_100":overlap(refs[q],pids,100)})
            if a.progress_every and ((j+1)%a.progress_every==0 or j+1==a.count):
                print(f"{group_name}: {j+1}/{a.count}",flush=True)
        with (a.output/f"probe_{probe}.jsonl").open("x") as f:
            for row in rows[probe]:
                f.write(json.dumps(row,allow_nan=False)+"\n")
        print(f"Completed {group_name}; P95={summary(rows[probe])['search_ms']['p95']:.3f} ms",flush=True)
    base=summary(rows[0])
    results={}
    for probe in groups:
        s=summary(rows[probe])
        s["recall100_delta"]=s["metrics"]["Recall@100"]-base["metrics"]["Recall@100"]
        s["p95_reduction"]=1-s["search_ms"]["p95"]/base["search_ms"]["p95"]
        results[str(probe)]=s
    report={"groups":results,"exact_group":"0","query_ids":ids[:a.count],"warmup_ids":warmup_ids,
            "warmup_overlaps_evaluation":bool(set(evaluation_ids)&set(warmup_ids)),
            "probe_order":probes,"source_sha256":m["source_sha256"],"ivf_sha256":m["index_sha256"],
            "queries_sha256":digest(a.queries),"qrels_sha256":digest(a.qrels),"threads":a.threads,
            "parallel_mode":ivf.parallel_mode,"encoder_device":a.device,"seed":a.seed,"faiss_version":faiss.__version__,
            "limitations":["Search-only CPU wall time, not HTTP or reranker latency.","Development selection only; no held-out claim.","Exact top-k ties may lower overlap.","Single pass per configuration; repeat on idle hardware."]}
    (a.output/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    print(json.dumps(report,indent=2,allow_nan=False))

if __name__=="__main__":
    main()
