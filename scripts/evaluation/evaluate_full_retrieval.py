"""Full corpus dense or BM25 evaluation on a frozen query split; no E2 candidate reuse."""
import argparse
import json
import math
import sys
from pathlib import Path
from statistics import mean
from time import perf_counter

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from scripts.evaluation.freeze_retrieval_split import queries,qrels,digest
from scripts.evaluation.evaluate_bm25 import evaluate_one

N=8841823
CORPUS_HASH="86e0c5820be6b22280337a67e54cbb626645453d9ac3c377bac45abb81c5653d"


def dense(a,qs,ids):
    import faiss
    import numpy as np
    from sentence_transformers import SentenceTransformer
    from scripts.indexing.encode_corpus import model_identity
    faiss.omp_set_num_threads(a.threads)
    meta=json.loads(a.index.with_suffix(".json").read_text())
    manifest_path=Path(meta["embedding_manifest_path"])
    if a.embedding_manifest:
        manifest_path=a.embedding_manifest
    if digest(manifest_path)!=meta["embedding_manifest_sha256"]:
        raise ValueError("Embedding manifest mismatch")
    manifest=json.loads(manifest_path.read_text())
    identity=manifest["identity"]
    actual=model_identity(a.model.resolve())
    if (actual!=meta["embedding_model_hash"] or actual!=identity["model_hash"]
        or meta["document_count"]!=N or manifest["processed_docs"]!=N or not manifest["complete"]
        or identity["max_docs"] is not None or not identity["normalize_embeddings"]
        or meta["index_type"]!="IndexIDMap2(IndexFlatIP)" or not meta["normalize_embeddings"]):
        raise ValueError("Model/index/corpus metadata mismatch")
    # Legacy manifests recorded stat identity, not content hash.
    # Require matching source stat, plus separately verified canonical corpus bytes.
    stat=a.collection.stat()
    if identity["corpus_bytes"]!=stat.st_size or identity["corpus_mtime_ns"]!=stat.st_mtime_ns:
        raise ValueError("Legacy corpus stat differs; rebuild or verify provenance")
    index=faiss.read_index(str(a.index))
    if not isinstance(index,faiss.IndexIDMap2) or not isinstance(faiss.downcast_index(index.index),faiss.IndexFlatIP) or index.ntotal!=N:
        raise ValueError("Expected full exact index")
    model=SentenceTransformer(str(a.model.resolve()),device=a.device,local_files_only=True)
    model.eval()
    model.float()
    if model.get_sentence_embedding_dimension()!=index.d:
        raise ValueError("Dimension mismatch")
    times={"encoding_seconds":0.0,"search_seconds":0.0}
    for start in range(0,len(ids),a.batch):
        batch=ids[start:start+a.batch]
        texts=[a.query_prefix+qs[q] for q in batch]
        t=perf_counter()
        vectors=model.encode(texts,batch_size=a.batch,normalize_embeddings=True,convert_to_numpy=True,show_progress_bar=False)
        vectors=np.ascontiguousarray(vectors,dtype=np.float32)
        times["encoding_seconds"]+=perf_counter()-t
        if not np.isfinite(vectors).all():
            raise ValueError("Nonfinite vectors")
        t=perf_counter()
        scores,pids=index.search(vectors,100)
        times["search_seconds"]+=perf_counter()-t
        for q,pp,ss in zip(batch,pids,scores):
            if len(set(map(int,pp)))!=100 or min(pp)<0 or not np.isfinite(ss).all():
                raise ValueError("Invalid ranking")
            yield q,[{"pid":int(p),"score":float(s)} for p,s in zip(pp,ss)]
    a.details={"model_hash":actual,"index_sha256":digest(a.index),"embedding_dim":index.d,
       "embedding_manifest_sha256":digest(manifest_path),"query_prefix":a.query_prefix,"max_seq_length":model.max_seq_length,
       "device":a.device,"batch":a.batch,"threads":a.threads,**times,
       "provenance":"legacy manifest stat identity + canonical corpus hash; not cryptographic linkage of historical vectors to corpus"}


def sparse(a,qs,ids):
    import sqlite3
    from scripts.evaluation.evaluate_bm25 import search
    conn=sqlite3.connect(a.index.resolve().as_uri()+"?mode=ro",uri=True)
    try:
        meta=dict(conn.execute("SELECT key,value FROM index_meta"))
        if meta.get("status")!="ready" or meta.get("max_docs")!="all" or int(meta["documents"])!=N or Path(meta["source"]).resolve()!=a.collection.resolve():
            raise ValueError("Expected full BM25 index for canonical corpus")
        t=perf_counter()
        for q in ids:
            yield q,search(conn,qs[q],100)
        a.details={"index_sha256":digest(a.index),"tokenizer":meta["tokenizer"],"search_seconds_including_iteration":perf_counter()-t,
          "provenance":"legacy BM25 metadata path/count; canonical corpus hash verified separately"}
    finally:
        conn.close()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--group",required=True)
    p.add_argument("--kind",choices=["dense","bm25"],required=True)
    p.add_argument("--model",type=Path)
    p.add_argument("--index",type=Path,required=True)
    p.add_argument("--embedding-manifest",type=Path)
    p.add_argument("--queries",type=Path,required=True)
    p.add_argument("--qrels",type=Path,required=True)
    p.add_argument("--split-manifest",type=Path,help="Verify frozen query/qrels identity before evaluation")
    p.add_argument("--collection",type=Path,default=Path("data/raw/msmarco/collection.tsv"))
    p.add_argument("--query-prefix",default="")
    p.add_argument("--device",default="cuda:0")
    p.add_argument("--batch",type=int,default=128)
    p.add_argument("--threads",type=int,default=16)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    if a.batch<1 or a.threads<1 or (a.kind=="dense" and a.model is None):
        p.error("Invalid dense configuration")
    split_manifest_hash=None
    if a.split_manifest:
        m=json.loads(a.split_manifest.read_text(encoding="utf-8"))
        if (m["queries_sha256"]!=digest(a.queries) or m["qrels_sha256"]!=digest(a.qrels)
                or m["status"]!="nonoverlap_with_supplied_files_only"):
            raise ValueError("Frozen split identity mismatch")
        split_manifest_hash=digest(a.split_manifest)
    if digest(a.collection)!=CORPUS_HASH:
        raise ValueError("Unexpected corpus hash")
    qs=queries(a.queries)
    labels=qrels(a.qrels)
    ids=sorted(q for q in labels if any(v>0 for v in labels[q].values()))
    if not ids or set(ids)-qs.keys():
        raise ValueError("Missing queries")
    if a.split_manifest and m["query_count"]!=len(ids):
        raise ValueError("Frozen split query count mismatch")
    a.output.mkdir(parents=True,exist_ok=False)
    scores=[]
    with (a.output/"rankings.jsonl").open("x",encoding="utf-8") as f:
        for q,ranking in (dense if a.kind=="dense" else sparse)(a,qs,ids):
            metrics=evaluate_one(ranking,labels[q])
            scores.append(metrics)
            f.write(json.dumps({"qid":q,"retrieved":ranking,"metrics":metrics},allow_nan=False)+"\n")
    if len(scores)!=len(ids):
        raise ValueError("Incomplete evaluation")
    report={"group":a.group,"kind":a.kind,"query_count":len(ids),"corpus_count":N,"top_k":100,
        "queries_sha256":digest(a.queries),"qrels_sha256":digest(a.qrels),"collection_sha256":CORPUS_HASH,
        "split_manifest_sha256":split_manifest_hash,"rankings_sha256":digest(a.output/"rankings.jsonl"),"metrics":{k:mean(r[k] for r in scores) for k in scores[0]},
        "details":a.details}
    (a.output/"report.json").write_text(json.dumps(report,indent=2,allow_nan=False),encoding="utf-8")
    print(json.dumps(report,indent=2))


if __name__=="__main__":
    main()
