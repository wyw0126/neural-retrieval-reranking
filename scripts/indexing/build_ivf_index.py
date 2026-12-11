"""Build a CPU IVF-Flat index from the existing exact E2 index, without re-encoding."""
import argparse
import json
import sys
from pathlib import Path
from time import perf_counter

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from scripts.evaluation.freeze_retrieval_split import digest

def build(source,nlist,train_size,seed,batch,threads):
    import faiss
    import numpy as np
    faiss.omp_set_num_threads(threads)
    if not isinstance(source,faiss.IndexIDMap2):
        raise ValueError("Expected IndexIDMap2")
    flat=faiss.downcast_index(source.index)
    if not isinstance(flat,faiss.IndexFlatIP) or source.ntotal!=flat.ntotal:
        raise ValueError("Expected exact IP index")
    n,d=source.ntotal,source.d
    if not 39*nlist<=train_size<=n or batch<1:
        raise ValueError("Require at least 39 training vectors per centroid")
    ids=faiss.vector_to_array(source.id_map)
    if len(ids)!=n or np.any(ids<0) or len(np.unique(ids))!=n:
        raise ValueError("Invalid source IDs")
    sample=np.sort(np.random.default_rng(seed).choice(n,train_size,replace=False))
    vectors=np.empty((train_size,d),dtype=np.float32)
    for i,pos in enumerate(sample):
        vectors[i]=flat.reconstruct(int(pos))
    if not np.isfinite(vectors).all() or not np.allclose(np.linalg.norm(vectors,axis=1),1,atol=1e-4):
        raise ValueError("Invalid normalized training vectors")
    ivf=faiss.IndexIVFFlat(faiss.IndexFlatIP(d),d,nlist,faiss.METRIC_INNER_PRODUCT)
    ivf.cp.seed=seed
    ivf.cp.spherical=True
    ivf.cp.max_points_per_centroid=max(256,(train_size+nlist-1)//nlist)
    t=perf_counter()
    ivf.train(vectors)
    train_seconds=perf_counter()-t
    del vectors
    t=perf_counter()
    for start in range(0,n,batch):
        size=min(batch,n-start)
        v=flat.reconstruct_n(start,size)
        if not np.isfinite(v).all() or not np.allclose(np.linalg.norm(v,axis=1),1,atol=1e-4):
            raise ValueError("Invalid source vectors")
        ivf.add_with_ids(v,ids[start:start+size])
    if not ivf.is_trained or ivf.ntotal!=n:
        raise RuntimeError("Incomplete IVF index")
    return ivf,{"train_seconds":train_seconds,"add_seconds":perf_counter()-t}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path,default=Path("data/indexes/faiss/minilm_e2_flatip.faiss"))
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--nlist",type=int,default=4096)
    p.add_argument("--train-size",type=int,default=200000)
    p.add_argument("--batch",type=int,default=50000)
    p.add_argument("--threads",type=int,default=16)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--execute",action="store_true")
    a=p.parse_args()
    if min(a.nlist,a.train_size,a.batch,a.threads)<1 or a.train_size<39*a.nlist or a.seed<0 or a.seed>=2**31:
        p.error("Invalid build configuration")
    if a.source.resolve()==a.output.resolve() or a.output.exists():
        p.error("Use a new output directory")
    plan={"source":str(a.source),"nlist":a.nlist,"train_size":a.train_size,"batch":a.batch,"threads":a.threads,"seed":a.seed}
    print(json.dumps(plan,indent=2))
    if not a.execute:
        return
    import faiss
    meta=json.loads(a.source.with_suffix(".json").read_text())
    if meta["index_type"]!="IndexIDMap2(IndexFlatIP)" or not meta["normalize_embeddings"]:
        raise ValueError("Unexpected source metadata")
    source_hash=digest(a.source)
    source=faiss.read_index(str(a.source))
    if source.ntotal!=meta["document_count"] or source.d!=meta["embedding_dim"]:
        raise ValueError("Source metadata mismatch")
    a.output.mkdir(parents=True,exist_ok=False)
    ivf,times=build(source,a.nlist,a.train_size,a.seed,a.batch,a.threads)
    path=a.output/"index.faiss"
    faiss.write_index(ivf,str(path))
    if digest(a.source)!=source_hash:
        raise ValueError("Source changed during build")
    report={**plan,**times,"source_sha256":source_hash,"source_metadata":meta,
            "index_sha256":digest(path),"index_bytes":path.stat().st_size,
            "index_type":"IndexIVFFlat","metric":"inner_product","document_count":ivf.ntotal,
            "embedding_dim":ivf.d,"faiss_version":faiss.__version__}
    (a.output/"manifest.json").write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))

if __name__=="__main__":
    main()
