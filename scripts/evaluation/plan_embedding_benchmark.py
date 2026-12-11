"""Print full-corpus benchmark commands; never launch models automatically."""
import argparse
import shlex
import sys
from pathlib import Path

MODELS={
 "B1":("models/all-MiniLM-L6-v2","data/indexes/faiss/minilm_flatip.faiss"),
 "E1":("models/minilm-msmarco-e1","data/indexes/faiss/minilm_e1_flatip.faiss"),
 "E2":("models/minilm-msmarco-e2-hn","data/indexes/faiss/minilm_e2_flatip.faiss"),
 "BGE":("models/bge-small-en-v1.5","data/indexes/faiss/bge_small_en_v15_flatip.faiss")
}


def commands(q,r,out,device,split_manifest=None):
    py=sys.executable
    common=["--queries",str(q),"--qrels",str(r)]
    if split_manifest is not None:
        common+=["--split-manifest",str(split_manifest)]
    yield [py,"scripts/evaluation/evaluate_full_retrieval.py","--group","BM25","--kind","bm25","--index","data/indexes/bm25/msmarco_fts5.db","--output",str(out/"BM25"),*common]
    for g,(model,index) in MODELS.items():
        cmd=[py,"scripts/evaluation/evaluate_full_retrieval.py","--group",g,"--kind","dense","--model",model,"--index",index,"--device",device,"--output",str(out/g),*common]
        if g=="BGE":
            cmd+=["--query-prefix","Represent this sentence for searching relevant passages: "]
        yield cmd


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--queries",type=Path,default=Path("data/raw/msmarco/queries.dev.small.tsv"))
    p.add_argument("--qrels",type=Path,default=Path("data/raw/msmarco/qrels.dev.small.tsv"))
    p.add_argument("--split-manifest",type=Path)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--device",default="cuda:0")
    a=p.parse_args()
    print("# BGE index preparation (only when resources available; do not run now)")
    print(shlex.join([sys.executable,"scripts/indexing/encode_corpus.py","--model",MODELS["BGE"][0],"--output-dir","data/embeddings/bge_small_en_v15","--device",a.device]))
    print(shlex.join([sys.executable,"scripts/indexing/build_faiss_index.py","--embeddings-dir","data/embeddings/bge_small_en_v15","--index-path",MODELS["BGE"][1]]))
    print("# Evaluate independently; verify local historical index paths before running")
    for c in commands(a.queries,a.qrels,a.output,a.device,a.split_manifest):
        print(shlex.join(c))


if __name__=="__main__":
    main()
