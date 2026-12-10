"""Plan and optionally execute one-model-at-a-time controlled reranker runs."""
import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
MODELS={
    "E3":"models/ms-marco-MiniLM-L6-v2-cross-encoder",
    "E6A":"checkpoints/e6_a_listwise/checkpoint-300",
    "BGE-L":"models/bge-reranker-large",
    "BGE-M3":"models/bge-reranker-v2-m3",
}


def commands(groups,out,device,batch,length,warmup,split,cache,queries,qrels):
    for group in groups:
        yield [sys.executable,"scripts/evaluation/evaluate_reranker.py",
            "--experiment-id",group,"--reranker",MODELS[group],"--device",device,
            "--top-k","100","--rerank-batch-size",str(batch),"--max-length",str(length),
            "--warmup",str(warmup),"--split",split,"--candidate-cache",str(cache),
            "--queries-file",str(queries),"--qrels-file",str(qrels),
            "--output",str(out/(group+".json")),"--rankings-output",str(out/(group+".jsonl"))]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--groups",nargs="+",choices=list(MODELS),default=list(MODELS))
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--device",default="cuda:0")
    p.add_argument("--batch",type=int,default=64)
    p.add_argument("--length",type=int,default=256)
    p.add_argument("--warmup",type=int,default=5)
    p.add_argument("--split",default="dev.small")
    p.add_argument("--cache",type=Path,default=Path("data/processed/msmarco/E2_dev_small_top100.jsonl"))
    p.add_argument("--queries",type=Path,default=Path("data/raw/msmarco/queries.dev.small.tsv"))
    p.add_argument("--qrels",type=Path,default=Path("data/raw/msmarco/qrels.dev.small.tsv"))
    p.add_argument("--execute",action="store_true",help="Explicit opt-in to actual model inference")
    a=p.parse_args()
    if len(set(a.groups))!=len(a.groups) or min(a.batch,a.length)<1 or a.warmup<0:
        p.error("Invalid configuration")
    if Path.cwd().resolve()!=ROOT:
        p.error("Run from repository root")
    cmds=list(commands(a.groups,a.output,a.device,a.batch,a.length,a.warmup,a.split,a.cache,a.queries,a.qrels))
    print(json.dumps(cmds,indent=2))
    if not a.execute:
        return
    for g in a.groups:
        if not (ROOT/MODELS[g]).is_dir():
            p.error("Missing local model: "+MODELS[g])
    a.output.mkdir(parents=True,exist_ok=False)
    (a.output/"plan.json").write_text(json.dumps(cmds,indent=2))
    for cmd in cmds:
        subprocess.run(cmd,cwd=ROOT,check=True)
    (a.output/"complete.json").write_text(json.dumps({"groups":a.groups}))


if __name__=="__main__":
    main()
