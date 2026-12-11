"""Compare complete full-corpus runs on the same query labels."""
import argparse
import json
import math
from pathlib import Path
from statistics import mean
from scripts.evaluation.freeze_retrieval_split import digest
from scripts.evaluation.summarize_rerankers import interval, METRICS


def load(path):
    m=json.loads((path/"report.json").read_text())
    rp=path/"rankings.jsonl"
    if digest(rp)!=m["rankings_sha256"]:
        raise ValueError("Ranking hash mismatch")
    rows={}
    for line in rp.read_text().splitlines():
        r=json.loads(line)
        if r["qid"] in rows:
            raise ValueError("Duplicate query")
        pids=[x["pid"] for x in r["retrieved"]]
        if len(pids)>100 or len(set(pids))!=len(pids) or (m["kind"]=="dense" and len(pids)!=100):
            raise ValueError("Invalid ranking")
        if any(not 0<=r["metrics"][k]<=1 for k in METRICS):
            raise ValueError("Invalid metric")
        rows[r["qid"]]=r["metrics"]
    if not rows or len(rows)!=m["query_count"]:
        raise ValueError("Incomplete run")
    for k in METRICS:
        if not math.isclose(mean(r[k] for r in rows.values()),m["metrics"][k],abs_tol=1e-10):
            raise ValueError("Aggregate mismatch")
    return m,rows


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs",nargs="+",type=Path,required=True)
    p.add_argument("--reference",default="E2")
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    runs={}
    for path in a.runs:
        m,r=load(path)
        if m["group"] in runs:
            raise ValueError("Duplicate group")
        runs[m["group"]]=(m,r)
    base,br=runs[a.reference]
    output={}
    for g,(m,r) in runs.items():
        if r.keys()!=br.keys() or any(m[k]!=base[k] for k in ("queries_sha256","qrels_sha256","collection_sha256","corpus_count","top_k","query_count")) or m.get("split_manifest_sha256")!=base.get("split_manifest_sha256"):
            raise ValueError("Incompatible run")
        output[g]={"report":m,"paired_vs_reference":{k:interval([r[q][k]-br[q][k] for q in sorted(br)]) for k in METRICS}}
    a.output.parent.mkdir(parents=True,exist_ok=True)
    with a.output.open("x") as f:
        json.dump({"reference":a.reference,"groups":output,"limitations":["Qrels incomplete; intervals descriptive.","Batch dense and per-query BM25 timings not directly comparable.","Legacy index provenance is not cryptographic corpus linkage."]},f,indent=2,allow_nan=False)


if __name__=="__main__":
    main()
