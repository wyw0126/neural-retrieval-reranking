"""Compare matched online quality reports; no model or HTTP calls."""
import argparse
import json
from pathlib import Path
from statistics import mean
from scripts.evaluation.freeze_retrieval_split import digest
from scripts.evaluation.summarize_rerankers import interval

def load(path):
    m=json.loads((path/"report.json").read_text())
    f=path/"rows.jsonl"
    if digest(f)!=m["rows_sha256"]:
        raise ValueError("Row hash mismatch")
    rows=[json.loads(line) for line in f.read_text().splitlines()]
    if [r["qid"] for r in rows]!=m["query_ids"] or len(set(m["query_ids"]))!=len(rows):
        raise ValueError("Invalid query identity")
    return m,rows

def compare(a,b):
    x,ar=a
    y,br=b
    if x["models"]["faiss_index_type"]!="flat" or y["models"]["faiss_index_type"]!="ivf_flat":
        raise ValueError("Expected flat then IVF")
    if any(x[k]!=y[k] for k in ("queries_sha256","qrels_sha256","query_ids","seed")):
        raise ValueError("Different query workload")
    if any(x["models"][k]!=y["models"][k] for k in x["models"] if k not in ("faiss_index_type","faiss_nprobe","faiss_parallel_mode")):
        raise ValueError("Different model configuration")
    return {"flat":x["metrics"],"ivf":y["metrics"],
        "short_results":{"flat":x["short_results"],"ivf":y["short_results"]},
        "overlap_at_100":mean(len(set(r["dense_ids"])&set(s["dense_ids"]))/100 for r,s in zip(ar,br)),
        "paired_delta":{mode:{k:interval([s[mode][k]-r[mode][k] for r,s in zip(ar,br)]) for k in ar[0][mode]} for mode in ("dense","reranked")},
        "limitations":["Model metadata does not attest reranker weights or server commit; record these separately.","Quality-only comparison; use M5.2.2 Top10 for latency.","Bootstrap intervals descriptive."]}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--flat",type=Path,required=True)
    p.add_argument("--ivf",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    result=compare(load(a.flat),load(a.ivf))
    a.output.parent.mkdir(parents=True,exist_ok=True)
    with a.output.open("x") as f:
        json.dump(result,f,indent=2,allow_nan=False)
    print(json.dumps(result,indent=2))

if __name__=="__main__":
    main()
