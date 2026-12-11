"""Freeze explicit query/qrels files after checking known training/selection overlap."""
import argparse
import hashlib
import json
import random
import unicodedata
from pathlib import Path


def digest(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda:f.read(8*1024*1024),b""):
            h.update(b)
    return h.hexdigest()


def normalize(s):
    return " ".join(unicodedata.normalize("NFKC",s).casefold().split())


def queries(path):
    result={}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        q,t=line.split("\t",1)
        q=int(q)
        if q<0 or q in result or not normalize(t):
            raise ValueError("Invalid or duplicate query")
        result[q]=t
    return result


def qrels(path):
    result={}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        q,_,p,r=line.split()
        q,p,r=map(int,(q,p,r))
        if min(q,p,r)<0:
            raise ValueError("Invalid qrels")
        labels=result.setdefault(q,{})
        if p in labels and labels[p]!=r:
            raise ValueError("Conflicting label")
        labels[p]=r
    return result


def select(source,labels,excluded,count,seed):
    ids=set()
    texts=set()
    for group in excluded:
        ids.update(group)
        texts.update(normalize(t) for t in group.values())
    eligible=[]
    seen=set()
    for q in sorted(labels):
        if q not in source:
            raise ValueError("Qrels query missing")
        t=normalize(source[q])
        if q not in ids and t not in texts and t not in seen and any(v>0 for v in labels[q].values()):
            eligible.append(q)
            seen.add(t)
    if count is not None:
        if not 1<=count<=len(eligible):
            raise ValueError("Insufficient eligible queries")
        eligible=sorted(random.Random(seed).sample(eligible,count))
    if not eligible:
        raise ValueError("No eligible queries")
    return eligible


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--queries",type=Path,required=True)
    p.add_argument("--qrels",type=Path,required=True)
    p.add_argument("--exclude",type=Path,nargs="+",required=True,help="All known training and model-selection query TSVs")
    p.add_argument("--count",type=int)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    source=queries(a.queries)
    labels=qrels(a.qrels)
    ids=select(source,labels,[queries(x) for x in a.exclude],a.count,a.seed)
    a.output.mkdir(parents=True,exist_ok=False)
    qp=a.output/"queries.tsv"
    rp=a.output/"qrels.tsv"
    qp.write_text("".join(f"{q}\t{source[q]}\n" for q in ids),encoding="utf-8")
    rp.write_text("".join(f"{q}\t0\t{pid}\t{grade}\n" for q in ids for pid,grade in sorted(labels[q].items())),encoding="utf-8")
    m={"query_count":len(ids),"seed":a.seed,"source_queries_sha256":digest(a.queries),"source_qrels_sha256":digest(a.qrels),
       "excluded":[{"path":str(x),"sha256":digest(x)} for x in a.exclude],
       "queries_sha256":digest(qp),"qrels_sha256":digest(rp),
       "status":"nonoverlap_with_supplied_files_only",
       "limitations":"Exact normalized text/ID exclusion only; caller must audit all training/selection sources and pretrained model exposure; not proof of unseen queries."}
    (a.output/"manifest.json").write_text(json.dumps(m,indent=2),encoding="utf-8")
    print(json.dumps(m,indent=2))


if __name__=="__main__":
    main()
