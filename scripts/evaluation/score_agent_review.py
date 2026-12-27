"""Aggregate blind assessments from summarize_agent.py review.jsonl.

Fill the review fields independently before calling this tool. Missing labels
are not counted as false; denominators and unanswered cases are explicit.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path
from statistics import mean

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.evaluation.summarize_agent import load_run

FIELDS = ("answer_correct","faithful","citation_precision","citation_recall","abstention_correct")


def read_scores(path):
    scores={}
    for line in Path(path).read_text().splitlines():
        if not line.strip():
            continue
        item=json.loads(line)
        rid=item["review_id"]
        if rid in scores:
            raise ValueError("Duplicate review ID")
        values={}
        for key in FIELDS:
            v=item.get(key)
            if v is not None:
                if key in ("answer_correct","faithful","abstention_correct"):
                    if type(v) is not bool:
                        raise ValueError(f"{key} must be boolean or null")
                elif type(v) not in (float,int) or not 0<=v<=1:
                    raise ValueError(f"{key} must be 0..1 or null")
            values[key]=v
        scores[rid]=values
    return scores


def aggregate(manifest,rows,scores):
    groups={g:[] for g in manifest["groups"]}
    known=set()
    for row in rows:
        labels={}
        if row["status"]=="ok":
            rid=hashlib.sha256(json.dumps([manifest["run_id"],row["group"],row["case"]["case_id"],row["repeat"]]).encode()).hexdigest()[:24]
            known.add(rid)
            labels=scores.get(rid,{})
        groups[row["group"]].append((row,labels))
    if scores.keys()-known:
        raise ValueError("Review IDs do not belong to this run")
    result={}
    for group,pairs in groups.items():
        ok=[(r,s) for r,s in pairs if r["status"]=="ok"]
        answered=[(r,s) for r,s in ok if not r["result"]["answer"]["insufficient_evidence"]]
        out={"requests":len(pairs),"http_success":len(ok),"answered":len(answered)}
        for key in FIELDS:
            eligible=ok if key=="abstention_correct" else answered
            if key=="citation_precision":
                eligible=[(r,s) for r,s in eligible if r["result"].get("cited_evidence")]
            values=[s[key] for _,s in eligible if s.get(key) is not None]
            out[key]={"mean":mean(values) if values else None,"reviewed":len(values),
                      "eligible":len(eligible)}
        # Task success: answered correctly or correctly abstained. Unknown
        # review labels stay unknown; transport/HTTP failures count as failures.
        known_outcomes=[]
        for r,s in pairs:
            if r["status"]!="ok":
                known_outcomes.append(False)
            elif r["result"]["answer"]["insufficient_evidence"]:
                if s.get("abstention_correct") is not None:
                    known_outcomes.append(s["abstention_correct"])
            elif s.get("answer_correct") is not None:
                known_outcomes.append(s["answer_correct"])
        out["task_success"]={"mean":mean(known_outcomes) if len(known_outcomes)==len(pairs) else None,
                             "known":len(known_outcomes),"eligible":len(pairs),
                             "correct":sum(known_outcomes)}
        result[group]=out
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run",type=Path,required=True)
    p.add_argument("--review",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    m,rows=load_run(a.run)
    result=aggregate(m,rows,read_scores(a.review))
    with a.output.open("x") as f:
        json.dump(result,f,indent=2,allow_nan=False)
    print(json.dumps(result,indent=2))


if __name__=="__main__":
    main()
