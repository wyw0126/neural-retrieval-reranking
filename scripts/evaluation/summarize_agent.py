"""Strict complete-run summary, paired deltas and blinded review export."""
import argparse
import hashlib
import json
import math
import random
from collections import Counter
from pathlib import Path
from statistics import mean


def avg(xs):
    return mean(xs) if xs else None


def ratio(a,b):
    return a/b if b else None


def distribution(xs):
    values=sorted(xs)
    def p(q):
        return values[max(0,math.ceil(q*len(values))-1)] if values else None
    return dict(n=len(values),mean=avg(values),p50=p(.5),p95=p(.95),p99=p(.99))


def token_total(d):
    parts=[(d[k+"_usage"],d[k+"_attempts"]) for k in ("router","rewrite","grader","retry","judge")]
    parts += [(d["usage"],d["attempts"]),(d["memory"]["resolution_usage"],d["memory"]["resolution_attempts"])]
    parts.append((d.get("citation_repair_usage"),d.get("citation_repair_attempts",0)))
    if any(u is None and a>0 for u,a in parts):
        return None
    return sum(u["total_tokens"] if u is not None else 0 for u,a in parts)


def hit(row):
    gold=set(row["case"]["gold_passage_ids"])
    return bool(gold & {e["passage_id"] for e in row["result"]["evidence"]})


def stage_metrics(rows):
    values={}
    def record(name, ids, gold):
        if ids is not None:
            values.setdefault(name,[]).append(len(set(ids)&gold)/len(gold))
    for row in rows:
        if row["status"]!="ok" or not row["case"]["gold_passage_ids"]:
            continue
        gold=set(row["case"]["gold_passage_ids"])
        d=row["result"]
        runs=d["retrieval_runs"]
        rounds=d.get("evidence_rounds",[])
        if not runs or not rounds:
            continue
        # Initial round may contain multiple search runs. Its end is inferred
        # from the first context snapshot's explicitly recorded run count.
        initial=runs[:rounds[0]["run_count"]] if "run_count" in rounds[0] else runs[:1]
        for name,subset in (("initial",initial),("all",runs)):
            for key,label in (("dense_candidate_ids","dense_union"),("ranked_result_ids","ranked_union")):
                if subset and all(r.get(key) is not None for r in subset):
                    record(name+"_"+label+"_recall", [pid for r in subset for pid in r[key]],gold)
        for name,round_ in (("initial",rounds[0]),("final",rounds[-1])):
            record(name+"_fusion_recall",round_["fusion_result_ids"],gold)
            record(name+"_context_recall",round_["context_evidence_ids"],gold)
        values.setdefault("retry_context_recall_gain",[]).append(
            (len(set(rounds[-1]["context_evidence_ids"])&gold)-len(set(rounds[0]["context_evidence_ids"])&gold))/len(gold))
    return {k:{"mean":avg(v),"n":len(v)} for k,v in values.items()}


def retention_metrics(rows):
    transitions=[]
    protected=[]
    initial_final=[]
    retry_requests=0
    for row in rows:
        if row["status"]!="ok":
            continue
        rounds=row["result"].get("evidence_rounds",[])
        if len(rounds)<2:
            continue
        retry_requests+=1
        initial=set(rounds[0]["context_evidence_ids"])
        final=set(rounds[-1]["context_evidence_ids"])
        if initial:
            initial_final.append(len(initial&final)/len(initial))
        for a,b in zip(rounds,rounds[1:]):
            previous=set(a["context_evidence_ids"])
            current=set(b["context_evidence_ids"])
            if previous:
                transitions.append(len(previous&current)/len(previous))
            requested=set(b.get("protected_passage_ids",[]))
            if requested:
                protected.append(len(requested&current)/len(requested))
    return dict(retry_requests=retry_requests,transition_retention=distribution(transitions),
                initial_final_retention=distribution(initial_final),
                protected_retention=distribution(protected))


def metrics(rows):
    ok=[r for r in rows if r["status"]=="ok"]
    positives=[r for r in rows if r["case"]["expected_answerable"]]
    negatives=[r for r in rows if not r["case"]["expected_answerable"]]
    gold=[r for r in ok if r["case"]["gold_passage_ids"]]
    tokens=[token_total(r["result"]) for r in ok]
    answered=[r for r in ok if r["result"]["answer_mode"]=="grounded_rag" and not r["result"]["answer"]["insufficient_evidence"]]
    def refused(r):
        return r["status"]=="ok" and r["result"]["answer"]["insufficient_evidence"]
    stages={}
    for r in ok:
        for e in r["result"]["trace"]:
            stages.setdefault(e["node"],[]).append(e["elapsed_ms"])
    return dict(requests=len(rows),successes=len(ok),success_rate=ratio(len(ok),len(rows)),
        citation_first_pass_failures=sum(r["result"].get("citation_first_pass_valid") is False for r in ok),
        citation_repair_status=dict(Counter(r["result"].get("citation_repair_status","unrecorded") for r in ok)),
        citation_error_codes=dict(Counter(r["result"]["citation_error_code"] for r in ok if r["result"].get("citation_error_code"))),
        citation_induced_refusals=sum(r["result"]["refusal_reason"]=="citation_repair_failed" for r in ok),
        errors=dict(Counter(r.get("error_code","UNKNOWN") for r in rows if r["status"]!="ok")),
        grounded_answer_rate_all=ratio(len(answered),len(rows)),
        proxy_false_refusal_rate_all=ratio(sum(refused(r) for r in positives),len(positives)),
        synthetic_refusal_rate_all=ratio(sum(refused(r) for r in negatives),len(negatives)),
        stage_metrics=stage_metrics(rows),retention_metrics=retention_metrics(rows),
        gold_successes=len(gold),evidence_hit_qrels=avg([hit(r) for r in gold]),
        evidence_recall_qrels=avg([len(set(r["case"]["gold_passage_ids"]) & {e["passage_id"] for e in r["result"]["evidence"]})/len(r["case"]["gold_passage_ids"]) for r in gold]),
        cited_qrels_hit=avg([bool(set(r["case"]["gold_passage_ids"]) & {e["passage_id"] for e in r["result"]["cited_evidence"]}) for r in gold]),
        client_ms_all=distribution([r["client_ms"] for r in rows]),
        client_ms_success=distribution([r["client_ms"] for r in ok]),
        agent_ms=distribution([r["result"]["total_ms"] for r in ok]),
        conversation_ms=distribution([r["result"]["conversation_total_ms"] for r in ok]),
        token_usage=distribution([v for v in tokens if v is not None]),
        token_unknown_successes=sum(v is None for v in tokens),
        initial_query_count=distribution([r["result"]["evidence_rounds"][0]["run_count"] for r in ok if r["result"].get("evidence_rounds")]),
        tool_calls=distribution([len(r["result"]["tool_calls"]) for r in ok]),
        retry_rounds=distribution([r["result"]["retry_count"] for r in ok]),
        routes=dict(Counter(r["result"]["route"] for r in ok)),
        node_invocation_ms={k:distribution(v) for k,v in stages.items()})


def load_run(path):
    path=Path(path)
    m=json.loads((path/"manifest.json").read_text())
    complete=json.loads((path/"complete.json").read_text())
    rows=[json.loads(l) for l in (path/"rows.jsonl").read_text().splitlines() if l.strip()]
    expected={(g,c,i) for g in m["groups"] for c in m["case_ids"] for i in range(m["repeat"])}
    keys=[(r["group"],r["case"]["case_id"],r["repeat"]) for r in rows]
    if len(keys)!=len(set(keys)) or set(keys)!=expected or len(rows)!=m["expected_requests"] or complete["requests"]!=len(rows):
        raise ValueError("Incomplete or duplicate run")
    cases={}
    for r in rows:
        c=r["case"]
        if cases.setdefault(c["case_id"],c)!=c or r["status"] not in ("ok","error"):
            raise ValueError("Inconsistent case or status")
    return m,rows


def paired(rows,left,right):
    a={(r["case"]["case_id"],r["repeat"]):r for r in rows if r["group"]==left}
    b={(r["case"]["case_id"],r["repeat"]):r for r in rows if r["group"]==right}
    keys=a.keys() & b.keys()
    both=[(a[k],b[k]) for k in sorted(keys) if a[k]["status"]==b[k]["status"]=="ok"]
    gold=[(x,y) for x,y in both if x["case"]["gold_passage_ids"]]
    return dict(pairs=len(keys),both_success=len(both),gold_both_success=len(gold),
        success_delta_all=avg([int(b[k]["status"]=="ok")-int(a[k]["status"]=="ok") for k in keys]),
        client_ms_delta_both_success=distribution([y["client_ms"]-x["client_ms"] for x,y in both]),
        evidence_hit_delta_qrels=avg([int(hit(y))-int(hit(x)) for x,y in gold]))


def review_items(rows,run_id):
    items=[]
    for r in rows:
        if r["status"]!="ok":
            continue
        d=r["result"]
        rid=hashlib.sha256(json.dumps([run_id,r["group"],r["case"]["case_id"],r["repeat"]]).encode()).hexdigest()[:24]
        items.append(dict(review_id=rid,query=r["case"]["query"],reference_answer=r["case"].get("reference_answer"),
            answer=d["answer"],evidence=d["evidence"],cited_evidence=d["cited_evidence"],
            answer_correct=None,faithful=None,citation_precision=None,citation_recall=None,abstention_correct=None))
    random.Random(42).shuffle(items)
    return items


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    m,rows=load_run(a.run)
    groups=list(m["groups"])
    result=dict(manifest=m,groups={g:metrics([r for r in rows if r["group"]==g]) for g in groups},
        paired={f"{x}_to_{y}":paired(rows,x,y) for x,y in [("A0","A1"),("A1","A2"),("A2","A3"),("A3","A4"),("A4","A5"),("A1","A4"),("B0","B1"),("B1","B2"),("B2","B3"),("B3","B4"),("B4","B5"),("B1","B5"),("C0","C1"),("B1","C1")] if x in groups and y in groups},
        limitations=["Qrels are incomplete relevance labels, not QA correctness or entailment labels.",
        "Synthetic abstention cases do not prove corpus absence.",
        "Success-only paired metrics can be selection biased; failures are reported separately.",
        "Token totals exclude unknown failed requests; null usage is not zero.",
        "Fresh threads measure single-turn behavior only; multi-turn memory needs a separate protocol.",
        "Server experiment label is operator supplied; client commit is not proof of server version.",
        "No significance test or independent correctness score is inferred from these proxies."])
    a.output.mkdir(parents=True,exist_ok=False)
    (a.output/"summary.json").write_text(json.dumps(result,indent=2,allow_nan=False),encoding="utf-8")
    with (a.output/"review.jsonl").open("x",encoding="utf-8") as f:
        for item in review_items(rows,m["run_id"]):
            f.write(json.dumps(item,ensure_ascii=False)+"\n")
    print(json.dumps(result["groups"],indent=2,allow_nan=False))


if __name__=="__main__":
    main()
