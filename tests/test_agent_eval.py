import json
from types import SimpleNamespace
import pytest
from scripts.evaluation.evaluate_agent import GROUPS,plan
from scripts.evaluation.summarize_agent import distribution,token_total,load_run,paired,metrics


def test_paired_plan():
    cases=[SimpleNamespace(case_id=str(i)) for i in range(4)]
    p=list(plan(cases,list(GROUPS),2,42))
    assert len(p)==4*len(GROUPS)*2
    assert [(c.case_id,g,r) for c,g,r in p]==[(c.case_id,g,r) for c,g,r in plan(cases,list(GROUPS),2,42)]
    assert len({(c.case_id,g,r) for c,g,r in p})==4*len(GROUPS)*2


def test_token_unknown():
    d={k+"_usage":None for k in ("router","rewrite","grader","retry","judge")}
    d.update({k+"_attempts":0 for k in ("router","rewrite","grader","retry","judge")})
    d.update(usage={"total_tokens":25},attempts=1,memory={"resolution_usage":None,"resolution_attempts":0})
    assert token_total(d)==25
    d["grader_attempts"]=1
    assert token_total(d) is None


def test_distribution():
    assert distribution([])["p95"] is None
    assert distribution([1,2,3,100])["p95"]==100


def test_failed_requests_count():
    r=dict(case={"expected_answerable":True,"gold_passage_ids":[1]},status="error",client_ms=12,error_code="AGENT_TIMEOUT")
    m=metrics([r])
    assert m["success_rate"]==0 and m["client_ms_all"]["mean"]==12
    assert m["token_usage"]["mean"] is None


def test_pair_failure():
    rows=[dict(group=g,case={"case_id":"a"},repeat=0,status="error") for g in ("A0","A1")]
    p=paired(rows,"A0","A1")
    assert p["pairs"]==1 and p["both_success"]==0 and p["success_delta_all"]==0


def test_missing_or_duplicate(tmp_path):
    (tmp_path/"manifest.json").write_text(json.dumps(dict(groups={"A0":{}},case_ids=["a"],repeat=1,expected_requests=1)))
    (tmp_path/"complete.json").write_text('{"requests":1}')
    (tmp_path/"rows.jsonl").write_text("")
    with pytest.raises(ValueError):
        load_run(tmp_path)
