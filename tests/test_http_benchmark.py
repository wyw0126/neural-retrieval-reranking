import asyncio
import httpx
from scripts.serving.benchmark_http import run_group, summarize, REQUIRED, workload
import pytest


def test_failure_denominator():
    rows=[{"status":"error","error":"timeout","client_ms":10}]
    r=summarize(rows,2)
    assert r["success_qps"]==0 and r["attempt_qps"]==.5 and r["timeout_rate"]==1
    assert r["latency_success_ms"] is None


def test_workload(tmp_path):
    p=tmp_path/"q.tsv"
    p.write_text("1\tone\n2\ttwo\n3\tthree\n")
    assert workload(p,2,42)==workload(p,2,42)
    with pytest.raises(ValueError):
        workload(p,4,42)


def test_bounded_workers():
    async def run():
        active=peak=0
        async def handler(req):
            nonlocal active,peak
            active+=1
            peak=max(peak,active)
            await asyncio.sleep(.001)
            active-=1
            return httpx.Response(503)
        async with httpx.AsyncClient(base_url="http://localhost",transport=httpx.MockTransport(handler)) as c:
            rows,elapsed=await run_group(c,[(i,"q") for i in range(9)],3,100,10,True,1)
        assert peak==3 and len(rows)==9
        assert all(r["error"]=="http_503" for r in rows)
        assert summarize(rows,elapsed)["errors"]=={"http_503":9}
    asyncio.run(run())


def test_valid_response():
    async def run():
        async def handler(req):
            t=dict.fromkeys(REQUIRED,0.0)
            return httpx.Response(200,headers={"x-request-id":"id","x-process-time-ms":"1"},
                json={"query":"q","use_reranker":False,"requested_retrieve_top_k":1,
                      "requested_result_top_k":1,"candidate_count":1,
                      "results":[{"passage_id":1,"text":"doc","retrieval_score":.5,
                      "rerank_score":None,"retrieval_rank":1,"rank":1}],"timings_ms":t})
        async with httpx.AsyncClient(base_url="http://localhost",transport=httpx.MockTransport(handler)) as c:
            rows,elapsed=await run_group(c,[(1,"q")],1,1,1,False,1)
        assert rows[0]["status"]=="ok"
        assert summarize(rows,elapsed)["success_rate"]==1
    asyncio.run(run())
