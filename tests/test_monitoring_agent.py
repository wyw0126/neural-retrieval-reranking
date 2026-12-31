"""Integration with the existing fake Agent/LLM and real HTTP/SSE lifecycle."""
import time

import pytest
pytest.importorskip("prometheus_client")

from fastapi.testclient import TestClient
from test_agent_api import make, LLM, chat
from test_conversation_api import sqlite_app, register, login, create
from test_conversation_sse import stream, events, status
from test_monitoring import TOKEN

HEADERS = {"Authorization":"Bearer "+TOKEN}


def value(app, name, labels=None):
    return app.state.metrics.registry.get_sample_value(name, labels or {})


def test_actual_agent_task_outlives_http_timeout():
    app, search, _ = make(LLM(delay=1.0), agent_request_timeout=.4,
                         agent_max_concurrent_requests=1,
                         metrics_enabled=True, metrics_token=TOKEN)
    with TestClient(app) as client:
        assert chat(client).status_code == 504
        assert value(app,"nrr_work_active",{"pool":"agent"}) == 1
        assert chat(client,thread="other").status_code == 429
        assert value(app,"nrr_work_rejected_total",{"pool":"agent"}) == 1
        deadline = time.monotonic()+5
        while time.monotonic()<deadline and value(app,"nrr_work_active",{"pool":"agent"}) != 0:
            time.sleep(.05)
        assert value(app,"nrr_work_active",{"pool":"agent"}) == 0
        assert value(app,"nrr_work_duration_seconds_count",{"pool":"agent","outcome":"success"}) == 1
        assert value(app,"nrr_agent_node_duration_seconds_count",{"node":"generate","outcome":"success"}) == 1
        assert value(app,"nrr_api_errors_total",{"code":"AGENT_TIMEOUT","status":"504"}) == 1
        assert len(search.calls) == 1


def test_stream_timeout_is_not_http_failure(sqlite_app):
    app, _ = sqlite_app(LLM(delay=1.0), metrics_enabled=True, metrics_token=TOKEN,
                         business_stream_enabled=True, agent_request_timeout=.4,
                         agent_router_enabled=False,agent_rewrite_enabled=False,
                         agent_grader_enabled=False,agent_iterative_enabled=False,
                         rag_semantic_validation=False)
    with TestClient(app) as client:
        register(client)
        a = login(client)
        sid = create(client,a)
        parts = events(stream(client,a,sid))
        assert parts[-1][0] == "error" and parts[-1][1]["http_status"] == 504
        assert value(app,"nrr_sse_streams_total",{"outcome":"error"}) == 1
        assert value(app,"nrr_http_requests_total",{"method":"POST","route":"/sessions/{session_id}/messages/stream","status":"200"}) == 1
        deadline = time.monotonic()+5
        while time.monotonic()<deadline and status(client,a,sid).json()["status"] != "completed":
            time.sleep(.05)
        assert status(client,a,sid).json()["status"] == "completed"
        scrape = client.get("/metrics",headers=HEADERS)
        assert scrape.status_code == 200 and sid not in scrape.text and TOKEN not in scrape.text


def test_queue_sampling_and_retry_metrics(sqlite_app, monkeypatch):
    from test_knowledge_jobs import OPTIONS, wait_job
    from test_knowledge_api import BASE, make_base, upload
    from test_knowledge_search import install_encoder
    from app.observability import queue
    original_loop = queue.sample_loop
    async def fast_loop(factory, metrics, stop):
        await original_loop(factory, metrics, stop, interval=.05)
    monkeypatch.setattr(queue, "sample_loop", fast_loop)
    app, engine = sqlite_app(**OPTIONS, metrics_enabled=True, metrics_token=TOKEN)
    install_encoder(engine)
    original = engine.encode_knowledge_document
    attempts = []
    def encode(source):
        attempts.append(1)
        if len(attempts) == 1:
            raise RuntimeError("private-data")
        return original(source)
    engine.encode_knowledge_document = encode
    with TestClient(app) as client:
        register(client)
        a = login(client)
        bid = make_base(client,a)
        doc = upload(client,a,bid,b"apple private test").json()
        path = f"{BASE}/{bid}/documents/{doc['id']}"
        wait_job(client,a,path,"succeeded")
        deadline = time.monotonic()+5
        while time.monotonic()<deadline and value(app,"nrr_index_jobs",{"status":"succeeded"}) != 1:
            time.sleep(.05)
        assert value(app,"nrr_index_jobs",{"status":"succeeded"}) == 1
        assert value(app,"nrr_index_job_snapshot_ok") == 1
        assert value(app,"nrr_index_job_transitions_total",{"outcome":"retry_scheduled"}) == 1
        assert value(app,"nrr_index_job_transitions_total",{"outcome":"claimed"}) == 2
        assert value(app,"nrr_index_job_transitions_total",{"outcome":"succeeded"}) == 1
        scrape = client.get("/metrics",headers=HEADERS).text
        assert "private test" not in scrape and bid not in scrape and doc["id"] not in scrape
