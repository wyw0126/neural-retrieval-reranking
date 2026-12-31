"""SSE uses the same durable turn and auth contracts as synchronous messaging."""
import json
import os
import time
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

from test_conversation_api import sqlite_app, register, login, create, send, config
from test_agent_api import LLM, Search
from app.llm.exceptions import LLMRequestError


def stream(c, headers, sid, key="key1", query="ML"):
    return c.post(f"/sessions/{sid}/messages/stream",
                  headers={**headers, "Idempotency-Key":key}, json={"query":query})


def events(response):
    assert response.status_code == 200, response.text
    assert response.headers["content-type"].startswith("text/event-stream")
    assert response.headers["cache-control"] == "no-store"
    result = []
    for block in response.text.split("\n\n"):
        if block.startswith("event: "):
            event, data = block.split("\n", 1)
            result.append((event[7:], json.loads(data[6:])))
    return result


def status(c, headers, sid, key="key1"):
    return c.get(f"/sessions/{sid}/messages/{key}/status", headers=headers)


def test_stream_stage_order_persistence_replay_and_isolation(sqlite_app):
    app, engine = sqlite_app(business_stream_enabled=True, agent_router_enabled=False,
                             agent_rewrite_enabled=False, agent_grader_enabled=False,
                             agent_iterative_enabled=False, rag_semantic_validation=False)
    with TestClient(app) as c:
        register(c)
        a = login(c)
        register(c, "bob")
        b = login(c, "bob")
        sid = create(c, a)
        assert stream(c,b,sid).status_code == 404
        assert status(c,b,sid).status_code == 404
        assert status(c,a,sid).status_code == 404
        assert c.post(f"/sessions/{sid}/messages/stream",headers=a,json={"query":"ML"}).status_code == 422
        first = events(stream(c,a,sid))
        assert first[0][0] == "stream_open" and first[-1][0] == "done"
        stages = [d for kind,d in first if kind=="stage"]
        assert [d["sequence"] for d in stages] == sorted(d["sequence"] for d in stages)
        completed = [d["stage"] for d in stages if d["state"]=="completed"]
        for name in ("claim","resolve","retrieve","context","generate","validate","persist"):
            assert name in completed
        assert completed[-1] == "persist"
        assert "ML learns patterns" not in json.dumps(first[:-1])
        pair = first[-1][1]["turn"]
        assert status(c,a,sid).json() == {"request_id":"key1","status":"completed","turn":pair}
        assert send(c,a,sid).json() == pair
        replay = events(stream(c,a,sid))
        assert replay[-1][1]["turn"] == pair
        assert any(d.get("stage")=="replay" for k,d in replay if k=="stage")
        assert len(engine.calls) == 1
        conflict = events(stream(c,a,sid,query="different"))[-1]
        assert conflict[0] == "error" and conflict[1]["http_status"] == 409
        assert len(engine.calls) == 1


def test_stream_disabled_by_default(sqlite_app):
    app, _ = sqlite_app()
    with TestClient(app) as c:
        register(c)
        a = login(c)
        sid = create(c,a)
        assert stream(c,a,sid).status_code == 503
        assert status(c,a,sid).status_code == 404


def test_stream_timeout_pending_then_status_completion(sqlite_app):
    app, engine = sqlite_app(LLM(delay=1.0), business_stream_enabled=True,
                             agent_request_timeout=.40, agent_max_concurrent_requests=1,
                             agent_router_enabled=False, agent_rewrite_enabled=False,
                             agent_grader_enabled=False, agent_iterative_enabled=False,
                             rag_semantic_validation=False)
    with TestClient(app) as c:
        register(c)
        a = login(c)
        sid = create(c,a)
        other = create(c,a)
        terminal = events(stream(c,a,sid))[-1]
        assert terminal[0] == "error" and terminal[1]["http_status"] == 504
        assert terminal[1]["error"]["code"] == "AGENT_TIMEOUT"
        assert status(c,a,sid).json()["status"] == "pending"
        assert stream(c,a,other).status_code == 429
        limit = time.monotonic()+4
        while time.monotonic() < limit:
            current = status(c,a,sid).json()
            if current["status"] == "completed":
                break
            time.sleep(.05)
        assert current["status"] == "completed"
        assert events(stream(c,a,sid))[-1][1]["turn"] == current["turn"]
        assert len(engine.calls) == 1


def test_stream_failed_no_done_and_no_reexecution(sqlite_app):
    app, engine = sqlite_app(LLM(error=LLMRequestError()), business_stream_enabled=True,
                             agent_router_enabled=False, agent_rewrite_enabled=False,
                             agent_grader_enabled=False, agent_iterative_enabled=False,
                             rag_semantic_validation=False)
    with TestClient(app) as c:
        register(c)
        a = login(c)
        sid = create(c,a)
        failure = events(stream(c,a,sid))
        assert failure[-1][0] == "error" and failure[-1][1]["http_status"] == 502
        assert not any(kind=="done" for kind,_ in failure)
        assert status(c,a,sid).json()["status"] == "failed"
        assert events(stream(c,a,sid))[-1][1]["http_status"] == 409
        assert len(engine.calls) == 1


def test_private_stream_provenance(sqlite_app):
    from test_knowledge_api import make_base
    from test_knowledge_agent import indexed, private_session
    from test_knowledge_search import install_encoder
    app, engine = sqlite_app(knowledge_enabled=True, business_stream_enabled=True,
                             agent_router_enabled=False, agent_rewrite_enabled=False,
                             agent_grader_enabled=False, agent_iterative_enabled=False,
                             rag_semantic_validation=False)
    install_encoder(engine)
    with TestClient(app) as c:
        register(c)
        a = login(c)
        bid = make_base(c,a)
        doc, _ = indexed(c,a,bid,b"ML learns patterns from data. PRIVATE")
        sid = private_session(c,a,bid).json()["id"]
        parts = events(stream(c,a,sid))
        assert parts[-1][0] == "done"
        cite = parts[-1][1]["turn"]["assistant"]["details"]["cited_evidence"][0]
        assert cite["document_id"] == doc["id"] and cite["knowledge_base_id"] == bid
        assert "PRIVATE" not in json.dumps(parts[:-1])
        assert not engine.calls


@pytest.mark.skipif(not os.getenv("TEST_BUSINESS_DATABASE_URL"),
                    reason="requires explicitly provisioned disposable PostgreSQL database")
def test_postgres_stream_status_restart(monkeypatch):
    from alembic import command
    from alembic.config import Config
    from app.main import create_app
    url = os.environ["TEST_BUSINESS_DATABASE_URL"]
    monkeypatch.setenv("BUSINESS_DATABASE_URL", url)
    monkeypatch.setenv("BUSINESS_ENABLED", "false")
    monkeypatch.setenv("KNOWLEDGE_ENABLED", "false")
    monkeypatch.setenv("KNOWLEDGE_ASYNC_INDEXING_ENABLED", "false")
    command.upgrade(Config("alembic.ini"), "head")
    settings = config(business_stream_enabled=True, knowledge_enabled=False,
        business_database_url=url, agent_postgres_dsn=url.replace("postgresql+psycopg://","postgresql://"),
        agent_router_enabled=False,agent_rewrite_enabled=False,agent_grader_enabled=False,
        agent_iterative_enabled=False,rag_semantic_validation=False)
    def make():
        e = Search()
        return create_app(settings,engine_factory=lambda _:e,llm_factory=lambda _:LLM()), e
    app, engine = make()
    uid = uuid4().hex
    with TestClient(app) as c:
        register(c,uid)
        a = login(c,uid)
        sid = create(c,a)
        first = events(stream(c,a,sid))[-1]
        assert first[0] == "done"
        pair = first[1]["turn"]
    app2, engine2 = make()
    with TestClient(app2) as c:
        assert status(c,a,sid).json()["turn"] == pair
        assert events(stream(c,a,sid))[-1][1]["turn"] == pair
        assert not engine2.calls
        assert c.delete(f"/sessions/{sid}",headers=a).status_code == 204


def test_guarded_jwt_identity_shared_by_sync_and_stream(sqlite_app):
    app, engine = sqlite_app(
        business_stream_enabled=True, business_security_enabled=True,
        business_auth_burst=10, business_auth_global_burst=20,
        business_user_burst=10, business_compute_burst=1,
        business_compute_rate_per_minute=1,
        agent_router_enabled=False, agent_rewrite_enabled=False,
        agent_grader_enabled=False, agent_iterative_enabled=False,
        rag_semantic_validation=False,
    )
    with TestClient(app) as c:
        register(c)
        a = login(c)
        register(c, "bob")
        b = login(c, "bob")
        sid = create(c, a)
        other = create(c, b)
        assert events(stream(c, a, sid))[-1][0] == "done"
        # Re-login cannot reset the per-user bucket; both transports share it.
        a2 = login(c)
        limited = send(c, a2, sid, key="new")
        assert limited.status_code == 429
        assert limited.json()["code"] == "BUSINESS_RATE_LIMITED"
        assert int(limited.headers["Retry-After"]) >= 1
        assert status(c, a, sid, "new").status_code == 404
        assert status(c, b, sid).status_code == 404
        assert send(c, b, other).status_code == 200
        assert len(engine.calls) == 2
