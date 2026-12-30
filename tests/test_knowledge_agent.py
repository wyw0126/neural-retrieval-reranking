"""Private session/Agent integration; deterministic LLM and encoder."""
import os
from concurrent.futures import ThreadPoolExecutor
from threading import Event
from uuid import uuid4

import pytest

from test_knowledge_api import BASE, make_base, upload, sqlite_app, register, login, create, send
from test_knowledge_search import install_encoder
from test_agent_api import LLM, Search, HEAD
from app.agent.grader import GradeDecision
from app.agent.iterative import RetryDecision
from app.llm.schemas import ChatResult, TokenUsage


def private_session(c, headers, bid):
    return c.post("/sessions", headers=headers, json={"title":"Private", "knowledge_base_id":bid})


def indexed(c, headers, bid, content):
    doc = upload(c, headers, bid, content).json()
    path = f"{BASE}/{bid}/documents/{doc['id']}"
    assert c.post(path+"/index", headers=headers).status_code == 200
    return doc, path


def test_bound_session_private_provenance_history_and_delete(sqlite_app):
    from fastapi.testclient import TestClient
    app, engine = sqlite_app(knowledge_enabled=True)
    install_encoder(engine)
    with TestClient(app) as c:
        register(c)
        a = login(c)
        register(c, "bob")
        b = login(c, "bob")
        bid = make_base(c, a)
        foreign = make_base(c, b)
        doc, path = indexed(c, a, bid, b"ML learns patterns from data. PRIVATE A")
        other, _ = indexed(c, b, foreign, b"ML learns patterns from data. PRIVATE B")
        assert private_session(c, b, bid).status_code == 404
        assert private_session(c, a, foreign).status_code == 404
        session = private_session(c, a, bid)
        assert session.status_code == 201, session.text
        sid = session.json()["id"]
        assert session.json()["knowledge_base_id"] == bid
        assert c.patch(f"/sessions/{sid}", headers=a, json={
            "title":"Other", "knowledge_base_id":foreign}).status_code == 422
        assert send(c, b, sid).status_code == 404
        first = send(c, a, sid)
        assert first.status_code == 200, first.text
        details = first.json()["assistant"]["details"]
        evidence = details["cited_evidence"][0]
        assert details["knowledge_base_id"] == bid
        assert evidence["document_id"] == doc["id"]
        assert evidence["knowledge_base_id"] == bid
        assert evidence["chunk_start_offset"] == 0
        assert evidence["chunk_end_offset"] == len("ML learns patterns from data. PRIVATE A")
        assert "PRIVATE A" in evidence["text"] and "PRIVATE B" not in evidence["text"]
        assert evidence["knowledge_content_version"] == details["knowledge_content_version"]
        assert not engine.calls
        assert send(c, a, sid).json() == first.json()
        follow = send(c, a, sid, "key2", "How does it work?")
        assert follow.status_code == 200, follow.text
        assert follow.json()["assistant"]["details"]["resolved_question"] == "How does it work? about ML"
        assert follow.json()["assistant"]["details"]["cited_evidence"][0]["document_id"] == doc["id"]
        assert c.get(f"/agent/threads/biz_{sid.replace('-','')}/history", headers=HEAD).json()["history"] == []
        public = create(c, a)
        assert send(c, a, public).status_code == 200
        assert len(engine.calls) == 1
        assert c.delete(path, headers=a).status_code == 204
        refused = send(c, a, sid, "key3")
        assert refused.status_code == 200, refused.text
        assert refused.json()["assistant"]["details"]["insufficient_evidence"] is True
        assert refused.json()["assistant"]["details"]["cited_evidence"] == []
        assert c.delete(f"{BASE}/{bid}", headers=a).status_code == 204
        assert send(c, a, sid, "key4").status_code == 404
        assert len(engine.calls) == 1
        assert c.get(f"/sessions/{sid}", headers=a).json()["knowledge_base_id"] == bid
        assert c.get(f"/sessions/{sid}/messages", headers=a).status_code == 200


class IterativeLLM(LLM):
    def __init__(self):
        super().__init__()
        self.grades = 0

    async def chat_json(self, messages, schema, *, max_message_bytes=None):
        if schema is GradeDecision:
            self.grades += 1
            payload = schema(verdict="insufficient" if self.grades == 1 else "sufficient",
                relevant_evidence_ids=[1], missing_information=["Need more facts"] if self.grades == 1 else [])
        elif schema is RetryDecision:
            assert "question language" in messages[0].content
            payload = schema(queries=["additional facts"])
        else:
            return await super().chat_json(messages, schema, max_message_bytes=max_message_bytes)
        return payload, ChatResult(content=payload.model_dump_json(), model="fake", elapsed_ms=1.,
            attempts=1, usage=TokenUsage(prompt_tokens=10, completion_tokens=5, total_tokens=15))


def test_iterative_queries_never_use_public_corpus(sqlite_app):
    from fastapi.testclient import TestClient
    llm = IterativeLLM()
    app, engine = sqlite_app(llm, knowledge_enabled=True, agent_grader_enabled=True,
                             agent_iterative_enabled=True, agent_max_retries=1)
    install_encoder(engine)
    calls = []
    original = engine.encode_knowledge_query

    def track(query):
        calls.append(query)
        return original(query)

    engine.encode_knowledge_query = track
    with TestClient(app) as c:
        register(c)
        a = login(c)
        bid = make_base(c, a)
        doc, _ = indexed(c, a, bid, b"ML learns patterns from data.")
        sid = private_session(c, a, bid).json()["id"]
        r = send(c, a, sid)
        assert r.status_code == 200, r.text
        assert calls == ["ML", "additional facts"]
        assert not engine.calls and llm.grades == 2
        assert r.json()["assistant"]["details"]["cited_evidence"][0]["document_id"] == doc["id"]


def test_delete_during_generation_fails_closed(sqlite_app):
    from fastapi.testclient import TestClient
    from app.rag.schemas import RAGAnswer
    import asyncio

    entered, release = Event(), Event()

    class SlowLLM(LLM):
        async def chat_json(self, messages, schema, *, max_message_bytes=None):
            if schema is RAGAnswer:
                entered.set()
                if not await asyncio.to_thread(release.wait, 10):
                    raise RuntimeError("test barrier timed out")
            return await super().chat_json(messages, schema, max_message_bytes=max_message_bytes)

    app, engine = sqlite_app(SlowLLM(), knowledge_enabled=True)
    install_encoder(engine)
    with TestClient(app) as c:
        register(c)
        a = login(c)
        bid = make_base(c, a)
        _, path = indexed(c, a, bid, b"ML learns patterns from data.")
        sid = private_session(c, a, bid).json()["id"]
        with ThreadPoolExecutor(max_workers=1) as pool:
            pending = pool.submit(send, c, a, sid)
            try:
                assert entered.wait(10)
                assert c.delete(path, headers=a).status_code == 204
            finally:
                release.set()
            assert pending.result(timeout=10).status_code == 409
        rows = c.get(f"/sessions/{sid}/messages", headers=a).json()["items"]
        assert len(rows) == 1 and rows[0]["status"] == "failed"
        assert not engine.calls


def test_disabled_knowledge_session_fails_closed(sqlite_app):
    from fastapi.testclient import TestClient
    app, engine = sqlite_app(knowledge_enabled=True)
    install_encoder(engine)
    with TestClient(app) as c:
        register(c)
        a = login(c)
        bid = make_base(c, a)
        sid = private_session(c, a, bid).json()["id"]
    app2, engine2 = sqlite_app(knowledge_enabled=False)
    with TestClient(app2) as c:
        assert send(c, a, sid).status_code == 503
        assert not engine2.calls


@pytest.mark.skipif(not os.getenv("TEST_BUSINESS_DATABASE_URL"),
                    reason="requires explicitly provisioned disposable PostgreSQL database")
def test_private_postgres_scope_and_checkpoint_restart(monkeypatch):
    from alembic import command
    from alembic.config import Config
    from fastapi.testclient import TestClient
    from app.main import create_app
    from test_conversation_api import config
    url = os.environ["TEST_BUSINESS_DATABASE_URL"]
    monkeypatch.setenv("BUSINESS_DATABASE_URL", url)
    monkeypatch.setenv("BUSINESS_ENABLED", "false")
    monkeypatch.setenv("KNOWLEDGE_ENABLED", "false")
    command.upgrade(Config("alembic.ini"), "head")
    command.check(Config("alembic.ini"))
    settings = config(knowledge_enabled=True, business_database_url=url,
                      agent_postgres_dsn=url.replace("postgresql+psycopg://", "postgresql://"))

    def make():
        engine = install_encoder(Search())
        return create_app(settings, engine_factory=lambda _: engine, llm_factory=lambda _: LLM()), engine

    app, engine = make()
    uid = uuid4().hex
    with TestClient(app) as c:
        register(c, uid)
        a = login(c, uid)
        bid = make_base(c, a)
        doc, path = indexed(c, a, bid, b"ML learns patterns from data.")
        sid = private_session(c, a, bid).json()["id"]
        first = send(c, a, sid)
        assert first.status_code == 200, first.text
        assert not engine.calls
    app2, engine2 = make()
    with TestClient(app2) as c:
        assert send(c, a, sid).json() == first.json()
        follow = send(c, a, sid, "key2", "How?")
        assert follow.status_code == 200, follow.text
        details = follow.json()["assistant"]["details"]
        assert details["resolved_question"] == "How? about ML"
        assert details["cited_evidence"][0]["document_id"] == doc["id"]
        assert not engine2.calls
        assert c.delete(f"{BASE}/{bid}", headers=a).status_code == 204
        assert send(c, a, sid, "key3").status_code == 404
        assert c.delete(f"/sessions/{sid}", headers=a).status_code == 204
    command.check(Config("alembic.ini"))
