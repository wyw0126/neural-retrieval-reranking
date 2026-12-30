"""Background task integration: local stub models, optional real PostgreSQL leases."""
import asyncio
import os
import time
from datetime import timedelta
from threading import Event
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

from test_knowledge_api import BASE, make_base, upload, sqlite_app, register, login
from test_knowledge_search import install_encoder
from test_agent_api import Search, LLM


OPTIONS = dict(knowledge_enabled=True, knowledge_async_indexing_enabled=True,
               knowledge_index_poll_seconds=.05, knowledge_index_retry_base_seconds=.05,
               knowledge_index_lease_seconds=3, knowledge_index_max_attempts=3)


def wait_job(client, headers, path, status, timeout=10):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        response = client.get(path+"/index-job", headers=headers)
        assert response.status_code == 200, response.text
        data = response.json()
        if data["status"] == status:
            return data
        time.sleep(.05)
    pytest.fail(f"Job did not reach {status}: {data}")


def test_background_retry_dedup_search_and_permissions(sqlite_app):
    app, engine = sqlite_app(**OPTIONS)
    install_encoder(engine)
    original = engine.encode_knowledge_document
    entered, release = Event(), Event()
    attempts = []

    def encode(source):
        attempts.append(source)
        if len(attempts) == 1:
            entered.set()
            if not release.wait(10):
                raise RuntimeError("test barrier")
            raise RuntimeError("transient encoder error")
        return original(source)

    engine.encode_knowledge_document = encode
    with TestClient(app) as c:
        register(c)
        a = login(c)
        register(c, "bob")
        b = login(c, "bob")
        bid = make_base(c, a)
        response = upload(c, a, bid, b"apple private document")
        assert response.status_code == 201, response.text
        doc = response.json()
        assert doc["status"] == "parsed"
        path = f"{BASE}/{bid}/documents/{doc['id']}"
        try:
            assert entered.wait(10)
            running = wait_job(c, a, path, "running")
            assert running["attempts"] == 1
            assert c.get(path+"/index-job", headers=b).status_code == 404
            assert c.post(path+"/index", headers=b).status_code == 404
            assert c.post(path+"/index", headers=a).status_code == 202
            duplicate = upload(c, a, bid, b"apple private document")
            assert duplicate.status_code == 200 and duplicate.json()["id"] == doc["id"]
            assert c.post(f"{BASE}/{bid}/search", headers=a,
                          json={"query":"apple","use_reranker":False}).json()["results"] == []
        finally:
            release.set()
        done = wait_job(c, a, path, "succeeded")
        assert done["attempts"] == 2 and done["error_code"] is None
        assert "lease_token" not in done
        assert c.get(path, headers=a).json()["status"] == "ready"
        assert c.post(path+"/index", headers=a).status_code == 200
        assert len(attempts) == 2
        hits = c.post(f"{BASE}/{bid}/search", headers=a,
                      json={"query":"apple","use_reranker":False}).json()["results"]
        assert hits[0]["document_id"] == doc["id"]


def test_terminal_failure_explicit_retry_and_delete_during_job(sqlite_app):
    app, engine = sqlite_app(**OPTIONS)
    install_encoder(engine)
    original = engine.encode_knowledge_document

    def invalid(source):
        raise ValueError("invalid private input details")

    engine.encode_knowledge_document = invalid
    with TestClient(app) as c:
        register(c)
        a = login(c)
        bid = make_base(c, a)
        doc = upload(c, a, bid, b"apple failed document").json()
        path = f"{BASE}/{bid}/documents/{doc['id']}"
        failed = wait_job(c, a, path, "failed")
        assert failed["attempts"] == 1 and failed["error_code"] == "ENCODING_INVALID"
        assert c.get(path, headers=a).json()["status"] == "failed"
        entered, release = Event(), Event()

        def slow(source):
            entered.set()
            if not release.wait(10):
                raise RuntimeError("test barrier")
            return original(source)

        engine.encode_knowledge_document = slow
        assert c.post(path+"/index", headers=a).status_code == 202
        try:
            assert entered.wait(10)
            assert c.delete(path, headers=a).status_code == 204
        finally:
            release.set()
        # Shutdown drains the background thread; deletion cannot resurrect a job.
    app2, engine2 = sqlite_app(**OPTIONS)
    install_encoder(engine2)
    with TestClient(app2) as c:
        assert c.get(path, headers=a).status_code == 404
        assert c.get(path+"/index-job", headers=a).status_code == 404
        assert c.post(f"{BASE}/{bid}/search", headers=a,
                      json={"query":"apple","use_reranker":False}).json()["results"] == []


def test_retry_limit(sqlite_app):
    app, engine = sqlite_app(**{**OPTIONS, "knowledge_index_max_attempts":2})
    install_encoder(engine)

    def fail(source):
        raise RuntimeError("temporary error")

    engine.encode_knowledge_document = fail
    with TestClient(app) as c:
        register(c)
        a = login(c)
        bid = make_base(c, a)
        doc = upload(c, a, bid, b"apple failed twice").json()
        path = f"{BASE}/{bid}/documents/{doc['id']}"
        job = wait_job(c, a, path, "failed")
        assert job["attempts"] == 2 and job["max_attempts"] == 2
        assert job["error_code"] == "INDEX_EXECUTION_FAILED"


@pytest.mark.skipif(not os.getenv("TEST_BUSINESS_DATABASE_URL"),
                    reason="requires explicitly provisioned disposable PostgreSQL database")
def test_postgres_concurrent_claim_expired_lease_and_restart(monkeypatch):
    from alembic import command
    from alembic.config import Config
    from sqlalchemy import update
    from sqlalchemy.ext.asyncio import create_async_engine, async_sessionmaker
    from app.conversation.database import database_url
    from app.conversation.models import KnowledgeIndexJob, KnowledgeDocument, KnowledgeBase, KnowledgeChunk, User
    from app.conversation.service import now
    from app.knowledge import jobs
    from app.knowledge.chunking import chunk_text
    from app.knowledge.indexing import encode_document
    from app.main import create_app
    from test_conversation_api import config

    url = os.environ["TEST_BUSINESS_DATABASE_URL"]
    monkeypatch.setenv("BUSINESS_DATABASE_URL", url)
    monkeypatch.setenv("BUSINESS_ENABLED", "false")
    monkeypatch.setenv("KNOWLEDGE_ENABLED", "false")
    monkeypatch.setenv("KNOWLEDGE_ASYNC_INDEXING_ENABLED", "false")
    command.upgrade(Config("alembic.ini"), "head")
    command.check(Config("alembic.ini"))
    settings = config(**OPTIONS, business_database_url=url,
                      agent_postgres_dsn=url.replace("postgresql+psycopg://","postgresql://"))
    encoder = install_encoder(Search())

    async def simulate():
        db_engine = create_async_engine(database_url(settings), hide_parameters=True)
        factory = async_sessionmaker(db_engine, expire_on_commit=False)
        try:
            async with factory.begin() as db:
                owner = User(username=uuid4().hex, password_hash="not-a-login-fixture")
                db.add(owner)
                await db.flush()
                base = KnowledgeBase(user_id=owner.id, name="lease test", description="", content_version=0)
                db.add(base)
                await db.flush()
                text = "apple lease test"
                doc = KnowledgeDocument(knowledge_base_id=base.id, filename="test.txt",
                    source_text=text, content_hash="a"*64, source_bytes=len(text), chunk_count=1,
                    status="parsed")
                db.add(doc)
                await db.flush()
                for c in chunk_text(text):
                    db.add(KnowledgeChunk(document_id=doc.id, ordinal=c.ordinal, start_offset=c.start,
                                          end_offset=c.end, content=c.text))
                await jobs.enqueue(db, base, doc, encoder.knowledge_fingerprint, 3)
                ids = owner.id, base.id, doc.id
            # Only one worker may claim the same document.
            claims = await asyncio.gather(
                jobs.claim_next(factory, encoder.knowledge_fingerprint, 30),
                jobs.claim_next(factory, encoder.knowledge_fingerprint, 30))
            active = [c for c in claims if c is not None]
            assert len(active) == 1 and active[0].document_id == ids[2]
            old = active[0]
            async with factory.begin() as db:
                await db.execute(update(KnowledgeIndexJob).where(
                    KnowledgeIndexJob.document_id == ids[2]).values(lease_until=now()-timedelta(seconds=1)))
            new = await jobs.claim_next(factory, encoder.knowledge_fingerprint, 30)
            assert new is not None and new.document_id == old.document_id and new.token != old.token
            encoded = encode_document(encoder, old.source, 384)
            assert not await jobs.renew(factory, old, 30)
            assert await jobs.renew(factory, new, 30)
            assert not await jobs.complete(factory, old, encoded)
            # Simulate second worker loss. A freshly started Worker should claim attempt 3.
            async with factory.begin() as db:
                await db.execute(update(KnowledgeIndexJob).where(
                    KnowledgeIndexJob.document_id == ids[2]).values(lease_until=now()-timedelta(seconds=1)))
            return ids
        finally:
            await db_engine.dispose()

    owner_id, base_id, doc_id = asyncio.run(simulate())
    app = create_app(settings, engine_factory=lambda _:encoder, llm_factory=lambda _:LLM())
    # Seeded user has no valid password; use real token signing for the existing ID.
    from app.conversation.security import issue_token
    headers = {"Authorization":"Bearer "+issue_token(owner_id, settings)}
    path = f"{BASE}/{base_id}/documents/{doc_id}"
    with TestClient(app) as c:
        completed = wait_job(c, headers, path, "succeeded")
        assert completed["attempts"] == 3
        assert c.get(path, headers=headers).json()["status"] == "ready"
        assert c.delete(f"{BASE}/{base_id}", headers=headers).status_code == 204
    command.check(Config("alembic.ini"))
