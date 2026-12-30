"""Database/API integration using controlled embeddings, no remote LLM or GPU."""
import os
from types import SimpleNamespace

import numpy as np
import pytest

from test_knowledge_api import BASE, make_base, upload, sqlite_app, register, login
from app.knowledge.chunking import chunk_text


def install_encoder(engine, fingerprint="test-model-v1"):
    engine.knowledge_fingerprint = fingerprint
    engine.encoded = 0

    def vector(text):
        result = np.zeros(384, dtype=np.float32)
        result[0 if "apple" in text.lower() else 1] = 1
        return result

    def encode(source):
        engine.encoded += 1
        chunks = chunk_text(source)
        return chunks, np.stack([vector(c.text) for c in chunks])

    def rerank(query, documents, n):
        items = list(enumerate(documents, 1))[::-1][:n]
        return [SimpleNamespace(passage_id=d.passage_id, text=d.text,
                 rank=i, original_rank=old, rerank_score=float(-i))
                for i, (old, d) in enumerate(items, 1)]

    engine.encode_knowledge_document = encode
    engine.encode_knowledge_query = vector
    engine.rerank = rerank
    return engine


@pytest.mark.parametrize("backend", ["exact", "faiss"])
def test_private_index_search_restart_delete_and_model_change(sqlite_app, backend):
    if backend == "faiss":
        pytest.importorskip("faiss")
    from fastapi.testclient import TestClient
    app, engine = sqlite_app(knowledge_enabled=True, knowledge_search_backend=backend)
    install_encoder(engine)
    with TestClient(app) as c:
        register(c)
        a = login(c)
        register(c, "bob")
        b = login(c, "bob")
        bid = make_base(c, a)
        foreign = make_base(c, b)
        doc = upload(c, a, bid, b"apple fact").json()
        other = upload(c, a, bid, b"banana fact").json()
        hidden = upload(c, b, foreign, b"apple SECRET").json()
        base = f"{BASE}/{bid}"
        endpoint = f"{base}/search"
        path = f"{base}/documents/{doc['id']}/index"
        body = {"query":"apple", "retrieve_top_k":10, "rerank_top_k":10,
                "use_reranker":False}
        assert c.post(endpoint, headers=a, json=body).json()["results"] == []
        assert c.post(path, headers=b).status_code == 404
        assert c.post(endpoint, headers=b, json=body).status_code == 404
        assert c.post(path, headers=a).json()["status"] == "ready"
        assert c.post(path, headers=a).json()["status"] == "ready"
        assert engine.encoded == 1
        assert c.post(f"{base}/documents/{other['id']}/index", headers=a).status_code == 200
        assert c.post(f"{BASE}/{foreign}/documents/{hidden['id']}/index", headers=b).status_code == 200
        result = c.post(endpoint, headers=a, json=body)
        assert result.status_code == 200, result.text
        assert result.json()["search_backend"] == backend
        assert result.json()["cache_status"] == ("miss" if backend == "faiss" else "disabled")
        hits = result.json()["results"]
        assert [h["document_id"] for h in hits] == [doc["id"], other["id"]]
        assert hits[0]["text"] == "apple fact" and hits[0]["start_offset"] == 0
        assert hits[0]["end_offset"] == len("apple fact")
        result = c.post(endpoint, headers=a, json={**body, "use_reranker":True})
        assert result.status_code == 200, result.text
        assert result.json()["results"][0]["document_id"] == other["id"]
        assert result.json()["cache_status"] == ("hit" if backend == "faiss" else "disabled")
        assert not engine.calls  # public search untouched
    app2, engine2 = sqlite_app(knowledge_enabled=True, knowledge_search_backend=backend)
    install_encoder(engine2)
    with TestClient(app2) as c:
        rebuilt = c.post(endpoint, headers=a, json=body).json()
        assert rebuilt["results"][0]["document_id"] == doc["id"]
        assert rebuilt["cache_status"] == ("miss" if backend == "faiss" else "disabled")
        engine2.knowledge_fingerprint = "test-model-v2"
        assert c.post(endpoint, headers=a, json=body).status_code == 409
        assert c.post(path, headers=a).status_code == 200
        assert c.post(endpoint, headers=a, json=body).status_code == 409
        assert c.post(f"{base}/documents/{other['id']}/index", headers=a).status_code == 200
        assert c.delete(f"{base}/documents/{doc['id']}", headers=a).status_code == 204
        hits = c.post(endpoint, headers=a, json=body).json()["results"]
        assert [h["document_id"] for h in hits] == [other["id"]]
        assert c.delete(base, headers=a).status_code == 204
        assert c.post(endpoint, headers=a, json=body).status_code == 404


@pytest.mark.skipif(not os.getenv("TEST_BUSINESS_DATABASE_URL"),
                                reason="requires explicitly provisioned disposable PostgreSQL database")
@pytest.mark.parametrize("backend", ["exact", "faiss"])
def test_private_index_postgres_restart(monkeypatch, backend):
    if backend == "faiss":
        pytest.importorskip("faiss")
    from uuid import uuid4
    from alembic import command
    from alembic.config import Config
    from fastapi.testclient import TestClient
    from app.main import create_app
    from test_conversation_api import config
    from test_agent_api import Search, LLM

    url = os.environ["TEST_BUSINESS_DATABASE_URL"]
    monkeypatch.setenv("BUSINESS_DATABASE_URL", url)
    monkeypatch.setenv("BUSINESS_ENABLED", "false")
    monkeypatch.setenv("KNOWLEDGE_ENABLED", "false")
    command.upgrade(Config("alembic.ini"), "head")
    command.check(Config("alembic.ini"))
    settings = config(knowledge_enabled=True, knowledge_search_backend=backend, business_database_url=url,
                      agent_postgres_dsn=url.replace("postgresql+psycopg://", "postgresql://"))

    def make():
        return create_app(settings, engine_factory=lambda _: install_encoder(Search()),
                          llm_factory=lambda _: LLM())
    username = uuid4().hex
    with TestClient(make()) as c:
        register(c, username)
        a = login(c, username)
        bid = make_base(c, a)
        base = f"{BASE}/{bid}"
        doc = upload(c, a, bid, b"apple stored").json()
        path = f"{base}/documents/{doc['id']}"
        assert c.post(path+"/index", headers=a).json()["status"] == "ready"
    with TestClient(make()) as c:
        result = c.post(base+"/search", headers=a, json={"query":"apple","use_reranker":False})
        assert result.status_code == 200, result.text
        assert result.json()["results"][0]["text"] == "apple stored"
        assert result.json()["cache_status"] == ("miss" if backend == "faiss" else "disabled")
        assert c.delete(path, headers=a).status_code == 204
        assert c.post(base+"/search", headers=a, json={"query":"apple","use_reranker":False}).json()["results"] == []
        assert c.delete(base, headers=a).status_code == 204
    command.check(Config("alembic.ini"))


def test_faiss_cache_cross_worker_delete_and_inflight_version(sqlite_app):
    pytest.importorskip("faiss")
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event
    from fastapi.testclient import TestClient

    app, engine = sqlite_app(knowledge_enabled=True, knowledge_search_backend="faiss")
    app2, engine2 = sqlite_app(knowledge_enabled=True, knowledge_search_backend="faiss")
    install_encoder(engine)
    install_encoder(engine2)
    with TestClient(app) as c, TestClient(app2) as c2:
        register(c)
        a = login(c)
        bid = make_base(c, a)
        base = f"{BASE}/{bid}"
        doc = upload(c, a, bid, b"apple initial").json()
        path = f"{base}/documents/{doc['id']}"
        assert c.post(path+"/index", headers=a).status_code == 200
        body = {"query":"apple", "use_reranker":False}
        endpoint = base+"/search"
        assert c.post(endpoint, headers=a, json=body).json()["cache_status"] == "miss"
        assert c.post(endpoint, headers=a, json=body).json()["cache_status"] == "hit"
        assert c2.delete(path, headers=a).status_code == 204
        updated = c.post(endpoint, headers=a, json=body).json()
        assert updated["cache_status"] == "miss" and updated["results"] == []

        doc2 = upload(c2, a, bid, b"apple race").json()
        path2 = f"{base}/documents/{doc2['id']}"
        assert c2.post(path2+"/index", headers=a).status_code == 200
        entered, release = Event(), Event()
        original = engine.encode_knowledge_query

        def slow(query):
            entered.set()
            if not release.wait(10):
                raise RuntimeError("test barrier timed out")
            return original(query)

        engine.encode_knowledge_query = slow
        with ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(c.post, endpoint, headers=a, json=body)
            try:
                assert entered.wait(10)
                assert c2.delete(path2, headers=a).status_code == 204
            finally:
                release.set()
            assert future.result(timeout=10).status_code == 409
        assert c.post(endpoint, headers=a, json=body).json()["results"] == []
