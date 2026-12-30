"""Private parsed-document API; stub retrieval/LLM, with opt-in real PostgreSQL."""
import os
from concurrent.futures import ThreadPoolExecutor
from uuid import uuid4

import pytest
pytest.importorskip("sqlalchemy")
pytest.importorskip("argon2")
pytest.importorskip("jwt")
pytest.importorskip("psycopg")

from fastapi.testclient import TestClient
from app.main import create_app
from app.config import Settings
from test_conversation_api import sqlite_app, config, register, login, create, send
from test_agent_api import Search, LLM

BASE = "/knowledge-bases"
BODY = ("私有文档。Here is our source text.\n" * 60).encode("utf-8")


def make_base(c, headers, name="Private"):
    r = c.post(BASE, headers=headers, json={"name": name, "description": "keep me"})
    assert r.status_code == 201, r.text
    return r.json()["id"]


def upload(c, headers, bid, body=BODY, filename="test.md"):
    return c.post(f"{BASE}/{bid}/documents", params={"filename": filename},
                  headers={**headers, "Content-Type": "text/markdown"}, content=body)


def test_knowledge_crud_upload_isolation_and_legacy(sqlite_app):
    app, search = sqlite_app(knowledge_enabled=True)
    with TestClient(app) as c:
        register(c)
        a = login(c)
        register(c, "bob")
        b = login(c, "bob")
        assert c.get(BASE).status_code == 401
        bid = make_base(c, a)
        bid2 = make_base(c, a, "Second")
        foreign = make_base(c, b, "Foreign")
        page1 = c.get(BASE, headers=a, params={"limit": 1}).json()
        page2 = c.get(BASE, headers=a, params={"limit": 1, "cursor": page1["next_cursor"]}).json()
        assert {page1["items"][0]["id"], page2["items"][0]["id"]} == {bid, bid2}
        assert page2["next_cursor"] is None
        assert c.get(BASE, headers=a, params={"cursor": foreign}).status_code == 404
        base = f"{BASE}/{bid}"
        assert c.patch(base, headers=a, json={"name": "Renamed"}).json()["description"] == "keep me"
        assert c.patch(base, headers=a, json={}).status_code == 422
        assert c.patch(base, headers=a, json={"name": None}).status_code == 422
        assert c.get(base, headers=b).status_code == 404
        assert c.patch(base, headers=b, json={"name":"No"}).status_code == 404
        assert c.delete(base, headers=b).status_code == 404
        assert upload(c,b,bid).status_code == 404
        first = upload(c,a,bid)
        assert first.status_code == 201, first.text
        doc = first.json()
        assert doc["status"] == "parsed"
        assert doc["chunk_count"] > 1
        assert "source_text" not in doc
        duplicate = upload(c,a,bid,filename="renamed.md")
        assert duplicate.status_code == 200 and duplicate.json() == doc
        assert c.get(base,headers=a).json()["content_version"] == 1
        assert upload(c,a,bid2).status_code == 201  # dedup is per knowledge base
        path = f"{base}/documents/{doc['id']}"
        assert c.get(path,headers=b).status_code == 404
        assert c.get(path+"/source",headers=b).status_code == 404
        assert c.get(path+"/chunks",headers=b).status_code == 404
        assert c.delete(path,headers=b).status_code == 404
        assert c.get(f"{BASE}/{bid2}/documents/{doc['id']}",headers=a).status_code == 404
        source = c.get(path+"/source",headers=a)
        assert source.text == BODY.decode("utf-8")
        assert source.headers["cache-control"] == "no-store"
        chunks = []
        cursor = None
        while True:
            params = {"limit":1}
            if cursor is not None:
                params["cursor"] = cursor
            p = c.get(path+"/chunks",headers=a,params=params).json()
            chunks.extend(p["items"])
            cursor = p["next_cursor"]
            if cursor is None:
                break
        assert len(chunks) == doc["chunk_count"]
        assert [x["ordinal"] for x in chunks] == list(range(len(chunks)))
        for chunk in chunks:
            assert source.text[chunk["start_offset"]:chunk["end_offset"]] == chunk["content"]
        for data, name, expected in [(b"", "empty.txt",422),(b"\xff","bad.txt",422),
                (b"test","../bad.txt",422),(b"test","bad.pdf",415),(b"x"*1048577,"long.txt",413)]:
            assert upload(c,a,bid,data,name).status_code == expected
        # Streamed body has no trustworthy declared length; enforce actual byte count.
        streamed = c.post(base+"/documents", headers={**a,"Content-Type":"text/plain"},
                          params={"filename":"stream.txt"},
                          content=iter([b"x"*524288,b"y"*524288,b"z"]))
        assert streamed.status_code == 413
        assert c.post(base+"/documents",headers=a,params={"filename":"bad.txt"},
                      json={"content":"not raw text"}).status_code == 415
        page = c.get(base+"/documents",headers=a).json()
        assert [d["id"] for d in page["items"]] == [doc["id"]]
        # Existing public-corpus conversation remains untouched.
        sid = create(c,a)
        assert send(c,a,sid).status_code == 200
        assert len(search.calls) == 1
        assert c.delete(path,headers=a).status_code == 204
        assert c.get(path+"/source",headers=a).status_code == 404
        assert c.get(base,headers=a).json()["content_version"] == 2
        assert c.delete(base,headers=a).status_code == 204
        assert c.get(base,headers=a).status_code == 404


def test_knowledge_disabled_by_default(sqlite_app):
    app,_ = sqlite_app()
    with TestClient(app) as c:
        register(c)
        a = login(c)
        assert c.get(BASE,headers=a).status_code == 503
    with pytest.raises(ValueError, match="Knowledge API requires"):
        Settings(_env_file=None,knowledge_enabled=True,business_enabled=False)


@pytest.mark.skipif(not os.getenv("TEST_BUSINESS_DATABASE_URL"),
                    reason="requires explicitly provisioned disposable PostgreSQL database")
def test_knowledge_postgres_migration_duplicate_upload_and_restart(monkeypatch):
    from alembic import command
    from alembic.config import Config
    url = os.environ["TEST_BUSINESS_DATABASE_URL"]
    monkeypatch.setenv("BUSINESS_DATABASE_URL", url)
    monkeypatch.setenv("BUSINESS_ENABLED", "false")
    monkeypatch.setenv("KNOWLEDGE_ENABLED", "false")
    command.upgrade(Config("alembic.ini"), "head")
    command.check(Config("alembic.ini"))
    settings = config(knowledge_enabled=True, business_database_url=url,
                      agent_postgres_dsn=url.replace("postgresql+psycopg://","postgresql://"))
    def make():
        return create_app(settings, engine_factory=lambda _: Search(), llm_factory=lambda _: LLM())
    uid = uuid4().hex
    with TestClient(make()) as c:
        register(c,uid)
        a = login(c,uid)
        bid = make_base(c,a)
        with ThreadPoolExecutor(max_workers=2) as pool:
            responses = list(pool.map(lambda _:upload(c,a,bid), range(2)))
        assert sorted(r.status_code for r in responses) == [200,201]
        assert responses[0].json() == responses[1].json()
        did = responses[0].json()["id"]
    with TestClient(make()) as c:
        path = f"{BASE}/{bid}/documents/{did}"
        assert c.get(path+"/source",headers=a).text == BODY.decode("utf-8")
        assert c.get(f"{BASE}/{bid}",headers=a).json()["content_version"] == 1
        assert c.delete(f"{BASE}/{bid}",headers=a).status_code == 204
        assert c.get(path,headers=a).status_code == 404
    command.check(Config("alembic.ini"))
