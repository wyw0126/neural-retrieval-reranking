"""API integration with lightweight retrieval/LLM. PostgreSQL variant is opt-in."""
import os
from contextlib import asynccontextmanager
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone

import pytest
pytest.importorskip("sqlalchemy")
pytest.importorskip("argon2")
jwt = pytest.importorskip("jwt")
pytest.importorskip("psycopg")

from fastapi.testclient import TestClient
from sqlalchemy.ext.asyncio import create_async_engine, async_sessionmaker
from app.agent import memory
from app.conversation import database, security
from app.conversation.models import Base
from app.config import Settings
from app.main import create_app
from app.llm.exceptions import LLMRequestError
from test_agent_api import LLM, Search, KEY, HEAD

SECRET = "test-secret-"+"z"*40
PASSWORD = "safe-test-password-123"


def config(**kwargs):
    values = dict(_env_file=None, agent_enabled=True, agent_api_key=KEY,
        agent_memory_backend="postgres", agent_postgres_dsn="postgresql://unused",
        business_enabled=True, business_database_url="postgresql://unused",
        business_jwt_secret=SECRET)
    values.update(kwargs)
    return Settings(**values)


@pytest.fixture
def sqlite_app(monkeypatch, tmp_path):
    pytest.importorskip("aiosqlite")

    @asynccontextmanager
    async def test_database(settings):
        engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path / 'business.sqlite3'}")
        async with engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)
        try:
            yield async_sessionmaker(engine, expire_on_commit=False)
        finally:
            await engine.dispose()

    @asynccontextmanager
    async def test_checkpoint(settings):
        yield memory.InMemorySaver()

    monkeypatch.setattr(database, "open_database", test_database)
    monkeypatch.setattr(memory, "open_checkpointer", test_checkpoint)
    def make(llm=None, **kwargs):
        search = Search()
        return create_app(config(**kwargs), engine_factory=lambda _: search,
                          llm_factory=lambda _: llm or LLM()), search
    return make


def register(c, username="alice"):
    r = c.post("/auth/register", json={"username":username,"password":PASSWORD})
    assert r.status_code == 201, r.text
    assert "password_hash" not in r.json()
    return r.json()


def login(c, username="alice"):
    r = c.post("/auth/login", json={"username":username,"password":PASSWORD})
    assert r.status_code == 200, r.text
    return {"Authorization": "Bearer "+r.json()["access_token"]}


def create(c, headers, title="Chat"):
    r = c.post("/sessions", headers=headers, json={"title":title})
    assert r.status_code == 201, r.text
    return r.json()["id"]


def send(c, headers, sid, key="key1", query="ML"):
    return c.post(f"/sessions/{sid}/messages", headers={**headers,"Idempotency-Key":key},
                  json={"query":query})


def test_crud_auth_pagination_and_replay(sqlite_app):
    app, search = sqlite_app()
    with TestClient(app) as c:
        alice = register(c)
        assert c.post("/auth/register",json={"username":"ALICE","password":PASSWORD}).status_code == 409
        assert c.post("/auth/login",json={"username":"alice","password":"wrong-password!"}).status_code == 401
        a = login(c)
        register(c,"bob")
        b = login(c,"bob")
        assert c.get("/sessions").status_code == 401
        assert c.get("/sessions",headers=HEAD).status_code == 401
        expired = jwt.encode({"sub":alice["id"],"iss":security.ISSUER,"aud":security.AUDIENCE,
                              "iat":datetime.now(timezone.utc)-timedelta(hours=2),
                              "exp":datetime.now(timezone.utc)-timedelta(hours=1)}, SECRET,algorithm="HS256")
        assert c.get("/sessions",headers={"Authorization":"Bearer "+expired}).status_code == 401
        sid = create(c,a)
        other = create(c,a,"Second")
        foreign = create(c,b)
        first = c.get("/sessions?limit=1",headers=a).json()
        second = c.get("/sessions",params={"limit":1,"cursor":first["next_cursor"]},headers=a).json()
        assert {first["items"][0]["id"],second["items"][0]["id"]} == {sid,other}
        assert second["next_cursor"] is None
        assert c.get("/sessions",params={"cursor":foreign},headers=a).status_code == 404
        assert c.get(f"/sessions/{sid}",headers=b).status_code == 404
        assert c.patch(f"/sessions/{sid}",headers=b,json={"title":"stolen"}).status_code == 404
        assert c.delete(f"/sessions/{sid}",headers=b).status_code == 404
        assert c.get(f"/sessions/{sid}/messages",headers=b).status_code == 404
        assert send(c,b,sid).status_code == 404
        assert c.post(f"/sessions/{sid}/messages",headers=a,json={"query":"ML"}).status_code == 422
        assert send(c,a,sid,key="bad/key").status_code == 422
        assert c.patch(f"/sessions/{sid}",headers=a,json={"title":"Renamed"}).json()["title"] == "Renamed"
        r = send(c,a,sid)
        assert r.status_code == 200,r.text
        data = r.json()
        assert data["user"]["role"] == "user" and data["assistant"]["role"] == "assistant"
        assert data["assistant"]["details"]["cited_evidence"][0]["passage_id"] == 42
        assert len(search.calls) == 1
        assert send(c,a,sid).json() == data
        assert len(search.calls) == 1
        assert send(c,a,sid,query="different").status_code == 409
        r = send(c,a,sid,"key2","How does it work?")
        assert r.status_code == 200,r.text
        assert r.json()["assistant"]["details"]["resolved_question"] == "How does it work? about ML"
        page = c.get(f"/sessions/{sid}/messages?limit=2",headers=a).json()
        older = c.get(f"/sessions/{sid}/messages",params={"cursor":page["next_cursor"],"limit":2},headers=a).json()
        ids = [m["id"] for m in page["items"]+older["items"]]
        assert len(ids)==4 and ids==sorted(set(ids),reverse=True)
        assert older["next_cursor"] is None
        # Legacy operator key remains independent; no business history is accessible there.
        assert c.get(f"/agent/threads/biz_{sid.replace('-','')}/history",headers=HEAD).json()["history"] == []
        assert c.post("/agent/chat",headers=HEAD,json={"thread_id":"legacy","query":"ML"}).status_code == 200
        assert c.delete(f"/sessions/{sid}",headers=a).status_code == 204
        assert c.delete(f"/sessions/{sid}",headers=a).status_code == 204
        assert c.get(f"/sessions/{sid}/messages",headers=a).status_code == 404


def test_failed_request_is_not_replayed(sqlite_app):
    app, search = sqlite_app(LLM(error=LLMRequestError()))
    with TestClient(app) as c:
        register(c)
        a=login(c)
        sid=create(c,a)
        assert send(c,a,sid).status_code == 502
        assert send(c,a,sid).status_code == 409
        assert send(c,a,sid,"key2").status_code == 409
        history=c.get(f"/sessions/{sid}/messages",headers=a).json()["items"]
        assert len(history)==1 and history[0]["status"]=="failed"
        assert len(search.calls)==1
        assert c.delete(f"/sessions/{sid}",headers=a).status_code == 204


def test_timeout_then_replay(sqlite_app):
    app,search=sqlite_app(LLM(delay=.3),agent_request_timeout=.05)
    with TestClient(app) as c:
        register(c)
        a=login(c)
        sid=create(c,a)
        assert send(c,a,sid).status_code==504
        assert send(c,a,sid).status_code==409
        assert c.delete(f"/sessions/{sid}",headers=a).status_code==409
        import time
        deadline=time.monotonic()+3
        while time.monotonic()<deadline:
            rows=c.get(f"/sessions/{sid}/messages",headers=a).json()["items"]
            if len(rows)==2:
                break
            time.sleep(.05)
        assert len(rows)==2
        assert send(c,a,sid).status_code==200
        assert len(search.calls)==1


def test_config_validation():
    with pytest.raises(ValueError):
        config(business_jwt_secret=KEY)
    with pytest.raises(ValueError):
        config(agent_memory_backend="memory")
    assert not Settings(_env_file=None).business_enabled


@pytest.mark.skipif(not os.getenv("TEST_BUSINESS_DATABASE_URL"), reason="requires explicitly provisioned disposable PostgreSQL database")
def test_postgres_migration_concurrency_and_restart(monkeypatch):
    """Run only on a fresh, disposable DB; never downgrade or wipe user data."""
    from alembic import command
    from alembic.config import Config
    url=os.environ["TEST_BUSINESS_DATABASE_URL"]
    monkeypatch.setenv("BUSINESS_DATABASE_URL",url)
    monkeypatch.setenv("BUSINESS_ENABLED","false")
    command.upgrade(Config("alembic.ini"),"head")
    command.check(Config("alembic.ini"))
    uid=__import__("uuid").uuid4().hex
    settings=config(business_database_url=url, agent_postgres_dsn=url.replace("postgresql+psycopg://","postgresql://"))
    def make(delay=0):
        search=Search()
        return create_app(settings,engine_factory=lambda _: search,llm_factory=lambda _: LLM(delay=delay)),search
    app,search=make(.3)
    with TestClient(app) as c:
        register(c,uid)
        a=login(c,uid)
        sid=create(c,a)
        with ThreadPoolExecutor(max_workers=2) as pool:
            results=list(pool.map(lambda _:send(c,a,sid),range(2)))
        assert 200 in [x.status_code for x in results]
        assert {x.status_code for x in results} <= {200,409}
        assert len(search.calls)==1
        assert len(c.get(f"/sessions/{sid}/messages",headers=a).json()["items"])==2
    app,search=make()
    with TestClient(app) as c:
        assert send(c,a,sid).status_code==200
        assert not search.calls
        result=send(c,a,sid,"key2","follow-up")
        assert result.status_code==200,result.text
        assert "about ML" in result.json()["assistant"]["details"]["resolved_question"]
    # Check checkpoint tables are ignored by autogenerate after real Agent startup.
    command.check(Config("alembic.ini"))
