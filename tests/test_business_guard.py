"""Offline API/admission tests: no real LLM, database, or model required."""
import asyncio
import unittest
from typing import Annotated

import httpx
from fastapi import APIRouter, Depends, FastAPI, Request
from pydantic import BaseModel

from app.api.errors import install_error_handling
from app.config import Settings
from app.conversation.guard import (BusinessGuard, BusinessRateLimited, GuardedBusinessRoute,
                                    TokenBuckets, is_compute, source_identity)


def config(**kwargs):
    return Settings(_env_file=None, **{
        "business_enabled": True, "agent_enabled": True,
        "agent_memory_backend": "postgres", "agent_api_key": "a"*40,
        "business_database_url": "postgresql://unused",
        "business_jwt_secret": "b"*40, "business_security_enabled": True,
        "business_auth_rate_per_minute": 60, "business_auth_burst": 2,
        "business_auth_global_rate_per_minute": 60, "business_auth_global_burst": 5,
        "business_user_rate_per_minute": 60, "business_user_burst": 3,
        "business_compute_rate_per_minute": 60, "business_compute_burst": 1,
        "business_json_max_bytes": 1024, **kwargs})


class Payload(BaseModel):
    question: str


def make_app(**overrides):
    app = FastAPI()
    settings = config(**overrides)
    app.state.settings = settings
    clock = [0.]
    app.state.business_guard = BusinessGuard(settings, clock=lambda: clock[0])
    router = APIRouter(route_class=GuardedBusinessRoute)

    # A stub for the real current_user dependency: the real dependency obtains
    # this identity from authenticated JWT + DB, never from a supplied user header.
    async def fake_owner(request: Request):
        user = request.headers["X-Test-Owner"]
        wait = await request.app.state.business_guard.check_user(user, is_compute(request))
        if wait:
            raise BusinessRateLimited(wait)
        return user

    @router.post("/auth/login")
    async def login(body: Payload):
        return body.model_dump()

    @router.get("/sessions")
    async def sessions(user: Annotated[str, Depends(fake_owner)]):
        return {"user": user}

    @router.post("/sessions/{session_id}/messages")
    @router.post("/sessions/{session_id}/messages/stream")
    async def message(session_id: str, body: Payload, user: Annotated[str, Depends(fake_owner)]):
        return {"user": user, "question": body.question}

    @router.post("/knowledge-bases/{base_id}/documents")
    async def upload(base_id: str, request: Request, user: Annotated[str, Depends(fake_owner)]):
        return {"bytes": len(await request.body())}

    @app.post("/legacy")
    async def legacy(body: Payload):
        return body.model_dump()

    app.include_router(router)
    install_error_handling(app)
    return app, clock


class BucketTests(unittest.TestCase):
    def test_burst_and_refill(self):
        b = TokenBuckets(60, 2, 5)
        for _ in range(2):
            bucket, wait = b.inspect("A", 0)
            self.assertEqual(wait, 0)
            bucket.tokens -= 1
        self.assertEqual(b.inspect("A", .2)[1], 1)
        self.assertEqual(b.inspect("A", 1)[1], 0)

    def test_capacity_no_active_eviction(self):
        b = TokenBuckets(60, 2, 1)
        bucket, _ = b.inspect("A", 0)
        bucket.tokens -= 1
        for i in range(20):
            self.assertGreater(b.inspect(str(i), .1)[1], 0)
        self.assertEqual(list(b.items), ["A"])
        self.assertEqual(b.inspect("B", 2)[1], 0)
        self.assertEqual(list(b.items), ["B"])

    def test_atomic_combined_admission(self):
        g = BusinessGuard(config(), clock=lambda: 0)
        self.assertEqual(g.admit_user("alice", True), 0)
        self.assertGreater(g.admit_user("alice", True), 0)
        self.assertEqual(g.user.items["alice"].tokens, 2)
        self.assertEqual(g.admit_user("bob", True), 0)
        self.assertEqual(g.admit_user("alice"), 0)

    def test_global_auth_limits_distinct_sources(self):
        g = BusinessGuard(config(), clock=lambda: 0)
        for i in range(5):
            self.assertEqual(g.admit_auth(str(i)), 0)
        self.assertGreater(g.admit_auth("new"), 0)

    def test_source_normalization(self):
        def req(host):
            return Request({"type": "http", "client": (host, 1234),
                            "headers": [(b"x-forwarded-for", b"1.2.3.4")]})
        self.assertEqual(source_identity(req("::ffff:192.0.2.1")), "192.0.2.1")
        self.assertEqual(source_identity(req("2001:db8::123")), "2001:db8::/64")
        self.assertEqual(source_identity(req("2001:db8::456")), "2001:db8::/64")
        self.assertEqual(source_identity(req("invalid")), "unknown")

    def test_settings_require_business_and_credential_separation(self):
        with self.assertRaises(ValueError):
            config(business_enabled=False)
        with self.assertRaises(ValueError):
            config(llm_api_key="b"*40)


class GuardTests(unittest.IsolatedAsyncioTestCase):
    async def test_auth_body_validation_and_spoofed_forward_header(self):
        app, clock = make_app()
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as c:
            # A malformed credential attempt still spends an auth token.
            first = await c.post("/auth/login", json={})
            self.assertEqual(first.status_code, 422)
            second = await c.post("/auth/login", json={"question": "ok"})
            self.assertEqual(second.status_code, 200)
            third = await c.post("/auth/login", headers={"X-Forwarded-For": "192.0.2.99"},
                                 json={"question": "ok"})
            self.assertEqual(third.status_code, 429)
            self.assertEqual(third.json()["code"], "BUSINESS_RATE_LIMITED")
            self.assertEqual(third.headers["Retry-After"], "1")
            self.assertEqual(third.headers["X-Request-ID"], third.json()["request_id"])
            clock[0] = 1
            self.assertEqual((await c.post("/auth/login", json={"question": "ok"})).status_code, 200)

    async def test_per_user_and_shared_compute_budget(self):
        app, clock = make_app()
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as c:
            a, b = {"X-Test-Owner": "alice"}, {"X-Test-Owner": "bob"}
            url = "/sessions/one/messages"
            self.assertEqual((await c.post(url, json={"question": "ok"}, headers=a)).status_code, 200)
            stream = await c.post("/sessions/two/messages/stream", json={"question": "ok"}, headers=a)
            self.assertEqual(stream.status_code, 429)
            self.assertEqual((await c.post(url, json={"question": "ok"}, headers=b)).status_code, 200)
            for _ in range(2):
                self.assertEqual((await c.get("/sessions", headers=a)).status_code, 200)
            self.assertEqual((await c.get("/sessions", headers=a)).status_code, 429)
            clock[0] = 1
            r = await c.get("/sessions", headers=a)
            self.assertEqual(r.status_code, 200)
            self.assertEqual(r.headers["Cache-Control"], "no-store")
            self.assertEqual(r.headers["X-Content-Type-Options"], "nosniff")

    async def test_json_limit_declared_and_chunked(self):
        app, _ = make_app()
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as c:
            url = "/sessions/one/messages"
            headers = {"X-Test-Owner": "alice", "Content-Type": "application/json"}
            self.assertEqual((await c.post(url, headers=headers, content=b"x"*1025)).status_code, 413)
            async def chunks():
                yield b"x"*512
                yield b"x"*513
            r = await c.post(url, headers=headers, content=chunks())
            self.assertEqual(r.status_code, 413)
            self.assertEqual(r.json()["code"], "BODY_TOO_LARGE")
            self.assertEqual((await c.post(url, headers=headers, json={"question": "ok"})).status_code, 200)

    async def test_slow_json_timeout_and_slots_released(self):
        app, _ = make_app(business_json_timeout_seconds=.02)
        async def slow():
            yield b"{"
            await asyncio.sleep(5)
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as c:
            r = await c.post("/sessions/one/messages", content=slow(),
                             headers={"X-Test-Owner": "alice", "Content-Type": "application/json"})
            self.assertEqual(r.status_code, 408)
            self.assertEqual(r.json()["code"], "BODY_TIMEOUT")
            self.assertEqual(app.state.business_guard.body_slots._value, 16)
            r = await c.post("/sessions/one/messages", headers={"X-Test-Owner":"alice"},
                             json={"question":"ok"})
            self.assertEqual(r.status_code, 200)

    async def test_raw_upload_and_legacy_are_not_json_limited(self):
        app, _ = make_app()
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as c:
            r = await c.post("/knowledge-bases/one/documents", content=b"x"*2048,
                             headers={"X-Test-Owner": "alice", "Content-Type":"text/plain"})
            self.assertEqual(r.status_code, 200)
            self.assertEqual(r.json()["bytes"], 2048)
            r = await c.post("/legacy", json={"question":"x"*2048})
            self.assertEqual(r.status_code, 200)

    async def test_compressed_json_rejected(self):
        app, _ = make_app()
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as c:
            r = await c.post("/sessions/one/messages", content=b"fake", headers={
                "X-Test-Owner":"alice", "Content-Type":"application/json", "Content-Encoding":"gzip"})
            self.assertEqual(r.status_code, 415)

    async def test_disabled_guard_preserves_existing_routes(self):
        app, _ = make_app()
        app.state.business_guard = None
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as c:
            for _ in range(4):
                r = await c.post("/auth/login", json={"question": "x"*2048})
                self.assertEqual(r.status_code, 200)

    async def test_concurrent_calls_do_not_overspend(self):
        app, _ = make_app(business_user_burst=4)
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as c:
            results = await asyncio.gather(*(c.get("/sessions", headers={"X-Test-Owner":"alice"})
                                             for _ in range(20)))
            self.assertEqual(sum(r.status_code == 200 for r in results), 4)
            self.assertEqual(sum(r.status_code == 429 for r in results), 16)


if __name__ == "__main__":
    unittest.main()
