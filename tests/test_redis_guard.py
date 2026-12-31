"""Offline adapter/HTTP tests and opt-in real Redis integration."""
import asyncio
import os
import unittest
from collections import Counter
from types import SimpleNamespace
from uuid import uuid4

import httpx

from app.conversation.guard import BusinessRateBackendUnavailable
from app.conversation.redis_guard import RedisBusinessGuard, open_redis_guard
from test_business_guard import config, make_app


class BackendError(Exception):
    pass


class FakeLimiter:
    """Policy fake, not a test of Redis atomicity or Lua."""
    def __init__(self):
        self.counts = Counter()
        self.failed = False
        self.delay = 0

    async def hit(self, rule, *ids):
        if self.delay:
            await asyncio.sleep(self.delay)
        if self.failed:
            raise BackendError("simulated backend failure")
        self.counts[ids] += 1
        return self.counts[ids] <= rule

    async def get_window_stats(self, rule, *ids):
        return SimpleNamespace(reset_time=105.2)


def fake_guard(limiter, timeout=1):
    return RedisBusinessGuard(limiter, {"auth_source": 2, "auth_global": 3,
                                       "user": 3, "compute": 1},
                              timeout, (BackendError,), clock=lambda: 100)


class RedisAdapterTests(unittest.IsolatedAsyncioTestCase):
    async def test_policy_order_and_independent_counters(self):
        limiter = FakeLimiter()
        a, b = fake_guard(limiter), fake_guard(limiter)
        self.assertEqual(await a.check_user("alice", True), 0)
        self.assertEqual(await b.check_user("alice", True), 6)
        self.assertEqual(limiter.counts[("user", "alice")], 1)
        self.assertEqual(await b.check_user("bob", True), 0)
        self.assertEqual(await a.check_user("alice"), 0)
        self.assertEqual(await a.check_user("alice"), 0)
        self.assertEqual(await b.check_user("alice"), 6)
        self.assertEqual(await a.check_auth("ip1"), 0)
        self.assertEqual(await b.check_auth("ip1"), 0)
        self.assertEqual(await a.check_auth("ip1"), 6)
        self.assertEqual(await b.check_auth("ip2"), 0)
        self.assertEqual(await a.check_auth("ip3"), 6)
        # Specific quota spent although general policy denies.
        self.assertEqual(limiter.counts[("auth_source", "ip3")], 1)

    async def test_failure_and_timeout(self):
        limiter = FakeLimiter()
        guard = fake_guard(limiter, timeout=.01)
        limiter.failed = True
        with self.assertRaises(BusinessRateBackendUnavailable):
            await guard.check_auth("ip1")
        limiter.failed = False
        limiter.delay = 1
        with self.assertRaises(BusinessRateBackendUnavailable):
            await guard.check_user("alice")
        limiter.delay = 0
        self.assertEqual(await guard.check_user("alice"), 0)

    async def test_cancel_propagates(self):
        limiter = FakeLimiter()
        limiter.delay = 1
        task = asyncio.create_task(fake_guard(limiter).check_auth("ip"))
        await asyncio.sleep(0)
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task

    async def test_http_failure_and_legacy_compatibility(self):
        app, _ = make_app()
        limiter = FakeLimiter()
        app.state.business_guard = fake_guard(limiter)
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),
                                     base_url="http://test") as client:
            headers = {"X-Test-Owner": "alice"}
            self.assertEqual((await client.get("/sessions", headers=headers)).status_code, 200)
            limiter.failed = True
            for response in (
                await client.post("/auth/login", json={"question": "x"}),
                await client.get("/sessions", headers=headers),
            ):
                self.assertEqual(response.status_code, 503)
                self.assertEqual(response.json()["code"], "BUSINESS_RATE_BACKEND_UNAVAILABLE")
                self.assertEqual(response.headers["Retry-After"], "1")
                self.assertEqual(response.headers["Cache-Control"], "no-store")
            self.assertEqual((await client.post("/legacy", json={"question": "x"})).status_code, 200)
            limiter.failed = False
            self.assertEqual((await client.get("/sessions", headers=headers)).status_code, 200)


class RedisSettingsTests(unittest.TestCase):
    def test_opt_in_and_url(self):
        self.assertEqual(config().business_rate_backend, "memory")
        for args in (
            {"business_security_enabled": False, "business_rate_redis_url": "redis://localhost"},
            {"business_rate_redis_url": ""},
            {"business_rate_redis_url": "http://localhost"},
            {"business_rate_redis_url": "redis://localhost/?socket_timeout=100"},
            {"business_rate_redis_url": "redis://localhost:99999"},
        ):
            with self.assertRaises(ValueError):
                config(business_rate_backend="redis", **args)
        s = config(business_rate_backend="redis", business_rate_redis_url="redis://:secret@localhost/0")
        self.assertNotIn("secret@localhost", repr(s))


@unittest.skipUnless(os.getenv("TEST_RATE_LIMIT_REDIS_URL"), "requires explicitly configured test Redis")
class RealRedisTests(unittest.IsolatedAsyncioTestCase):
    def settings(self):
        return config(business_rate_backend="redis",
                      business_rate_redis_url=os.environ["TEST_RATE_LIMIT_REDIS_URL"],
                      business_rate_redis_prefix="nrr:test:" + uuid4().hex,
                      business_compute_rate_per_minute=4,
                      business_user_rate_per_minute=30,
                      business_rate_redis_timeout_seconds=3,
                      business_rate_redis_pool_size=32)

    async def test_shared_quota_and_restart(self):
        s = self.settings()
        async with open_redis_guard(s) as a, open_redis_guard(s) as b:
            waits = await asyncio.gather(*(
                (a if i % 2 else b).check_user("alice", True) for i in range(20)))
            self.assertEqual(waits.count(0), 4)
            self.assertEqual(sum(1 <= w <= 60 for w in waits), 16)
            self.assertEqual(await b.check_user("bob", True), 0)
        async with open_redis_guard(s) as reopened:
            self.assertGreater(await reopened.check_user("alice", True), 0)

    async def test_real_expiry(self):
        from limits import RateLimitItemPerSecond
        s = self.settings()
        async with open_redis_guard(s) as a, open_redis_guard(s) as b:
            # Exercise the same library fixed-window script with a short test
            # window; production rules are one minute. All test keys expire.
            a.rules["user"] = b.rules["user"] = RateLimitItemPerSecond(1)
            self.assertEqual(await a.check_user("alice"), 0)
            self.assertGreater(await b.check_user("alice"), 0)
            await asyncio.sleep(1.15)
            self.assertEqual(await b.check_user("alice"), 0)
