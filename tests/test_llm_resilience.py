"""Offline fault injection; no paid provider, models, or database."""
import asyncio
import json
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import httpx

from app.config import Settings
from app.llm.client import LLMClient
from app.llm.exceptions import LLMCircuitOpen, LLMRequestError, LLMResponseError
from app.llm.resilience import CircuitBreaker, retry_delay
from app.llm.schemas import ChatMessage

MESSAGES = [ChatMessage(role="user", content="Return OK")]


def settings(**overrides):
    return Settings(_env_file=None, **{
        "llm_base_url": "https://example.test/v1", "llm_api_key": "test-key",
        "llm_model": "test-model", "llm_resilience_enabled": True,
        "llm_circuit_failure_threshold": 2, "llm_circuit_cooldown_seconds": 5,
        "llm_max_retries": 0, **overrides})


def success():
    return httpx.Response(200, json={"choices": [
        {"message": {"content": "OK"}, "finish_reason": "stop"}]})


class BreakerTests(unittest.TestCase):
    def test_late_completion_cannot_close_new_epoch(self):
        now = [0]
        b = CircuitBreaker(1, 5, clock=lambda: now[0])
        old, failing = b.admit(), b.admit()
        b.finish(failing, "failure")
        b.finish(old, "success")
        self.assertEqual(b.state, "open")
        with self.assertRaises(LLMCircuitOpen) as e:
            b.admit()
        self.assertEqual(e.exception.retry_after, 5)
        now[0] = 5
        probe = b.admit()
        with self.assertRaises(LLMCircuitOpen):
            b.admit()
        b.finish(probe, "success")
        self.assertEqual(b.state, "closed")
        self.assertEqual(b.failures, 0)

    def test_failed_probe_reopens(self):
        now = [0]
        b = CircuitBreaker(1, 2, clock=lambda: now[0])
        b.finish(b.admit(), "failure")
        now[0] = 2
        b.finish(b.admit(), "failure")
        self.assertEqual(b.until, 4)
        self.assertEqual(b.state, "open")

    def test_retry_after(self):
        with patch("app.llm.resilience.uniform", return_value=0.2):
            self.assertEqual(retry_delay(1, 8, "3"), 3)
            self.assertIsNone(retry_delay(1, 8, "120"))
            self.assertEqual(retry_delay(1, 8, "invalid"), 0.2)
            self.assertEqual(retry_delay(1, 8, "-1"), 0.2)


class ClientTests(unittest.IsolatedAsyncioTestCase):
    async def test_500_opens_and_recovers_single_probe(self):
        calls = []
        probe_entered, release = asyncio.Event(), asyncio.Event()
        now = [0]

        async def handler(request):
            calls.append(request)
            if len(calls) <= 2:
                return httpx.Response(500)
            probe_entered.set()
            await release.wait()
            return success()

        async with LLMClient(settings(), transport=httpx.MockTransport(handler)) as c:
            c.breaker.clock = lambda: now[0]
            for _ in range(2):
                with self.assertRaises(LLMRequestError):
                    await c.chat(MESSAGES)
            for _ in range(10):
                with self.assertRaises(LLMCircuitOpen):
                    await c.chat(MESSAGES)
            self.assertEqual(len(calls), 2)
            now[0] = 5
            task = asyncio.create_task(c.chat(MESSAGES))
            await asyncio.wait_for(probe_entered.wait(), 1)
            try:
                with self.assertRaises(LLMCircuitOpen):
                    await c.chat(MESSAGES)
            finally:
                release.set()
                await task
            self.assertEqual(c.breaker.state, "closed")
            self.assertEqual((await c.chat(MESSAGES)).content, "OK")
            self.assertEqual(len(calls), 4)

    async def test_cancelled_probe_releases_half_open(self):
        now = [0]
        entered = asyncio.Event()
        async def handler(request):
            entered.set()
            await asyncio.Event().wait()
        async with LLMClient(settings(), transport=httpx.MockTransport(handler)) as c:
            c.breaker.clock = lambda: now[0]
            for _ in range(2):
                c.breaker.finish(c.breaker.admit(), "failure")
            now[0] = 5
            probe = asyncio.create_task(c.chat(MESSAGES))
            await asyncio.wait_for(entered.wait(), 1)
            probe.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await probe
            self.assertEqual(c.breaker.state, "open")
            self.assertEqual(c.breaker.until, 10)

    async def test_retry_is_bounded_by_breaker(self):
        calls = []
        def handler(request):
            calls.append(1)
            return httpx.Response(503)
        async with LLMClient(settings(llm_max_retries=5), transport=httpx.MockTransport(handler)) as c:
            with patch("app.llm.client.retry_delay", return_value=0):
                with self.assertRaises(LLMRequestError):
                    await c.chat(MESSAGES)
            self.assertEqual(len(calls), 2)
            self.assertEqual(c.breaker.state, "open")

    async def test_auth_error_never_retried_or_counted(self):
        calls = []
        def handler(request):
            calls.append(1)
            return httpx.Response(401, text="private")
        async with LLMClient(settings(llm_max_retries=2), transport=httpx.MockTransport(handler)) as c:
            with self.assertRaises(LLMRequestError) as e:
                await c.chat(MESSAGES)
            self.assertEqual(e.exception.status_code, 401)
            self.assertNotIn("private", str(e.exception))
            self.assertEqual(c.breaker.failures, 0)
            self.assertEqual(len(calls), 1)

    async def test_retry_after_exceeds_budget(self):
        calls = []
        def handler(request):
            calls.append(1)
            return httpx.Response(429, headers={"Retry-After": "120"})
        async with LLMClient(settings(llm_max_retries=2), transport=httpx.MockTransport(handler)) as c:
            with self.assertRaises(LLMRequestError) as e:
                await c.chat(MESSAGES)
            self.assertEqual(e.exception.status_code, 429)
            self.assertEqual(len(calls), 1)

    async def test_retry_then_success(self):
        calls = []
        def handler(request):
            calls.append(1)
            return httpx.Response(502) if len(calls) == 1 else success()
        async with LLMClient(settings(llm_max_retries=2), transport=httpx.MockTransport(handler)) as c:
            with patch("app.llm.client.retry_delay", return_value=0):
                result = await c.chat(MESSAGES)
            self.assertEqual(result.attempts, 2)
            self.assertEqual(c.breaker.failures, 0)

    async def test_hard_timeout_even_if_transport_does_not_timeout(self):
        async def handler(request):
            await asyncio.Event().wait()
        async with LLMClient(settings(llm_timeout=0.02, llm_circuit_failure_threshold=1),
                             transport=httpx.MockTransport(handler)) as c:
            with self.assertRaises(LLMRequestError):
                await asyncio.wait_for(c.chat(MESSAGES), 1)
            self.assertEqual(c.breaker.state, "open")

    async def test_invalid_response_does_not_retry(self):
        calls = []
        def handler(request):
            calls.append(1)
            return httpx.Response(200, text="<html>bad gateway</html>")
        async with LLMClient(settings(llm_max_retries=2), transport=httpx.MockTransport(handler)) as c:
            with self.assertRaises(LLMResponseError):
                await c.chat(MESSAGES)
            self.assertEqual(len(calls), 1)

    async def test_disabled_maintains_baseline(self):
        calls = []
        def handler(request):
            calls.append(1)
            return httpx.Response(503)
        async with LLMClient(settings(llm_resilience_enabled=False, llm_max_retries=2),
                             transport=httpx.MockTransport(handler)) as c:
            async def no_sleep(_):
                pass
            with patch("app.llm.client.asyncio.sleep", no_sleep):
                with self.assertRaises(LLMRequestError):
                    await c.chat(MESSAGES)
            self.assertIsNone(c.breaker)
            self.assertEqual(len(calls), 3)


class AdmissionTests(unittest.IsolatedAsyncioTestCase):
    async def test_agent_circuit_api_status(self):
        from fastapi import FastAPI, Request
        from app.api.agent import await_agent_task
        app = FastAPI()
        request = Request({"type": "http", "app": app, "state": {}})
        async def fail():
            raise LLMCircuitOpen(9)
        result = await await_agent_task(request, asyncio.create_task(fail()), timeout=1)
        self.assertEqual(result.status_code, 503)
        self.assertEqual(result.headers["Retry-After"], "9")
        self.assertEqual(json.loads(result.body)["code"], "LLM_CIRCUIT_OPEN")

    async def test_rag_circuit_api_status(self):
        from fastapi import FastAPI, Request
        from app.api.rag import rag
        from app.schemas import SearchRequest
        app = FastAPI()
        app.state.rag_slots = asyncio.Semaphore(1)
        app.state.rag_tasks = set()
        request = Request({"type": "http", "app": app, "state": {}})
        async def fail(*args, **kwargs):
            raise LLMCircuitOpen(7)
        engine = SimpleNamespace(settings=settings(), answer=fail)
        result = await rag(SearchRequest(query="question"), request, engine)
        self.assertEqual(result.status_code, 503)
        self.assertEqual(result.headers["Retry-After"], "7")
        self.assertEqual(json.loads(result.body)["code"], "LLM_CIRCUIT_OPEN")
        self.assertFalse(app.state.rag_slots.locked())

    async def test_agent_timeout_does_not_release_running_slot(self):
        from fastapi import FastAPI, Request
        from app.api.agent import start_agent_task, await_agent_task
        app = FastAPI()
        app.state.agent_slots = asyncio.Semaphore(1)
        app.state.agent_tasks = set()
        request = Request({"type": "http", "app": app, "state": {}})
        release = asyncio.Event()
        async def slow():
            await release.wait()
            return "completed"
        task = await start_agent_task(request, slow)
        try:
            result = await await_agent_task(request, task, timeout=0.01)
            self.assertEqual(result.status_code, 504)
            self.assertIsNone(await start_agent_task(request, slow))
            self.assertFalse(task.done())
        finally:
            release.set()
            await task
        self.assertFalse(app.state.agent_slots.locked())
        self.assertEqual(len(app.state.agent_tasks), 0)


if __name__ == "__main__":
    unittest.main()
