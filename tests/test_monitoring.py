"""Local monitoring contracts, with optional real prometheus-client exposition tests."""
import asyncio
import importlib.util
import threading
import unittest
from types import SimpleNamespace

import httpx
from fastapi.testclient import TestClient
from pydantic import BaseModel, ValidationError

from app.config import Settings
from app.main import create_app
from app.agent.progress import instrument
from app.conversation.sse import ProgressBuffer, stream_events
from app.llm.client import LLMClient
from app.llm.schemas import ChatMessage
from app.observability.metrics import Metrics, current, retrieval_slot

TOKEN = "metrics-test-" + "z"*40
MESSAGES = [ChatMessage(role="user", content="private-prompt-marker")]
HAVE_PROM = importlib.util.find_spec("prometheus_client") is not None


def config(**kwargs):
    return Settings(_env_file=None, **kwargs)


class CounterRecorder:
    def __init__(self):
        self.values = {}
    def labels(self, *labels):
        return SimpleNamespace(inc=lambda n=1: self.add(labels, n),
                               observe=lambda n: self.add(labels, n))
    def inc(self, n=1):
        self.add((), n)
    def observe(self, n):
        self.add((), n)
    def add(self, labels, n):
        self.values[labels] = self.values.get(labels, 0) + n


class MonitoringContracts(unittest.IsolatedAsyncioTestCase):
    async def test_disabled_endpoint_and_config(self):
        app = create_app(config(), engine_factory=lambda _: object())
        with TestClient(app) as client:
            self.assertEqual(client.get("/metrics").status_code, 404)
            self.assertEqual(client.get("/health").status_code, 200)
        for options in ({"metrics_token": "short"}, {"metrics_token": TOKEN, "agent_api_key": TOKEN}):
            with self.assertRaises(ValidationError):
                config(metrics_enabled=True, **options)

    async def test_context_isolated_and_slot_lifetime(self):
        seen = []
        fake = SimpleNamespace(queue=CounterRecorder(), begin=lambda pool: 1,
                              end=lambda pool, started, outcome: seen.append((pool, outcome)),
                              observe_node=lambda *args: seen.append(args))
        slot = threading.BoundedSemaphore(1)
        marker = current.set(fake)
        try:
            def work():
                with retrieval_slot(slot):
                    raise RuntimeError("fake failure")
            with self.assertRaises(RuntimeError):
                await asyncio.to_thread(work)
            async def good(_):
                return 42
            self.assertEqual(await instrument("retrieve", good)({}), 42)
        finally:
            current.reset(marker)
        self.assertIn(("retrieval", "error"), seen)
        self.assertTrue(slot.acquire(blocking=False))
        slot.release()
        self.assertTrue(any(row[:2] == ("retrieve", "completed") for row in seen))
        self.assertIsNone(current.get())

    async def test_sse_actual_terminal_and_incomplete(self):
        fake = SimpleNamespace(sse=CounterRecorder(), sse_seconds=CounterRecorder())
        marker = current.set(fake)
        async def failure():
            return "error", {"http_status":504}
        try:
            result = [e async for e in stream_events(ProgressBuffer(), failure, "example")]
            self.assertTrue(result[-1].startswith("event: error"))
            stream = stream_events(ProgressBuffer(), failure, "other")
            await anext(stream)
            await stream.aclose()
            self.assertEqual(fake.sse.values, {("error",):1, ("incomplete",):1})
        finally:
            current.reset(marker)

    async def test_actual_provider_retry_usage_and_schema_repair(self):
        class Answer(BaseModel):
            answer: str
        counts, usage, calls = CounterRecorder(), [], []
        fake = SimpleNamespace(llm=counts, llm_retries=CounterRecorder(),
                               llm_json_repairs=CounterRecorder(), observe_usage=lambda u: usage.append(u))
        def handler(_):
            calls.append(1)
            if len(calls) == 1:
                return httpx.Response(429)
            content = '{"answer":4}' if len(calls) == 2 else '{"answer":"ok"}'
            return httpx.Response(200, json={"choices":[{"message":{"content":content},"finish_reason":"stop"}],
                                    "usage":{"prompt_tokens":3,"completion_tokens":2,"total_tokens":5}})
        marker = current.set(fake)
        try:
            settings = config(llm_base_url="http://localhost/v1", llm_model="fake",
                              llm_max_retries=1, llm_json_retries=1)
            async with LLMClient(settings, transport=httpx.MockTransport(handler)) as client:
                value, result = await client.chat_json(MESSAGES, Answer)
            self.assertEqual(value.answer, "ok")
            self.assertEqual(result.attempts, 3)
            self.assertEqual(fake.llm_retries.values[()], 1)
            self.assertEqual(fake.llm_json_repairs.values[()], 1)
            self.assertEqual(sum(u.total_tokens for u in usage), 10)
            self.assertEqual(set(counts.values), {("http_4xx",),("success",)})
        finally:
            current.reset(marker)


@unittest.skipUnless(HAVE_PROM, "install requirements-monitoring.txt")
class PrometheusContracts(unittest.TestCase):
    def test_auth_route_cardinality_and_registry_isolation(self):
        settings = config(metrics_enabled=True, metrics_token=TOKEN)
        app = create_app(settings, engine_factory=lambda _: object())
        headers = {"Authorization":"Bearer "+TOKEN}
        with TestClient(app) as client:
            self.assertEqual(client.get("/metrics").status_code, 401)
            self.assertEqual(client.get("/metrics", headers={"Authorization":"Bearer wrong"}).status_code, 401)
            self.assertEqual(client.get("/health").status_code, 200)
            for path in ("/private-path-a", "/private-path-b"):
                self.assertEqual(client.get(path).status_code, 404)
            scrape = client.get("/metrics", headers=headers)
            self.assertEqual(scrape.status_code, 200)
            self.assertIn('nrr_http_requests_total{method="GET",route="<unmatched>",status="404"} 2.0', scrape.text)
            self.assertIn("nrr_http_inflight 0.0", scrape.text)
            self.assertNotIn("private-path-a", scrape.text)
            self.assertNotIn(TOKEN, scrape.text)
            self.assertNotIn('route="/metrics"', scrape.text)
        # Same Settings may initialize independent applications without duplicate registries.
        with TestClient(create_app(settings, engine_factory=lambda _: object())) as client:
            self.assertNotIn('route="/health"',client.get("/metrics",headers=headers).text)

    def test_actual_collector_counts(self):
        metrics = Metrics(config(metrics_enabled=True, metrics_token=TOKEN))
        metrics.observe_node("retrieve","completed",100)
        metrics.observe_node("private-node", "completed", 30)
        started = metrics.begin("agent")
        metrics.end("agent",started,"success")
        self.assertEqual(metrics.registry.get_sample_value("nrr_work_active",{"pool":"agent"}),0)
        self.assertEqual(metrics.registry.get_sample_value("nrr_agent_node_duration_seconds_count",{"node":"retrieve","outcome":"success"}),1)
        self.assertIsNone(metrics.registry.get_sample_value("nrr_agent_node_duration_seconds_count",{"node":"private-node","outcome":"success"}))


if __name__ == "__main__":
    unittest.main()
