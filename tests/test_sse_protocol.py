"""Dependency-light tests for SSE, bounded buffering and disconnect behavior."""
import asyncio
import json
import unittest

from app.conversation.sse import ProgressBuffer, frame, stream_events
from app.agent.progress import instrument, sink


class ProtocolTests(unittest.IsolatedAsyncioTestCase):
    async def test_stage_buffer_bounded_and_no_payload_leak(self):
        p = ProgressBuffer(2)
        p.emit("retrieve", "started")
        p.emit("retrieve", "completed", 1.23456)
        p.emit("generate", "started")
        p.emit("secret prompt", "started")
        self.assertEqual(p.queue.qsize(), 2)
        self.assertEqual(p.queue.get_nowait()["sequence"], 2)
        self.assertEqual(p.queue.get_nowait()["sequence"], 3)
        p.close()
        p.emit("validate", "completed")
        self.assertTrue(p.queue.empty())

    async def test_frame_escapes_newlines(self):
        value = "text\n\nevent: done\r\n中文"
        raw = frame("done", {"value": value})
        self.assertEqual(raw.count("\n"), 3)
        self.assertEqual(json.loads(raw.splitlines()[1][6:])["value"], value)

    async def test_order_terminal_and_heartbeat(self):
        p = ProgressBuffer()

        async def result():
            p.emit("retrieve", "started")
            await asyncio.sleep(.03)
            p.emit("persist", "completed")
            return "done", {"turn": {"value":"validated"}}

        events = [part async for part in stream_events(p, result, "key", heartbeat_seconds=.005)]
        self.assertTrue(events[0].startswith("event: stream_open"))
        self.assertIn(": heartbeat\n\n", events)
        self.assertTrue(events[-1].startswith("event: done"))
        self.assertIn('"stage":"persist"', "".join(events[:-1]))
        self.assertNotIn("validated", "".join(events[:-1]))
        self.assertTrue(p.closed)

    async def test_disconnect_cancels_only_waiter(self):
        p = ProgressBuffer()
        release, finished = asyncio.Event(), asyncio.Event()

        async def work():
            await release.wait()
            p.emit("persist", "completed")
            finished.set()
            return "done", {"turn": {}}

        task = asyncio.create_task(work())
        async def wait():
            return await asyncio.shield(task)

        generator = stream_events(p, wait, "key", heartbeat_seconds=.005)
        await anext(generator)
        self.assertEqual(await anext(generator), ": heartbeat\n\n")
        await generator.aclose()
        self.assertTrue(p.closed)
        self.assertFalse(task.done())
        release.set()
        await asyncio.wait_for(finished.wait(), 1)
        await task
        self.assertTrue(p.queue.empty())

    async def test_task_local_instrumentation(self):
        async def original(state):
            await asyncio.sleep(0)
            return state
        node = instrument("retrieve", original)
        async def call(progress):
            token = sink.set(progress.emit)
            try:
                await node({})
            finally:
                sink.reset(token)
        a, b = ProgressBuffer(), ProgressBuffer()
        await asyncio.gather(call(a), call(b), node({}))
        for buffer in (a,b):
            self.assertEqual(buffer.queue.get_nowait()["state"], "started")
            self.assertEqual(buffer.queue.get_nowait()["state"], "completed")
            self.assertTrue(buffer.queue.empty())


if __name__ == "__main__":
    unittest.main()
