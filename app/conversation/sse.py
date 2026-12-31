"""Bounded, lossy stage delivery; terminal result is never part of the lossy queue."""
import asyncio
import json
from math import isfinite
from time import perf_counter
from app.observability.metrics import current


STAGES = frozenset({"claim", "replay", "resolve", "route", "direct", "unsupported",
                    "rewrite", "retrieve", "context", "grade", "retry", "generate",
                    "validate", "refuse", "persist"})
STATES = frozenset({"started", "completed", "failed"})


def frame(kind, data):
    # JSON escaping keeps embedded CR/LF and user-supplied strings inside data.
    return f"event: {kind}\ndata: {json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(',', ':'))}\n\n"


class ProgressBuffer:
    def __init__(self, capacity=32):
        if capacity < 1:
            raise ValueError("Invalid progress capacity")
        self.queue = asyncio.Queue(maxsize=capacity)
        self.sequence = 0
        self.closed = False

    def emit(self, stage, state, elapsed_ms=None):
        if self.closed or stage not in STAGES or state not in STATES:
            return
        self.sequence += 1
        event = {"sequence": self.sequence, "stage": stage, "state": state}
        if isinstance(elapsed_ms, (int, float)) and isfinite(elapsed_ms) and elapsed_ms >= 0:
            event["elapsed_ms"] = round(elapsed_ms, 3)
        if self.queue.full():
            self.queue.get_nowait()
        self.queue.put_nowait(event)

    def close(self):
        self.closed = True
        while not self.queue.empty():
            self.queue.get_nowait()


async def stream_events(progress, wait_result, idempotency_key, *, heartbeat_seconds=10):
    """Cancel only the waiter on disconnect. wait_result must shield actual work."""
    metrics = current.get()
    started = perf_counter()
    outcome = "incomplete"
    waiter = asyncio.create_task(wait_result())
    reader = None
    try:
        yield frame("stream_open", {"idempotency_key": idempotency_key})
        reader = asyncio.create_task(progress.queue.get())
        while True:
            done, _ = await asyncio.wait({waiter, reader}, timeout=heartbeat_seconds,
                                         return_when=asyncio.FIRST_COMPLETED)
            if not done:
                yield ": heartbeat\n\n"
                continue
            if reader in done:
                event = reader.result()
                reader = None
                yield frame("stage", event)
            if waiter in done:
                # A pending queue getter may already own an event but not yet be done.
                if reader is not None:
                    reader.cancel()
                    await asyncio.gather(reader, return_exceptions=True)
                    if not reader.cancelled() and reader.exception() is None:
                        yield frame("stage", reader.result())
                    reader = None
                while not progress.queue.empty():
                    yield frame("stage", progress.queue.get_nowait())
                kind, payload = waiter.result()
                yield frame(kind, {"idempotency_key": idempotency_key, **payload})
                outcome = "done" if kind == "done" else "error"
                return
            if reader is None:
                reader = asyncio.create_task(progress.queue.get())
    finally:
        if metrics is not None:
            metrics.sse.labels(outcome).inc()
            metrics.sse_seconds.labels(outcome).observe(perf_counter()-started)
        progress.close()
        tasks = [task for task in (reader, waiter) if task is not None]
        for task in tasks:
            if not task.done():
                task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
