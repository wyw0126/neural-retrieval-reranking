"""Optional task-local stage notifications. Never emit model input/output or evidence."""
from contextvars import ContextVar
from functools import wraps
from time import perf_counter
from app.observability.metrics import current

sink = ContextVar("agent_progress_sink", default=None)


def emit(stage, state, elapsed_ms=None):
    metrics = current.get()
    if metrics is not None:
        metrics.observe_node(stage, state, elapsed_ms)
    callback = sink.get()
    if callback is not None:
        callback(stage, state, elapsed_ms)


def instrument(name, node):
    @wraps(node)
    async def wrapped(state):
        started = perf_counter()
        emit(name, "started")
        try:
            result = await node(state)
        except Exception:
            emit(name, "failed", (perf_counter()-started)*1000)
            raise
        emit(name, "completed", (perf_counter()-started)*1000)
        return result
    return wrapped
