"""Request-local, synchronous wall-clock instrumentation for retrieval.

Nested phases use distinct names. No CUDA synchronization is added: encode/predict
already return CPU arrays; these are host-observed durations, not GPU kernel time.
"""
from contextlib import contextmanager
from contextvars import ContextVar
from time import perf_counter

_current = ContextVar("retrieval_timing", default=None)

DETAIL_KEYS = (
    "dense_lock_wait", "query_encode", "query_vector_validation",
    "faiss_search", "dense_result_processing", "rerank_lock_wait",
    "rerank_predict", "rerank_result_processing",
    "sqlite_connect", "sqlite_fetch", "sqlite_close", "sqlite_result_processing",
)

@contextmanager
def collect():
    values = dict.fromkeys(DETAIL_KEYS, 0.0)
    token = _current.set(values)
    try:
        yield values
    finally:
        _current.reset(token)

@contextmanager
def phase(name):
    values = _current.get()
    if values is None:
        yield
        return
    start = perf_counter()
    try:
        yield
    finally:
        values[name] += (perf_counter() - start) * 1000

@contextmanager
def timed_lock(lock, name):
    with phase(name):
        lock.acquire()
    try:
        yield
    finally:
        lock.release()
