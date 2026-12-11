import threading
from concurrent.futures import ThreadPoolExecutor
import pytest
from app.retrieval.timing import collect, phase, timed_lock, DETAIL_KEYS


def test_nested_scope_reset():
    with collect() as outer:
        with phase("query_encode"):
            pass
        before = dict(outer)
        with collect() as inner:
            with phase("faiss_search"):
                pass
        assert outer == before
        assert inner["query_encode"] == 0
    assert set(outer) == set(DETAIL_KEYS)


def test_concurrent_isolation():
    barrier = threading.Barrier(2)
    def run(key):
        with collect() as values:
            barrier.wait(timeout=5)
            with phase(key):
                pass
            return values
    with ThreadPoolExecutor(2) as pool:
        a = pool.submit(run, "query_encode")
        b = pool.submit(run, "faiss_search")
        x, y = a.result(), b.result()
    assert x is not y
    assert x["faiss_search"] == y["query_encode"] == 0
    assert x["query_encode"] >= 0 and y["faiss_search"] >= 0


def test_release_after_error():
    lock = threading.Lock()
    with collect() as values:
        with pytest.raises(RuntimeError):
            with timed_lock(lock, "dense_lock_wait"):
                raise RuntimeError("failure")
        assert not lock.locked()
        assert values["dense_lock_wait"] >= 0


def test_no_active_scope():
    with phase("query_encode"):
        pass
