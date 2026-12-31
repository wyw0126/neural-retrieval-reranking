"""Public search cache tests independent of model, LLM and database runtimes."""
import json
import os
from time import monotonic, sleep
import unittest
from uuid import uuid4

from app.config import Settings
from app.retrieval.results import SearchHit, SearchResponse
from app.retrieval.search_cache import SearchCache, cache_namespace, open_search_cache


class FakeError(Exception):
    pass


class FakeRedis:
    def __init__(self):
        self.values = {}
        self.failed = False
        self.write_failed = False

    def get(self, key):
        if self.failed:
            raise FakeError()
        value, expiry = self.values.get(key, (None, 0))
        return value if expiry > monotonic() else None

    def set(self, key, value, ex):
        if self.write_failed:
            raise FakeError()
        self.values[key] = (value, monotonic() + ex)


def make_result(query="test", k=4, n=1, rerank=True, trace=False):
    hits = tuple(SearchHit(i, "public passage " + str(i), 1/i,
                           1/i if rerank else None, i, i) for i in range(1, n+1))
    return SearchResponse(query, rerank, k, n, k, hits, {"total": 70.0, "retrieval": 40.0},
                          tuple(range(1, k+1)) if trace else None)


class CacheTests(unittest.TestCase):
    def setUp(self):
        self.redis = FakeRedis()
        self.cache = SearchCache(self.redis, "version-a", 60, 262144, (FakeError,))
        self.calls = 0

    def ask(self, query="test", k=4, n=1, rerank=True, cache=None, trace=False):
        def load():
            self.calls += 1
            return make_result(query, k, n, rerank, trace)
        return (cache or self.cache).search(query, k, n, rerank, load)

    def test_hit_skips_loader_and_timing_is_fresh(self):
        a = self.ask()
        b = self.ask()
        self.assertEqual(a.results, b.results)
        self.assertEqual(self.calls, 1)
        self.assertEqual(b.timings_ms["retrieval"], 0)
        self.assertEqual(b.timings_ms["reranking"], 0)
        self.assertGreaterEqual(b.timings_ms["cache_read"], 0)
        key = self.cache.key("test", 4, 1, True)
        data = json.loads(self.redis.get(key))
        self.assertNotIn("query", data)
        self.assertNotIn("timings_ms", data)

    def test_query_parameters_and_revision_are_distinct(self):
        self.ask()
        self.ask(query="different")
        self.ask(k=5)
        self.ask(n=2)
        self.ask(rerank=False)
        self.ask(cache=SearchCache(self.redis, "version-b", 60, 262144, (FakeError,)))
        self.assertEqual(self.calls, 6)

    def test_fail_open_read_write_and_recovery(self):
        self.redis.failed = True
        self.ask()
        self.assertFalse(self.redis.values)
        self.redis.failed = False
        self.redis.write_failed = True
        self.ask()
        self.redis.write_failed = False
        self.ask()
        self.ask()
        self.assertEqual(self.calls, 3)

    def test_corruption_and_size(self):
        key = self.cache.key("test", 4, 1, True)
        self.redis.set(key, b"bad json", ex=30)
        self.ask()
        self.ask()
        self.assertEqual(self.calls, 1)
        self.redis.set(key, b"x"*262145, ex=30)
        self.ask()
        self.assertEqual(self.calls, 2)
        small = SearchCache(self.redis, "small", 60, 1, (FakeError,))
        self.ask(cache=small)
        self.assertIsNone(self.redis.get(small.key("test", 4, 1, True)))

    def test_no_cache_on_loader_failure(self):
        def error():
            raise RuntimeError("retrieval failed")
        with self.assertRaises(RuntimeError):
            self.cache.search("test", 4, 1, True, error)
        self.assertFalse(self.redis.values)

    def test_trace_preserved(self):
        traced = SearchCache(self.redis, "trace", 60, 262144, (FakeError,), trace=True)
        self.ask(cache=traced, trace=True)
        b = self.ask(cache=traced, trace=True)
        self.assertEqual(b.dense_candidate_ids, (1, 2, 3, 4))
        self.assertEqual(self.calls, 1)

    def test_ttl_passed_and_miss_after_expiry(self):
        self.ask()
        key = self.cache.key("test", 4, 1, True)
        self.assertGreater(self.redis.values[key][1] - monotonic(), 59)
        self.redis.values[key] = (b"expired", 0)
        self.ask()
        self.assertEqual(self.calls, 2)


class CacheSettingsTests(unittest.TestCase):
    def test_defaults_and_revision(self):
        self.assertFalse(Settings(_env_file=None).retrieval_cache_enabled)
        with self.assertRaises(ValueError):
            Settings(_env_file=None, retrieval_cache_enabled=True,
                     retrieval_cache_redis_url="redis://localhost:16380/0")
        a = Settings(_env_file=None, retrieval_cache_enabled=True,
                     retrieval_cache_redis_url="redis://localhost:16380/0",
                     retrieval_cache_revision="r1")
        self.assertNotEqual(cache_namespace(a, {}),
                            cache_namespace(a.model_copy(update={"retrieval_cache_revision": "r2"}), {}))

    def test_cannot_share_rate_instance_even_on_different_db(self):
        with self.assertRaises(ValueError):
            Settings(_env_file=None, business_enabled=True, business_security_enabled=True,
                     agent_enabled=True, agent_memory_backend="postgres",
                     business_database_url="postgresql://unused", business_jwt_secret="b"*40,
                     business_rate_backend="redis", business_rate_redis_url="redis://localhost:16379/0",
                     retrieval_cache_enabled=True, retrieval_cache_revision="r1",
                     retrieval_cache_redis_url="redis://localhost:16379/1")


@unittest.skipUnless(os.getenv("TEST_RETRIEVAL_CACHE_REDIS_URL"), "requires dedicated test cache Redis")
class RealRedisCacheTests(unittest.TestCase):
    def test_cross_client_hit_and_expiry(self):
        settings = Settings(_env_file=None, retrieval_cache_enabled=True,
                            retrieval_cache_redis_url=os.environ["TEST_RETRIEVAL_CACHE_REDIS_URL"],
                            retrieval_cache_revision=uuid4().hex, retrieval_cache_ttl_seconds=2)
        calls = []
        def load():
            calls.append(1)
            return make_result()
        with open_search_cache(settings, {}) as a, open_search_cache(settings, {}) as b:
            first = a.search("test", 4, 1, True, load)
            key = a.key("test", 4, 1, True)
            # Explicitly verify connectivity and write, not just fail-open behavior.
            self.assertGreater(a.client.ttl(key), 0)
            second = b.search("test", 4, 1, True, load)
            self.assertEqual(first.results, second.results)
            self.assertEqual(len(calls), 1)
            sleep(2.2)
            b.search("test", 4, 1, True, load)
            self.assertEqual(len(calls), 2)
