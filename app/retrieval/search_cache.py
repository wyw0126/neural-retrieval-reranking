"""Opt-in exact-query cache-aside for immutable public retrieval only.

Redis is disposable acceleration, not the source of truth. Private knowledge
search, caller-provided rerank documents and LLM outputs never use this cache.
"""
from contextlib import contextmanager
from dataclasses import replace
from hashlib import sha256
import json
from time import perf_counter

from pydantic import ValidationError

from app.observability.metrics import current
from app.retrieval.results import SearchHit, SearchResponse
from app.retrieval.timing import DETAIL_KEYS
from app.schemas import SearchResponse as ResponseSchema


def digest(value):
    return sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                             separators=(",", ":")).encode("utf-8")).hexdigest()


def cache_namespace(settings, model_info):
    # Explicit revision is the contract for model/index assets replaced in place.
    # Include effective configuration so different inference modes do not collide.
    return digest({
        "schema": 1, "revision": settings.retrieval_cache_revision,
        "model_info": model_info, "biencoder": str(settings.model_biencoder),
        "reranker": str(settings.model_reranker), "index": str(settings.faiss_index),
        "document_store": str(settings.document_store),
        "rerank_batch_size": settings.rerank_batch_size,
        "trace": settings.agent_evaluation_trace,
    })


def metric(outcome):
    metrics = current.get()
    if metrics is not None:
        metrics.retrieval_cache.labels(outcome).inc()


class SearchCache:
    def __init__(self, client, namespace, ttl, max_bytes, backend_errors, trace=False):
        self.client = client
        self.namespace = namespace
        self.ttl = ttl
        self.max_bytes = max_bytes
        self.backend_errors = backend_errors
        self.trace = trace

    def key(self, query, k, n, rerank):
        return "nrr:retrieve:v1:" + self.namespace + ":" + digest([query, k, n, rerank])

    def decode(self, raw, query, k, n, rerank):
        if len(raw) > self.max_bytes:
            raise ValueError("Oversized cache entry")
        data = json.loads(raw)
        if not isinstance(data, dict) or "query" in data or "timings_ms" in data:
            raise ValueError("Invalid cache entry")
        parsed = ResponseSchema.model_validate({**data, "query": query, "timings_ms": {}})
        if (parsed.use_reranker != rerank or parsed.requested_retrieve_top_k != k
                or parsed.requested_result_top_k != n or parsed.candidate_count > k
                or len(parsed.results) != min(n, parsed.candidate_count)):
            raise ValueError("Cache metadata mismatch")
        hits = parsed.results
        if (len({h.passage_id for h in hits}) != len(hits)
                or len({h.retrieval_rank for h in hits}) != len(hits)
                or any(h.rank != i or h.retrieval_rank > parsed.candidate_count
                       or (h.rerank_score is not None) != rerank
                       or (not rerank and h.retrieval_rank != i)
                       for i, h in enumerate(hits, 1))):
            raise ValueError("Invalid cached ranking")
        if rerank and any(a.rerank_score < b.rerank_score for a, b in zip(hits, hits[1:])):
            raise ValueError("Invalid cached rerank order")
        ids = parsed.dense_candidate_ids
        if self.trace != (ids is not None):
            raise ValueError("Invalid cached evaluation trace")
        if ids is not None and (len(ids) != parsed.candidate_count or len(set(ids)) != len(ids)
                                or any(ids[h.retrieval_rank - 1] != h.passage_id for h in hits)):
            raise ValueError("Invalid cached candidates")
        return SearchResponse(query, rerank, k, n, parsed.candidate_count,
                              tuple(SearchHit(**h.model_dump()) for h in hits), {},
                              tuple(ids) if ids is not None else None)

    def search(self, query, k, n, rerank, load):
        started = perf_counter()
        key = self.key(query, k, n, rerank)
        result = None
        redis_ok = True
        try:
            raw = self.client.get(key)
        except self.backend_errors:
            metric("read_error")
            redis_ok = False
        else:
            if raw is None:
                metric("miss")
            else:
                try:
                    result = self.decode(raw, query, k, n, rerank)
                except (ValueError, TypeError, ValidationError, UnicodeError):
                    metric("invalid")
                else:
                    metric("hit")
        read_ms = (perf_counter() - started) * 1000
        if result is not None:
            timings = dict.fromkeys((*DETAIL_KEYS, "queue", "retrieval", "document_lookup",
                                     "reranking", "result_assembly"), 0.0)
            timings.update(cache_read=read_ms, cache_write=0.0,
                           total=(perf_counter()-started)*1000)
            return replace(result, timings_ms=timings)
        # Never cache inference exceptions; real backend remains authoritative.
        result = load()
        write_started = perf_counter()
        if redis_ok:
            payload = ResponseSchema.model_validate(result).model_dump_json(
                exclude={"query", "timings_ms"}).encode("utf-8")
            if len(payload) > self.max_bytes:
                metric("oversize")
            else:
                try:
                    self.client.set(key, payload, ex=self.ttl)
                except self.backend_errors:
                    metric("write_error")
                else:
                    metric("write")
        timings = dict(result.timings_ms)
        timings.update(cache_read=read_ms, cache_write=(perf_counter()-write_started)*1000,
                       total=(perf_counter()-started)*1000)
        return replace(result, timings_ms=timings)


@contextmanager
def open_search_cache(settings, model_info):
    try:
        from redis import Redis, ConnectionPool
        from redis.backoff import NoBackoff
        from redis.retry import Retry
        from redis.exceptions import RedisError
    except ImportError:
        raise RuntimeError("Install requirements-rate-limit.txt or requirements-cache.txt") from None
    timeout = settings.retrieval_cache_timeout_seconds
    # Public search and Agent/RAG tools already run in worker threads. Use a
    # synchronous client there; do not put blocking Redis I/O on the ASGI loop.
    pool = ConnectionPool.from_url(
        settings.retrieval_cache_redis_url.get_secret_value(),
        socket_connect_timeout=timeout, socket_timeout=timeout,
        max_connections=settings.retrieval_cache_pool_size,
        retry=Retry(NoBackoff(), 0), retry_on_timeout=False,
    )
    client = Redis(connection_pool=pool)
    try:
        # No readiness dependency: cache outage must not stop core retrieval.
        yield SearchCache(client, cache_namespace(settings, model_info),
                          settings.retrieval_cache_ttl_seconds,
                          settings.retrieval_cache_max_bytes, (RedisError,),
                          trace=settings.agent_evaluation_trace)
    finally:
        client.close()
        pool.disconnect()
