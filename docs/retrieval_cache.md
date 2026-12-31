# M8.4a — Public retrieval results: Redis cache-aside

References:
- [Redis cache-aside](https://redis.io/docs/latest/develop/use-cases/cache-aside/) — GET, SET EX, TTL, source-of-truth fallback.
- [Redis query cache tutorial](https://redis.io/tutorials/howtos/solutions/microservices/caching/) — hash all query parameters.
- [LlamaIndex ingestion pipeline](https://github.com/run-llama/llama_index/blob/main/llama-index-core/llama_index/core/ingestion/pipeline.py) — version/input-aware reuse of computed transformations; inspiration, not a retrieval-result cache.
- [LangChain Redis](https://github.com/langchain-ai/langchain-redis) — Redis-backed exact and semantic LLM caching; this service intentionally does not cache LLM answers.

Opt in with:
```dotenv
RETRIEVAL_CACHE_ENABLED=true
RETRIEVAL_CACHE_REDIS_URL=redis://:PASSWORD@127.0.0.1:16380/0
RETRIEVAL_CACHE_REVISION=msmarco-e2-e6-ivf-v1
RETRIEVAL_CACHE_TTL_SECONDS=300
RETRIEVAL_CACHE_TIMEOUT_SECONDS=0.1
RETRIEVAL_CACHE_POOL_SIZE=16
RETRIEVAL_CACHE_MAX_BYTES=262144
```

Install `requirements-cache.txt` (already satisfied by the Redis rate-limit requirements).
Use a separate Redis **server instance**, not merely a different logical DB, from
the rate limiter. Separate memory budgets; use `allkeys-lru` and `maxmemory 128mb`
for the disposable cache instance, `noeviction` for quota storage. Bind loopback,
require authentication; no persistence needed for the search cache. The settings
validator rejects identical configured host/port but cannot identify DNS aliases.

## Boundaries and consistency

- Only public MS MARCO search/retrieve (including public Agent and RAG tools).
  Private knowledge search retains its existing authorized versioned FAISS
  snapshot cache. Caller-supplied rerank documents, sessions, JWT, raw prompts,
  and model answers never enter this result cache.
- Cache key hashes exact query, effective retrieve/result Top-K and rerank flag.
  Namespace hashes model/index paths, loaded model metadata, inference settings,
  trace mode and explicit deployment revision. **Bump revision** after replacing
  any model, index, corpus, scoring algorithm, or cache format, including files
  changed at the same path. All replicas must agree. Old keys expire naturally.
  Query hashing is not anonymization. Cache access must stay private.
- Cache payload contains only public ranked passages, scores, ranks, counts and
  optional dense trace IDs; no raw query field, no saved execution timings. Hit
  reconstructs native SearchResponse and returns fresh timings, zeros skipped
  native phases. Disabled mode retains prior exact response and timings.
- On miss, computation uses the original validation and retrieval semaphore.
  Successful empty results can be cached for the same TTL. Errors are never cached.
  Read/write errors, invalid payloads and oversized payloads do not block core
  retrieval. Redis socket timeouts are bounded, with no automatic retries.
  Cache mode is fail-open, contrasting the fail-closed quota subsystem.
- The cache client is synchronous, used by the existing worker-thread
  search path; no blocking network calls in the ASGI event loop.
  Redis client/pool are created once and closed at app shutdown.
- No distributed locks, semantic matching, or single-flight claims. Concurrent
  identical misses can compute independently; existing native semaphore bounds
  concurrent inference. No write-through cache for mutable private documents.
- Metrics: `nrr_retrieval_cache_enabled`, `nrr_retrieval_cache_operations_total{outcome}`
  (hit, miss, invalid, read_error, write, write_error, oversize). Labels contain no
  query, model name or user information. Response timing keys cache_read/cache_write
  appear only in enabled mode. For retrieval/Agent algorithm evaluations disable
  cache; warm-cache latency is not comparable to cold inference.

## Tests

```bash
python -m compileall -q app tests
python -m unittest discover -s tests -p test_search_cache.py -v
# Explicitly select the cache-only test instance:
# export TEST_RETRIEVAL_CACHE_REDIS_URL=redis://127.0.0.1:16380/0
python -m unittest discover -s tests -p test_search_cache.py -v
```

The optional real Redis test checks independent clients, TTL and hit reuse;
random namespace and short TTL avoid touching other keys. Mock tests check
parameter/revision separation, fresh timings, invalid data and fail-open recovery.
Full retrieval regression and real API latency benchmarks require the installed
model/index and are separate from these tests.
