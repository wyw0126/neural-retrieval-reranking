# M8.2b — CPU FAISS snapshots for private knowledge bases

No schema changes. PostgreSQL remains the source of truth, private indices never
modify or read the public MS MARCO index. Default search mode stays exact;
set KNOWLEDGE_SEARCH_BACKEND=faiss before FastAPI startup to opt in.
The CPU IndexFlatIP snapshot is exact over normalized vectors, not approximate IVF.

## Scope, lifecycle and bounds
- Snapshot key: (owner UUID, knowledge-base UUID, content_version, model fingerprint, dim).
- Authorize with the database base-row lock before reading any cache entry.
- Cache miss reads private ready chunk IDs and embeddings only, closes the DB
  transaction, builds the snapshot and recalls. Hit skips the vector transfer.
- Fetch only Top-K candidate text/provenance under a new authorization/version
  check; release DB before reranking. Final version check before returning/publishing.
- Invalidation under the existing write lock on upload/index/delete. Other
  workers validate against the database version on every read. A stale in-flight
  request returns 409 (or 404 on base deletion); never falls back to public corpus.
- Per-process LRU defaults to 8 bases and 64 MiB of estimated vector+ID payload
  (not a process RSS limit); oversized entries serve that request without caching.
  Active requests can hold evicted snapshots briefly. Cache retains no raw text.
- Restart rebuilds lazily from durable embeddings. Concurrent misses can rebuild
  independently; no distributed cache or single-flight claimed.
- Maximum 4096 ready chunks per base is unchanged. Exact baseline still available.
  Avoid silently switching a requested FAISS backend to exact on failure.
- Vector score rounding can differ slightly between backends; exact score ties
  use ascending chunk ID. Cache-specific timings exposed in search response:
  cache_status, search_backend, snapshot_read, recall_stage, query_encode,
  vector_search, candidate_lookup, rank_stage, finalize, total.

## Verification
```bash
python -m compileall -q app migrations tests
python -m pytest -v tests/test_knowledge_index_cache.py tests/test_knowledge_search.py \
    tests/test_knowledge_vectors.py tests/test_knowledge_api.py \
    tests/test_conversation_api.py -rs
```
Use disposable TEST_BUSINESS_DATABASE_URL for PostgreSQL coverage. Both exact and
FAISS modes are tested with stub encoders. CPU FAISS must be installed to run its
tests. Cross-worker and in-flight invalidation covered by SQLite integration,
PostgreSQL restart by real DB integration. No remote LLM/GPU calls in these tests.

## Synthetic vector microbenchmark
```bash
OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 \
python -m scripts.evaluation.benchmark_knowledge_index \
    --chunks 100 1000 4096 --queries 100 --threads 1
```
Reports cold build, baseline reconstruction and exact score time, warm FAISS search,
top-k agreement and estimated snapshot payload. Excludes DB, encoder, reranker,
HTTP, contention; not an end-to-end capacity claim. Final real-model API testing
should compare repeated queries on the same private dataset with backend fixed.
