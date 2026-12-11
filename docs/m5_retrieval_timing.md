# M5.2.1 Retrieval latency instrumentation

No change to model, candidate order, batch size, locks or index. Existing timing keys preserved. Request-local ContextVar is created inside synchronous RetrievalEngine.search, including when invoked in a worker thread by RAG/Agent. No global mutable last-request record. All detailed keys default to zero, including skipped reranking. Existing SearchResponse timings_ms map accepts additional keys; RAG propagates them, Agent sums them across searches.

| Key | Meaning |
|---|---|
| queue | Engine semaphore wait; excludes FastAPI worker pool wait |
| retrieval | whole dense stage |
| dense_lock_wait | dense model/index shared lock acquisition |
| query_encode | SentenceTransformer.encode, including tokenizer, forward, pooling, normalization and CPU transfer |
| query_vector_validation | contiguous float32 conversion, shape, finite and unit norm checks |
| faiss_search | existing search helper including input checks and GPU ID mapping |
| dense_result_processing | validate/build hits |
| document_lookup | candidate checks + SQLite fetch (legacy aggregate) |
| reranking | full rerank and engine result assembly (legacy aggregate) |
| rerank_lock_wait | reranker lock acquisition |
| rerank_predict | CrossEncoder.predict host elapsed incl tokenizer and CPU result transfer |
| rerank_result_processing | score validation, stable sort and rank objects |
| result_assembly | dense-only final result assembly |
| total | engine elapsed from before semaphore to finished result |

Detailed keys are children of coarse keys: never sum all values as total. Gaps include validation, pair construction, lock release and instrumentation. Normalization and tokenization inside library encode are intentionally not split, so no invented kernel-level measurements. No explicit GPU synchronization or profiler hook added; measurements are wall time at public method boundaries. Standalone /rerank preserves old response contract and does not expose detailed timings. Error calls do not return timing details. HTTP server header includes more than engine time, but difference is not a pure network or worker queue measure.

CPU-only checks:
```bash
python -m compileall -q app/retrieval tests/test_retrieval_timing.py
CUDA_VISIBLE_DEVICES="" python -m pytest -q tests/test_retrieval_timing.py tests/test_dense.py tests/test_reranker.py tests/test_engine.py
```
No full index/model loaded by these mocks/tiny CPU FAISS tests. Once GPU free, restart single-worker service with same configuration and use existing scripts/serving/smoke_http.py --output reports/serving/m5_detailed_serial.json. Existing script summarizes new keys automatically. Compare historical aggregate only as reference; capture new baseline before tuning. M5.2.2 concurrent workload, failure statistics, resource sampling pending.

SQLite detail supplement: sqlite_connect includes read-only connection and PRAGMA; sqlite_fetch includes SQL execution, iteration and Document construction; sqlite_close measures connection release; sqlite_result_processing covers missing ID checks and input order reconstruction. These are nested in document_lookup; input ID preparation and engine checks remain in the aggregate. No change to connection lifetime or lookup semantics. Added CPU SQLite test and engine coarse timing reconciliation test. No measured performance claims.
