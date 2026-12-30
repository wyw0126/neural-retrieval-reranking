# M8.3a — Durable asynchronous indexing

PostgreSQL is the job queue and vector source of truth. No Redis/Celery or
independent model process in this phase. Each FastAPI process starts one
optional cooperative worker, sharing the existing engine, encoder lock and
two knowledge compute slots. This avoids duplicate model/public index loading.
Default false; sync indexing behavior remains when disabled.
A deployment should use homogeneous model fingerprint and async mode across workers.

Migration 0005_knowledge_jobs creates one latest job row per document, FK cascade.
Existing documents are unchanged: use POST /index to enqueue/reindex them.
Every business deployment now requires schema head; retrieval-only deployments
still need no business DB. Stop only FastAPI, back up and migrate the intended
business database (not checkpoint/test DB), then restart to enable:
```
KNOWLEDGE_ENABLED=true
KNOWLEDGE_ASYNC_INDEXING_ENABLED=true
KNOWLEDGE_INDEX_POLL_SECONDS=1
KNOWLEDGE_INDEX_LEASE_SECONDS=120
KNOWLEDGE_INDEX_MAX_ATTEMPTS=3
KNOWLEDGE_INDEX_RETRY_BASE_SECONDS=1
```

## HTTP contract (JWT, same owner checks)
- Upload returns 201 parsed, doc + queued job committed atomically. Duplicate
  content returns 200 existing doc, does not automatically restart a failed job.
- POST /knowledge-bases/{base}/documents/{doc}/index returns 202 for queued/running,
  or explicitly requeues a failed job with a reset attempt counter. A ready doc
  with same fingerprint returns 200. Model change requires explicit reindex.
- GET /knowledge-bases/{base}/documents/{doc}/index-job: latest status, attempts,
  max_attempts, error_code, available_at, created_at, updated_at. No lease token,
  source, model details or internal exception text. 404 if no background job.
- Existing GET document gives parsed/indexing/ready/failed. Only ready documents
  are searchable. Query while a job is active can return partial corpus results
  or refusal; clients should show readiness and wait before asking.
- Delete document/base removes the job; a native encode may finish but cannot
  publish after deletion. No separate cancellation API yet.
- Job status is the latest background execution. After switching to sync mode,
  a historical terminal background status may differ from document status;
  active background jobs require enabling a worker. Document status is authoritative.
  No percentage progress or job history is claimed.

## Worker correctness
Queue + document saved in one short transaction. Poll eligible queued or expired
running jobs, acquire the base lock using PostgreSQL FOR UPDATE SKIP LOCKED,
then lock job. Claim increments attempts and generates a unique lease token.
Heartbeat renews the lease while native encoding runs, including while waiting
for the model lock. Publication takes base then job lock and verifies token,
deadline, source identity, model fingerprint and status before it atomically
writes vectors, marks ready/succeeded and increments content_version. Cache
invalidated in the same critical section. Old lease token cannot publish even if
native work continued. A deleted job cannot be resurrected. At-least-once compute,
fenced publication; no exactly-once compute claim.

Recover crashed work when lease expires; retries on unexpected encoding/DB errors
are bounded with capped exponential backoff. Invalid inputs/capacity/model change
are terminal; expired attempts at limit become LEASE_EXHAUSTED. On expected
graceful shutdown stop claiming and drain the active worker, then close DB.
Hard crash recovers via lease, not local memory. Native compute is not forcibly
cancelled. Clock assumes reasonably synchronized process UTC. Queue bounded by
existing per-user/base document quotas, not a global admission/rate limiter.
Polling is process-local and not a distributed Celery deployment; concurrent
misses can compute duplicate work after lease loss but only the current claim
can publish.

## Tests
```bash
python -m compileall -q app migrations tests
BUSINESS_ENABLED=false KNOWLEDGE_ENABLED=false KNOWLEDGE_ASYNC_INDEXING_ENABLED=false \
python -m pytest -v tests/test_knowledge_job_policy.py tests/test_knowledge_jobs.py \
    tests/test_knowledge_agent.py tests/test_knowledge_search.py \
    tests/test_knowledge_api.py tests/test_conversation_api.py -rs
```
Use a dedicated TEST_BUSINESS_DATABASE_URL to test real PostgreSQL concurrent
claims, lease expiration, stale-token refusal and application recovery; SQLite tests
are functional tests only. Tests use stub encoder/LLM. No GPU or paid API.
Real-model throughput and impact on online query latency must be measured separately.
