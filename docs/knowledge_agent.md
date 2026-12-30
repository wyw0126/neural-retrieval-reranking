# M8.2c — Private knowledge Agent sessions

Migration 0004_session_knowledge adds nullable sessions.knowledge_base_id. Existing
sessions stay public. All business API deployments now require current migration head (0005_knowledge_jobs)
even with KNOWLEDGE_ENABLED=false so existing private bindings cannot be ignored.
Original retrieval/legacy Agent (business disabled) do not use this schema.
No extra model or checkpoint instance is loaded.

## Endpoints
Authenticate with existing JWT. POST /sessions body:
- {"title":"Public chat"} — public corpus
- {"title":"Private chat","knowledge_base_id":"<owned KB UUID>"} — private corpus
Binding cannot be patched or supplied by message input. Scope is immutable
for the lifetime of a thread. Foreign/deleted KB creation returns 404, disabled
knowledge returns 503. List/get sessions expose the scope.
Use POST /sessions/{session_id}/messages with Idempotency-Key and {"query":"..."}.
Private assistant details include knowledge_base_id, knowledge_content_version
and each cited_evidence entry includes document_id, filename, chunk_start_offset,
chunk_end_offset, version and the exact evidence excerpt. Offsets refer to the
whole retrieved chunk, not necessarily the truncated excerpt. Frontend can fetch
source using the existing authorized document endpoint.

## Runtime guarantees and boundaries
- User owns the session and KB; claim locks both, captures current version,
  then commits a pending record before any LLM/retrieval work.
- Explicit private Agent instance binds an async retrieval adapter to the
  server-selected scope for the turn; shared LLM, models, nodes and checkpoint
  coordinator. Runtime binding carried by a task-local context and never
  serialized; a missing binding fails closed. Nested Agent graph nodes hold
  this explicit scoped backend for each rewrite/retry. Public Agent untouched.
  Graph compilation per private turn is a deliberate isolation tradeoff.
- Private query rewriting and retries preserve query language; public English
  retrieval prompts unchanged. Existing evidence grading, RRF, retention,
  citation validation and memory resolution remain active.
- Every search verifies ownership, readiness, version and model fingerprint;
  each final business transaction rechecks scope/version before persisting.
  No fallback from private to public. Empty evidence uses ordinary refusal.
- Deletion of a KB leaves its UUID in old sessions (no FK SET NULL); new turns
  fail 404 and existing historical messages/replays remain available to owner.
  Version changes during a turn return 409, mark the pending message failed;
  existing failure policy blocks further generation in that thread to avoid
  replaying ambiguous checkpoints. Start another session. Completed references
  are historical snapshots, not proof a source still exists.
- Checkpoint and business tables are separate transactions. A failed final
  commit may leave an unpublished checkpoint, just as with public turns;
  no automatic replay. Deletion does not purge historical dialogue/checkpoints.
  This version does not claim GDPR erasure, at-rest encryption, tenant-private
  LLM hosting, or transactional cross-database checkpoint/message commits.
  Private content can be sent to the configured LLM provider for generation;
  use an authorized service and non-sensitive test documents.
- Downgrade is blocked if any private binding exists: never strip a scope.

## Verification
```bash
python -m compileall -q app migrations tests
BUSINESS_ENABLED=false KNOWLEDGE_ENABLED=false python -m pytest -v \
    tests/test_knowledge_scope_contract.py tests/test_knowledge_agent.py \
    tests/test_knowledge_search.py tests/test_knowledge_index_cache.py \
    tests/test_conversation_api.py tests/test_knowledge_api.py \
    tests/test_agent_memory.py tests/test_agent_tools.py tests/test_agent_iterative.py \
    tests/test_agent_rewrite.py tests/test_agent_api.py -rs
```
PostgreSQL integration tests require dedicated TEST_BUSINESS_DATABASE_URL and
automatically migrate it. Tests use fake encoder and LLM; no inference credits.
Test scope immutability, authorization, private source provenance, replay,
follow-up, retry, deleted sources, concurrent deletion during generation,
feature disable, public compatibility and checkpoint restart.
After passing, stop **only** FastAPI, verify actual BUSINESS_DATABASE_URL points
at intended business DB, back up, run python -m alembic upgrade head and restart
with existing environment. Do not migrate production or checkpoint DB by mistake.
