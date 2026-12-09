# Script layout

Run from repository root. Update local shell commands to the new paths; data/model/report paths are unchanged.

## data
- `scripts/data/inspect_msmarco.py`
- `scripts/data/prepare_e1_data.py`
- `scripts/data/prepare_reranker_validation.py`

## mining
- `scripts/mining/mine_hard_negatives.py`
- `scripts/mining/mine_e2_multi_negatives.py`
- `scripts/mining/analyze_negative_quality.py`
- `scripts/mining/prepare_filtered_negatives.py`

## training/biencoder
- `scripts/training/biencoder/train_biencoder.py`

## training/reranker
- `scripts/training/reranker/train_cross_encoder_BCE.py`
- `scripts/training/reranker/train_cross_encoder_bce_multi.py`
- `scripts/training/reranker/train_cross_encoder_pairwise.py`
- `scripts/training/reranker/train_cross_encoder_listwise.py`

## indexing
- `scripts/indexing/encode_corpus.py`
- `scripts/indexing/build_faiss_index.py`

## evaluation
- `scripts/evaluation/evaluate_bm25.py`
- `scripts/evaluation/evaluate_biencoder.py`
- `scripts/evaluation/evaluate_reranker.py`
- `scripts/evaluation/select_e6_checkpoints.py`

## serving
- `scripts/serving/build_document_store.py`: build the SQLite passage database.
- `scripts/serving/smoke_search.py`: online search CLI; run with `--query "What is machine learning?"` or `--interactive`. Use `--json` for JSON Lines records, `--warmup 2 --repeat 10` for sequential timing, and `--no-rerank` for dense-only mode.

- `scripts/serving/smoke_http.py`: validate running HTTP service; use `--warmup 3 --repeat 20 --output reports/serving/m2_http_baseline.json`.

## RAG evaluation
- `scripts/evaluation/prepare_rag_eval.py`: freeze a seeded MS MARCO qrels pilot plus synthetic refusal cases.
- `scripts/evaluation/evaluate_rag.py`: run two retrieval variants against a live `/rag` service, matching the server Judge setting; save manifest and per-request JSONL.
- `scripts/evaluation/summarize_rag.py`: compare complete Judge-off/on runs, compute operational/qrels-proxy metrics and export blinded independent review records. Qrels are not gold QA answers. Run Judge settings sequentially to avoid duplicate FAISS loading.

## Agent
- `scripts/serving/smoke_agent.py`: run the LangGraph agent against the existing retrieval service. M4.2 routes retrieval through an allowlisted tool registry; use `--no-rerank` to select dense_search, otherwise reranked_search. Tool metadata is recorded separately from node traces.

M4.3: pass `--auto-route` to smoke_agent.py to enable model task routing; `--no-rerank` forces fixed dense mode. Default AGENT_ROUTER_ENABLED=false. Social responses are explicitly non-grounded; factual questions cannot use the guarded direct branch.

M4.4: --rewrite enables up to three English search queries, sequential retrieval and RRF fusion; --no-rewrite forces baseline. Original question is always used for generation. candidate_count sums per-query candidates (not unique corpus IDs); retrieval_runs contains per-query metadata; final evidence scores are representative query scores, not fused scores.

M4.5: --grade enables pre-generation evidence sufficiency assessment; --no-grade forces the baseline. Insufficient/uncertain results abstain; empty evidence skips the LLM. No retrieval retry until M4.6.

M4.6: --grade --iterative --max-retries 2 enables gap-driven retrieval, up to two extra retrieval rounds of three new queries each. --no-iterative preserves M4.5. RRF uses cumulative search runs; grade_history includes per-round evidence ID mappings. retry_count counts extra retrieval rounds, retry_attempts counts planner API attempts. Unknown cumulative token usage remains null.

M4.7: smoke_memory.py --thread-id demo --query 'What is Transformer?' --query 'How does it differ from RNN?' uses a separate checkpointed conversation graph. Memory backend is process-local; postgres backend requires requirements-agent-postgres.txt and AGENT_POSTGRES_DSN pointing to a dedicated database. Checkpoint history contains conversation and latest turn result snapshots, potentially sensitive; do not expose database or thread IDs publicly. Single process only; authorization and retention policies pending API stage. History is used for query resolution, never evidence. Active dialogue limited by turns and bytes; historical checkpoints are not automatically deleted.

M4.8: enable AGENT_ENABLED and configure a random AGENT_API_KEY (>=32 chars); send Authorization: Bearer <key> to /agent/health, POST /agent/chat (query and thread_id required), and GET /agent/threads/{thread_id}/history. Use one worker, bind localhost, no public deployment; single operator credential is not multi-user authorization. API thread IDs are HMAC namespaced, separate from CLI; key rotation changes namespace. 504 may still commit a turn; do not blindly retry. Responses contain final validated output, not live tokens. Agent and RAG share one LLM client and retrieval engine; optional postgres saver uses existing configuration.

## M4.9 Agent evaluation
See [protocol](../docs/agent_evaluation.md). prepare_rag_eval.py freezes cases; evaluate_agent.py supports dry-run and paired A0–A5 HTTP ablations; summarize_agent.py checks complete runs, reports metrics and exports blind review. No GPU needed for dry-run/unit tests.
