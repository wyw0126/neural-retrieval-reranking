# M4.9 Agent evaluation protocol

No GPU is needed to prepare the dataset, dry-run the experiment plan, or run unit tests. Actual HTTP evaluation requires a running Agent service. Keep outputs private (answers, retrieved corpus text and checkpoint threads).

Freeze a pilot with prepare_rag_eval.py (5 positive qrels + 2 synthetic cases), then a larger fixed sample (50 + 10). Do not treat qrels as gold QA answers. A0 dense, A1 reranked, A2 rewrite, A3 grader, A4 iterative, A5 router. All use the same Agent endpoint and a unique fresh thread per request; A1 is fixed Agent RAG-like baseline, not the separate /rag endpoint. Paired random order and fixed top-k. Keep judge mode, server commit, LLM config, model, hardware and memory backend fixed; experiment-label is operator supplied, not verified server metadata. No automatic retries for 504 because a turn can still commit.

Example (repo root):
```bash
python scripts/evaluation/prepare_rag_eval.py --count 5 --synthetic-count 2 --seed 42 --output data/processed/msmarco/agent_pilot_7.jsonl
python scripts/evaluation/evaluate_agent.py --dataset data/processed/msmarco/agent_pilot_7.jsonl --output reports/agent/pilot --experiment-label pilot --dry-run
# later, after server acceptance, export AGENT_API_KEY without logging it
python scripts/evaluation/evaluate_agent.py --dataset data/processed/msmarco/agent_pilot_7.jsonl --output reports/agent/pilot --experiment-label server-version-and-config --judge off
python scripts/evaluation/summarize_agent.py --run reports/agent/pilot --output reports/agent/pilot_summary
```

Metrics: success and refusal rates (all requests), qrels evidence/citation hit and recall (successful positives), client latency including errors and successful-only latency, per-node invocation latency, number of tool calls/retries, total known token usage over seven stages. Paired comparisons between adjacent groups report matched successful pairs and failures separately. Export blind review records for independent correctness/faithfulness/citation assessment. No significance claim, automated gold QA score, multi-turn memory benchmark or throughput benchmark yet. For multi-turn and social routing use separate curated suites; the single-turn qrels pilot is not sufficient. Do not use pilot results to select a model and claim unbiased test results; reserve an independent held-out set before model selection. Run no live tests while GPU occupied.

Future M5: fixed E2 candidate cache reranker benchmark (E3/E6-A/BGE large/BGE v2-m3, optionally Qwen3); compare quality/latency/memory on identical candidates and hardware, separate native recommended settings from controlled length/precision. Multi-backend serving and performance tuning are pending. Planner, coverage-aware fusion, and subquestion grading are still pending.
