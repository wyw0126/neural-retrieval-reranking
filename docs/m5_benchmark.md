# M5.0–M5.1: frozen development baseline and controlled reranker benchmark

Historical reports are frozen in reports/experiments/m5_baseline.json; they are not fresh measurements. The historical E3/E6-A reports have git_dirty=true and dev.small participated in model selection. Do not claim independent test performance. Use a separate verified non-overlapping query split and separately built E2 candidate cache for final model selection evaluation; the current runner accepts explicit split/query/qrels/cache. Verify no training/selection overlap before calling a split held-out.

Reuse evaluate_reranker.py v2 candidate checks (including E2 model/index/corpus hashes). All four models must score the exact same 6980 queries and 100 candidates per query on dev.small. Local checkpoint directories only, no model download. BGE large and v2-m3 use single-logit CrossEncoder; actual compatibility must be tested. Qwen3 needs a separate yes/no scoring adapter and is not implemented. One model subprocess at a time, controlled length 256, batch 64, FP32 weights, 5 warmup queries, same device. Record CUDA allocator peak, synchronized predict latency (tokenization included), pair throughput; not HTTP latency or total GPU memory. Native-length/precision comparison requires separate runs and must not be mixed with controlled results. OOM is a failed run; rerun all groups with smaller common batch, not only one. No automatic model selection.

Dry plan (no GPU imports/inference/download):
```bash
python scripts/evaluation/benchmark_rerankers.py --output reports/experiments/m5/controlled
python -m pytest -q tests/test_reranker_benchmark.py
```
When GPU is free and BGE local snapshots are ready, run same command with --execute, then:
```bash
python scripts/evaluation/summarize_rerankers.py --run reports/experiments/m5/controlled --output reports/experiments/m5/controlled_summary.json
```
Results include paired query bootstrap CI, full ranking hashes, metrics and timing. Existing historical results remain unchanged. Timing excludes warmup/model load and is rerank-only. No actual experiment executed here. Embedding comparison is a separate full-corpus index benchmark (BM25, original MiniLM, E1/E2, BGE), not a fixed E2 candidate rerank experiment; implementation pending. M5.2 HTTP performance and fine-grained retrieval instrumentation pending.
