# M5.2.2 Closed-loop concurrent retrieval baseline

No change to the engine or server. Dry plan by default; --execute is required for network requests. One shared HTTPX async connection pool, bounded workers, fixed distinct query IDs sampled without replacement, same measured workload across groups, disjoint warmup IDs, seeded random group order, three repetitions. Default C1/2/4/8/16/32 × dense/rerank × 3 × 200 = 7200 measured requests plus 1152 warmups. Use a small pilot first. This measures closed-loop fixed-count throughput, not open-loop arrival rate or production traffic; client scheduling and validation overhead affect wall-clock QPS. Warmup is per group, no explicit cooldown; monitor shared hardware. No retries. Timeout/transport failure stops later groups because server work may still run; incomplete reports are not full comparisons. HTTP errors remain in denominators. Client latency includes full HTTP response receipt but excludes validation on successful responses. Header duration ends at response start; not pure network delay. Phase distributions only cover successful requests; nested timings must not be added to parents. Nearest-rank P99 on 200 samples is noisy. Separate repetitions are not pooled.

Dry plan:
```bash
python scripts/serving/benchmark_http.py --output reports/serving/m5_load --server-label baseline
CUDA_VISIBLE_DEVICES="" python -m pytest -q tests/test_http_benchmark.py
```
Later, on an idle GPU with single-worker service and recorded model/index/engine concurrency/hardware settings:
```bash
python scripts/serving/benchmark_http.py --output reports/serving/m5_load_pilot --server-label baseline-pilot --count 32 --warmup 4 --concurrency 1 2 4 --repeat 1 --execute
```
Then full workload with --execute and a new output directory. Save server commit, settings (no secrets), hardware, FAISS threads, model/index hashes separately; server-label is operator supplied, /models does not prove full identity. Compare before/after on identical workload, configuration and hardware, report success QPS, all-request latency, error rate, successful phase distributions, ranking IDs; quality evaluation remains separate. Resource sampling optional on Linux server in another terminal, use actual single worker PID:
```bash
python scripts/serving/sample_resources.py --pid PID --seconds 120 --gpu --output reports/serving/m5_resources.jsonl
```
CPU percent is process CPU time / wall time ×100 (can exceed 100), RSS is process resident memory; GPU rows are device-wide index/UUID/utilization/memory-used/total, not process attribution. Sample duration must cover benchmark; align timestamps manually, no automatic phase correlation or peak guarantee. Sampling adds overhead; use consistent sampling on both runs. No GPU experiment or benchmark executed in this change.
