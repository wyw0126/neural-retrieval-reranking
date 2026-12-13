# M5.3.2 Opt-in IVF serving and online quality

Default flat path unchanged. IVF CPU only, load one index per service process; no automatic fallback or hot switching. Startup verifies IVF manifest, file hash, model identity, dimension/count, normalized IP, nprobe range, historical embedding manifest hash and corpus stat plus canonical corpus hash. Requires original encoding manifest and collection file to remain accessible. Historical provenance is not full cryptographic linkage. Startup hashes large files and can be slow. IVF returns external passage IDs directly; short lists are preserved by engine, not silently padded. Existing benchmark_http treats short candidate counts as failure, so low-probe configurations may fail; quality runner reports short lists. /models adds index type and nprobe with defaults for old clients; older strict external clients may reject new fields. Keep same E2/E6A for both variants. No GPU IVF, no multiple embedding serving, no automatic model/index selection.

CPU tests:
```bash
CUDA_VISIBLE_DEVICES="" python -m pytest -q tests/test_ivf_serving.py tests/test_dense.py tests/test_engine.py
```
Later only: start normal single-worker FlatIP service and run quality script, then stop it and restart with env overrides (do not start both simultaneously):
```bash
python scripts/evaluation/evaluate_online_index.py --index-type flat --output reports/experiments/m5/online_flat --execute
FAISS_INDEX_TYPE=ivf_flat FAISS_INDEX=data/indexes/faiss/e2_ivf4096/index.faiss FAISS_DEVICE=cpu FAISS_NPROBE=32 uvicorn app.main:app --host 127.0.0.1 --port 8000 --workers 1
python scripts/evaluation/evaluate_online_index.py --index-type ivf_flat --nprobe 32 --output reports/experiments/m5/online_ivf --execute
python -m scripts.evaluation.compare_online_indexes --flat reports/experiments/m5/online_flat --ivf reports/experiments/m5/online_ivf --output reports/experiments/m5/online_comparison.json
```
Use chosen development nprobe, 32 is illustrative. Verify app entry point and server config before launch. Quality script requests Top100 even with reranker to verify candidate permutation, calculates Top10 metrics; do not use these timings as production Top10 latency. Use M5.2.2 benchmark_http separately with identical workload and server settings. Record server commit, actual model/index hashes and hardware separately. Rollback by stopping IVF process and restoring FAISS_INDEX_TYPE=flat and original FAISS_INDEX. No automatic fallback, no actual server tests or experiments executed.

## Single-query parallelism acceptance

Keep FlatIP as the default until online acceptance. Use IVF nprobe=896,
FAISS_PARALLEL_MODE=1 and FAISS_NUM_THREADS=8 (or 4/16 for concurrency tests).
The thread budget is optional, CPU-only, applied and restored inside the
actual search worker; the existing dense lock is retained. Index mode and
nprobe are set once at startup, not changed per request. /models exposes
configured mode and thread budget (null means not applicable or unspecified);
it is not a live measurement of actual OS threads.

Quality runner supports --parallel-mode and --threads to verify /models.
Compare flat and IVF at identical thread budgets; compare_online_indexes
allows index-specific parallel mode differences. Use separate output
directories and stop each server before starting the next. Keep model,
GPU, engine concurrency and workload fixed. The HTTP benchmark captures
/models and reports closed-loop throughput, not open-loop traffic.
No actual server benchmark is performed by this code change.
