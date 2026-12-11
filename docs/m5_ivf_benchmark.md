# M5.3.1 IVF-Flat offline experiment

Reuse the actual existing E2 FlatIP vectors and external passage IDs directly, avoiding corpus re-encoding. CPU only index construction; train sampled normalized vectors using seeded spherical clustering, then add original vectors in batches. No overwrite; output directory must be new, manifest is completion indicator. Source and output SHA256 link IVF to exact baseline, not proof of original corpus provenance. Default nlist 4096, 200000 training vectors, nprobe sweep 1/4/8/16/32/64/128. This is a starting experiment, not tuned settings. IVF-Flat retains full FP32 vectors and is not compression. Both indexes resident in memory during construction/evaluation: raw vectors alone ~27.16 GB decimal plus ID maps, clustering buffers, model and FAISS overhead. Check available RAM/disk and shared server policy before running; no automatic build. CPU training can be expensive. Keep source unchanged and do not switch service yet.

Dry plans (no models or indexes loaded):
```bash
python scripts/indexing/build_ivf_index.py --output data/indexes/faiss/e2_ivf4096
python scripts/evaluation/benchmark_ivf.py --ivf data/indexes/faiss/e2_ivf4096 --output reports/experiments/m5/ivf4096_dev
CUDA_VISIBLE_DEVICES="" python -m pytest -q tests/test_ivf_benchmark.py
```
Only after resources available, repeat build and evaluation with --execute. Encoder defaults CPU, optional --device cuda:0 only when GPU available. Evaluation holds both indexes, uses identical query vectors, reports exact overlap@100, qrels MRR/NDCG/Recall, short results and search-only P95/P99. Probe 0 means exact baseline. Query count defaults 200, warmup 5 distinct IDs. Exact group runs first, probe order randomized, no repetition yet. Use development data to choose parameters, then freeze and evaluate held-out separately. Compare recall100 absolute loss <=0.01 and search latency reduction as candidate screening, not guarantee of end-to-end P95 reduction. Full rerank/HTTP and service configuration support are M5.3.2, not implemented here. No actual tests or full index runs performed in this change.
