# M5.1.2 Full-corpus retrieval and split audit

Use BM25, B1 original MiniLM, E1, E2 and BGE-small-en-v1.5 (384 dimensions, English corpus, manageable resource cost). BGE uses its retrieval query instruction, plain passages. This is a model-native query protocol comparison, not a claim of identical model settings. Each dense model needs its own complete exact FlatIP index. Never use E2 candidate cache to measure another embedding retriever. BGE index preparation reuses existing chunk encoder and index builder. Verify E1 index path locally (historical report lacks index path); command is a proposed convention.

Resource estimate for 384-dim FP32: 13.58 GB decimal raw vectors, plus another 13.58 GB index, IDs/metadata/temporary overhead and RAM. Do not build until GPU and disk/RAM available. No automatic execution by planner. Existing index metadata links model/manifest, but historical corpus provenance is only path/stat/count; canonical collection hash checked independently. Stronger full tokenizer/weight fingerprint and index content lineage remain future work. BM25 uses legacy metadata; do not treat it as cryptographic corpus proof. Rebuild if provenance cannot be established.

```bash
python scripts/evaluation/plan_embedding_benchmark.py --output reports/experiments/m5/embedding_dev
python -m pytest -q tests/test_embedding_benchmark.py
```

Candidate held-out split (only if labeled dev files exist, inspect all previous training/selection sources first):
```bash
python scripts/evaluation/freeze_retrieval_split.py --queries data/raw/msmarco/queries.dev.tsv --qrels data/raw/msmarco/qrels.dev.tsv --exclude data/raw/msmarco/queries.train.tsv data/raw/msmarco/queries.dev.small.tsv --count 1000 --output data/processed/msmarco/m5_holdout
```
Add every other training/selection query TSV to --exclude. The script checks query ID and normalized exact text overlap with supplied sources, removes duplicate normalized candidate text, requires positive qrels, freezes files with hashes. It cannot guarantee no semantic overlap or pretrained model exposure. If source labels unavailable or insufficient, stop; no fabricated test set. Choose configurations on development data, freeze before opening held-out metrics. Do not claim actual independent test set exists until the audit is run and reviewed.

Run planner with --queries/--qrels pointing to frozen split for final runs. For rerank held-out, build a NEW E2 candidate cache using evaluate_reranker.py --build-candidate-cache --cache-only --split m5_holdout --queries-file ... --qrels-file ... --candidate-cache NEW; then use benchmark_rerankers.py with matching explicit paths and split. Do not overwrite dev cache.

After all five full-corpus evaluations, from root:
```bash
python -m scripts.evaluation.summarize_full_retrieval --runs reports/experiments/m5/embedding_dev/{BM25,B1,E1,E2,BGE} --output reports/experiments/m5/embedding_dev_summary.json
```
Reports per-query MRR/NDCG/Recall, query bootstrap differences against E2. Dense batch timings and BM25 per-query timings are not directly comparable; M5.2 handles matched online workload. No models downloaded, no GPU runs, no held-out files actually generated in this change.

For frozen split runs, pass --split-manifest data/processed/msmarco/m5_holdout/manifest.json to the planner. Every generated evaluation command checks query/qrels hashes and count against that manifest before inference; the summary refuses to mix different manifest identities. This checks integrity only, not completeness of the exclusion list. Existing development runs can omit this flag.
