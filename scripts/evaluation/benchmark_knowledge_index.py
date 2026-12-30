"""Synthetic CPU microbenchmark: vector math and reconstruction only, no DB or LLM."""
import argparse
import json
from time import perf_counter
from uuid import UUID

import numpy as np

from app.knowledge.index_cache import FaissSnapshot, SnapshotKey
from app.knowledge.vectors import MAX_READY_CHUNKS, exact_top_k


def timed(operation):
    start = perf_counter()
    result = operation()
    return result, (perf_counter() - start)*1000


def metrics(values):
    return {"mean_ms": float(np.mean(values)), "p50_ms": float(np.percentile(values, 50)),
            "p95_ms": float(np.percentile(values, 95))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chunks", type=int, nargs="+", default=[100, 1000, 4096])
    parser.add_argument("--dim", type=int, default=384)
    parser.add_argument("--queries", type=int, default=100)
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=int, default=1)
    args = parser.parse_args()
    if (not all(1 <= n <= MAX_READY_CHUNKS for n in args.chunks)
            or not 1 <= args.dim <= 4096 or not 1 <= args.queries <= 10000
            or not 1 <= args.top_k <= 200 or not 1 <= args.threads <= 64):
        parser.error("Invalid benchmark limits")
    import faiss
    faiss.omp_set_num_threads(args.threads)
    rng = np.random.default_rng(args.seed)
    report = {}
    for count in args.chunks:
        v = rng.normal(size=(count, args.dim)).astype("<f4")
        v /= np.linalg.norm(v, axis=1, keepdims=True)
        q = rng.normal(size=(args.queries, args.dim)).astype("<f4")
        q /= np.linalg.norm(q, axis=1, keepdims=True)
        rows = [(i, vector.tobytes()) for i, vector in enumerate(v)]
        key = SnapshotKey(UUID(int=1), UUID(int=1), 1, "synthetic", args.dim)
        snap, build = timed(lambda: FaissSnapshot(key, rows))
        k = min(count, args.top_k)
        exact_top_k(rows, q[0], args.dim, k)
        snap.search(q[0], k)
        exact_times, hot_times, overlaps, identical = [], [], [], []
        for query in q:
            expected, a = timed(lambda: exact_top_k(rows, query, args.dim, k))
            actual, b = timed(lambda: snap.search(query, k))
            exact_ids = [i for i, _ in expected]
            faiss_ids = [i for i, _ in actual]
            exact_times.append(a)
            hot_times.append(b)
            overlaps.append(len(set(exact_ids) & set(faiss_ids)) / k)
            identical.append(exact_ids == faiss_ids)
        report[count] = {"snapshot_build_ms": build, "exact": metrics(exact_times),
                         "faiss_warm": metrics(hot_times), "mean_topk_overlap": float(np.mean(overlaps)),
                         "ordered_topk_match_rate": float(np.mean(identical)),
                         "estimated_snapshot_bytes": snap.estimated_bytes}
    print(json.dumps({"scope": "synthetic_vector_microbenchmark_only",
                      "settings": vars(args), "results": report}, indent=2))


if __name__ == "__main__":
    main()
