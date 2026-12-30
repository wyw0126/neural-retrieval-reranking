"""Bounded, deterministic private vector operations. No public index mutation."""
import numpy as np

from app.knowledge.chunking import Chunk, MAX_CHUNKS, chunk_text

MAX_READY_CHUNKS = 4096


def fit_chunks(source, token_count, max_tokens):
    """Preserve exact source spans; split only chunks exceeding tokenizer limits."""
    result = []

    def visit(start, end):
        span = source[start:end]
        if not span.strip():
            return
        if token_count(span) <= max_tokens:
            if len(result) >= MAX_CHUNKS:
                raise ValueError("Document exceeds token-aware chunk limit")
            result.append(Chunk(len(result), start, end, span))
            return
        if end - start <= 1:
            raise ValueError("Single character exceeds token limit")
        mid = (start + end) // 2
        visit(start, mid)
        visit(mid, end)

    for chunk in chunk_text(source):
        visit(chunk.start, chunk.end)
    return tuple(result)


def checked_matrix(values, count, dim):
    vectors = np.ascontiguousarray(values, dtype="<f4")
    if (vectors.shape != (count, dim) or not np.isfinite(vectors).all()
            or not np.allclose(np.linalg.norm(vectors, axis=1), 1.0, atol=1e-4)):
        raise ValueError("Invalid normalized embeddings")
    return vectors


def stored_matrix(rows, dim):
    if len(rows) > MAX_READY_CHUNKS:
        raise ValueError("Knowledge base exceeds exact-search capacity")
    ordered = sorted(rows, key=lambda row: row[0])
    ids = [r[0] for r in ordered]
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate chunk ID")
    if not ordered:
        return ids, np.empty((0, dim), dtype="<f4")
    if any(blob is None or len(blob) != dim * 4 for _, blob in ordered):
        raise ValueError("Invalid stored vector length")
    matrix = checked_matrix(np.stack([np.frombuffer(blob, dtype="<f4")
                                      for _, blob in ordered]), len(ordered), dim)
    return ids, matrix


def exact_top_k(rows, query, dim, k):
    """Cosine similarity for already normalized vectors; stable ID tie-breaking."""
    q = checked_matrix(np.asarray(query).reshape(1, -1), 1, dim)[0]
    ids, matrix = stored_matrix(rows, dim)
    scores = matrix @ q
    order = np.argsort(-scores, kind="stable")[:k]
    return [(ids[i], float(scores[i])) for i in order]
