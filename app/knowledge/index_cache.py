"""Process-local immutable CPU FAISS snapshots, scoped to authorized knowledge bases."""
from collections import OrderedDict
from dataclasses import dataclass
from threading import Lock
from uuid import UUID

import numpy as np

from app.knowledge.vectors import stored_matrix, checked_matrix


@dataclass(frozen=True)
class SnapshotKey:
    owner: UUID
    base: UUID
    version: int
    fingerprint: str
    dim: int

    @property
    def scope(self):
        return self.owner, self.base


class FaissSnapshot:
    """No source text, no public index, no mutation after construction."""
    def __init__(self, key, rows):
        import faiss
        ids, matrix = stored_matrix(rows, key.dim)
        self.key = key
        self._ids = np.asarray(ids, dtype=np.int64)
        self._ids.flags.writeable = False
        self._index = faiss.IndexFlatIP(key.dim)
        if len(ids):
            self._index.add(np.ascontiguousarray(matrix, dtype=np.float32))

    @property
    def count(self):
        return len(self._ids)

    @property
    def estimated_bytes(self):
        return int(self._index.ntotal * self.key.dim * 4 + self._ids.nbytes)

    def search(self, query, k):
        q = checked_matrix(np.asarray(query).reshape(1, -1), 1, self.key.dim)
        count = len(self._ids)
        if not count:
            return []
        # A boundary tie may include IDs outside the returned Top-K. Expand
        # only then, so ordering is reproducible by score then actual chunk ID.
        take = min(k + 1, count)
        scores, indices = self._index.search(q, take)
        if take > k and scores[0, k - 1] == scores[0, k]:
            scores, indices = self._index.search(q, count)
        pairs = [(int(self._ids[i]), float(s)) for s, i in zip(scores[0], indices[0])
                 if 0 <= i < count]
        if len(pairs) != scores.shape[1] or len({i for i, _ in pairs}) != len(pairs):
            raise RuntimeError("Invalid FAISS snapshot results")
        if not np.isfinite(scores).all():
            raise RuntimeError("Non-finite FAISS snapshot scores")
        return sorted(pairs, key=lambda x: (-x[1], x[0]))[:k]


class SnapshotCache:
    """Thread-safe LRU; one current snapshot per (owner, base).

    Call get/publish only after checking ownership/version under the DB base lock.
    Eviction drops the cache reference, not snapshots held by active requests.
    """
    def __init__(self, max_entries, max_bytes):
        if max_entries < 1 or max_bytes < 1:
            raise ValueError("Invalid snapshot cache limits")
        self.max_entries = max_entries
        self.max_bytes = max_bytes
        self._items = OrderedDict()
        self._bytes = 0
        self._lock = Lock()

    def get(self, key):
        with self._lock:
            item = self._items.get(key.scope)
            if item is None:
                return None
            if item.key != key:
                self._remove(key.scope)
                return None
            self._items.move_to_end(key.scope)
            return item

    def _remove(self, scope):
        item = self._items.pop(scope, None)
        if item is not None:
            self._bytes -= item.estimated_bytes

    def invalidate(self, owner, base):
        with self._lock:
            self._remove((owner, base))

    def publish(self, item):
        with self._lock:
            current = self._items.get(item.key.scope)
            if current is not None and current.key.version > item.key.version:
                return False
            if item.estimated_bytes > self.max_bytes:
                return False
            self._remove(item.key.scope)
            self._items[item.key.scope] = item
            self._bytes += item.estimated_bytes
            while len(self._items) > self.max_entries or self._bytes > self.max_bytes:
                self._remove(next(iter(self._items)))
            return True

    def stats(self):
        with self._lock:
            return {"entries": len(self._items), "estimated_bytes": self._bytes}
