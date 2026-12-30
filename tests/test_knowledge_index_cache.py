"""Cache logic is dependency-light; numerical FAISS checks use the real library."""
import unittest
from dataclasses import dataclass
from importlib.util import find_spec
from uuid import UUID

import numpy as np

from app.knowledge.index_cache import SnapshotCache, SnapshotKey, FaissSnapshot
from app.knowledge.vectors import exact_top_k


def key(base=1, version=1, owner=1, model="model", dim=2):
    return SnapshotKey(UUID(int=owner), UUID(int=base), version, model, dim)


@dataclass
class FakeSnapshot:
    key: SnapshotKey
    estimated_bytes: int = 10


class CacheTests(unittest.TestCase):
    def test_scope_and_version(self):
        cache = SnapshotCache(4, 100)
        first = FakeSnapshot(key())
        self.assertTrue(cache.publish(first))
        self.assertIs(cache.get(key()), first)
        self.assertIsNone(cache.get(key(owner=2)))
        self.assertIsNone(cache.get(key(base=2)))
        self.assertIsNone(cache.get(key(version=2)))
        self.assertEqual(cache.stats()["entries"], 0)
        cache.publish(first)
        self.assertIsNone(cache.get(key(model="changed")))
        cache.publish(first)
        self.assertIsNone(cache.get(key(dim=3)))

    def test_lru_and_byte_budget(self):
        cache = SnapshotCache(2, 20)
        one, two, three = [FakeSnapshot(key(base=i)) for i in (1,2,3)]
        cache.publish(one)
        cache.publish(two)
        cache.get(one.key)
        cache.publish(three)
        self.assertIsNone(cache.get(two.key))
        self.assertIs(cache.get(one.key), one)
        self.assertEqual(cache.stats(), {"entries": 2, "estimated_bytes": 20})
        self.assertFalse(cache.publish(FakeSnapshot(key(base=4), 21)))
        cache.publish(FakeSnapshot(key(base=4), 15))
        self.assertEqual(cache.stats(), {"entries": 1, "estimated_bytes": 15})

    def test_invalidate_and_no_stale_overwrite(self):
        cache = SnapshotCache(2, 100)
        old, new = FakeSnapshot(key()), FakeSnapshot(key(version=2))
        cache.publish(new)
        self.assertFalse(cache.publish(old))
        self.assertIs(cache.get(new.key), new)
        cache.invalidate(new.key.owner, new.key.base)
        self.assertIsNone(cache.get(new.key))
        self.assertEqual(cache.stats()["estimated_bytes"], 0)


@unittest.skipUnless(find_spec("faiss"), "requires real CPU FAISS runtime")
class FaissSnapshotTests(unittest.TestCase):
    def test_exact_equivalence_and_boundary_ties(self):
        vectors = np.asarray([[1,0], [1,0], [1,0], [0,1], [-1,0]], dtype="<f4")
        rows = [(pid, v.tobytes()) for pid, v in zip((9, 2, 7, 1, 4), vectors)]
        snap = FaissSnapshot(key(), rows)
        for k in (1, 2, 3, 5, 10):
            self.assertEqual(snap.search([1,0], k), exact_top_k(rows, [1,0], 2, k))
        self.assertEqual(snap.count, 5)
        self.assertEqual(snap.estimated_bytes, 80)
        self.assertEqual(FaissSnapshot(key(), []).search([1,0], 10), [])

    def test_random_vectors_and_corruption(self):
        rng = np.random.default_rng(42)
        v = rng.normal(size=(200, 32)).astype("<f4")
        v /= np.linalg.norm(v, axis=1, keepdims=True)
        rows = [(100 + i, x.tobytes()) for i, x in enumerate(v)]
        snap = FaissSnapshot(key(dim=32), rows)
        for q in v[:5]:
            expected = exact_top_k(rows, q, 32, 10)
            actual = snap.search(q, 10)
            self.assertEqual([i for i,_ in actual], [i for i,_ in expected])
            np.testing.assert_allclose([s for _,s in actual], [s for _,s in expected], atol=1e-6)
        with self.assertRaises(ValueError):
            FaissSnapshot(key(), [(1, b"bad")])
        with self.assertRaises(ValueError):
            FaissSnapshot(key(), [(1, v[0,:2].tobytes()), (1, v[0,:2].tobytes())])


if __name__ == "__main__":
    unittest.main()
