import unittest

import numpy as np

from app.knowledge.vectors import checked_matrix, exact_top_k, fit_chunks


class KnowledgeVectorTests(unittest.TestCase):
    def test_split_preserves_offsets_and_token_limit(self):
        source = "汉字" * 350
        chunks = fit_chunks(source, lambda s: len(s) + 2, 64)
        self.assertEqual(chunks[0].start, 0)
        self.assertEqual(chunks[-1].end, len(source))
        covered = set()
        for i, c in enumerate(chunks):
            self.assertEqual(c.ordinal, i)
            self.assertEqual(c.text, source[c.start:c.end])
            self.assertLessEqual(len(c.text) + 2, 64)
            covered.update(range(c.start, c.end))
        self.assertEqual(covered, set(range(len(source))))

    def test_top_k_and_ties(self):
        v = checked_matrix([[0, 1], [1, 0], [1, 0]], 3, 2)
        rows = [(4, v[0].tobytes()), (3, v[1].tobytes()), (2, v[2].tobytes())]
        self.assertEqual(exact_top_k(rows, [1, 0], 2, 2), [(2, 1.), (3, 1.)])
        self.assertEqual(exact_top_k([], [1, 0], 2, 2), [])

    def test_invalid_vectors_fail_closed(self):
        for value in ([[0, 0]], [[float("nan"), 0]], [[1, 0, 0]]):
            with self.assertRaises(ValueError):
                checked_matrix(value, 1, 2)
        with self.assertRaises(ValueError):
            exact_top_k([(1, b"bad")], [1, 0], 2, 1)
        with self.assertRaises(ValueError):
            exact_top_k([(1, None)], [1, 0], 2, 1)


if __name__ == "__main__":
    unittest.main()
