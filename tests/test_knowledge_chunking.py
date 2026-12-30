"""Dependency-free tests; run via unittest as well as pytest."""
import hashlib
import unittest

from app.knowledge.chunking import MAX_UPLOAD_BYTES, chunk_text, parse_text


class TestKnowledgeChunking(unittest.TestCase):
    def test_source_hash_and_exact_text(self):
        raw = "\ufeff# 标题\r\nA paragraph.\n".encode("utf-8")
        doc = parse_text(raw, ".MD")
        self.assertEqual(doc.source_sha256, hashlib.sha256(raw).hexdigest())
        self.assertEqual(doc.source_bytes, len(raw))
        self.assertEqual(doc.text, "# 标题\r\nA paragraph.\n")

    def test_overlapping_offsets_and_full_coverage(self):
        text = ("这是第一句。第二句结束。\nEnglish sentence. Another sentence.\n" * 20)
        chunks = chunk_text(text, max_chars=64, overlap_chars=12)
        self.assertGreater(len(chunks), 1)
        self.assertEqual(chunks[0].start, 0)
        self.assertEqual(chunks[-1].end, len(text))
        for i, chunk in enumerate(chunks):
            self.assertEqual(chunk.ordinal, i)
            self.assertEqual(chunk.text, text[chunk.start:chunk.end])
            self.assertLessEqual(len(chunk.text), 64)
            if i:
                self.assertGreater(chunk.start, chunks[i - 1].start)
                self.assertEqual(chunk.start, chunks[i - 1].end - 12)

    def test_no_boundary_hard_cut(self):
        text = "汉" * 101
        chunks = chunk_text(text, max_chars=30, overlap_chars=10)
        self.assertEqual([c.start for c in chunks], [0, 20, 40, 60, 80])
        self.assertEqual(chunks[-1].end, len(text))

    def test_reject_bad_input(self):
        for body, suffix in [(b"", ".txt"), (b"  ", ".txt"), (b"\xff", ".txt"),
                             (b"bad\x00", ".txt"), (b"PDF", ".pdf"),
                             (b"x" * (MAX_UPLOAD_BYTES + 1), ".md")]:
            with self.subTest(suffix=suffix, length=len(body)):
                with self.assertRaises(ValueError):
                    parse_text(body, suffix)
        for size, overlap in [(0, 0), (32, 20), (32, -1), (True, 0)]:
            with self.assertRaises(ValueError):
                chunk_text("hello", max_chars=size, overlap_chars=overlap)

    def test_reject_excessive_chunks(self):
        with self.assertRaisesRegex(ValueError, "chunk limit"):
            chunk_text("x" * 100000, max_chars=16, overlap_chars=0)

    def test_deterministic(self):
        doc = parse_text(("abc。def\n" * 100).encode(), ".txt")
        self.assertEqual(chunk_text(doc.text), chunk_text(doc.text))


if __name__ == "__main__":
    unittest.main()
