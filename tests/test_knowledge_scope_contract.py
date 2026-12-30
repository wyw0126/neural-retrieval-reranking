"""Dependency-light contracts: immutable scope and trusted source coordinates."""
import unittest
from uuid import UUID
from types import SimpleNamespace

from pydantic import ValidationError

from app.conversation.schemas import SessionInput, SessionPatch
from app.knowledge.provenance import cited_sources


class ScopeContractTests(unittest.TestCase):
    def test_session_schema(self):
        bid = UUID(int=1)
        self.assertEqual(SessionInput.model_validate({"knowledge_base_id":str(bid)}).knowledge_base_id, bid)
        self.assertIsNone(SessionInput().knowledge_base_id)
        with self.assertRaises(ValidationError):
            SessionInput.model_validate({"knowledge_base_id":"bad"})
        with self.assertRaises(ValidationError):
            SessionPatch.model_validate({"title":"new","knowledge_base_id":str(bid)})

    def test_source_metadata_and_truncation(self):
        base_id, doc_id = UUID(int=1), UUID(int=2)
        hit = SimpleNamespace(document_id=doc_id, filename="doc.md", text="abc def ghi",
                              start_offset=10, end_offset=21)
        result = cited_sources([{"passage_id":3,"text":"def","evidence_id":1}],
                               {3:hit}, base_id, 8)[0]
        self.assertEqual(result["document_id"], str(doc_id))
        self.assertEqual(result["knowledge_base_id"], str(base_id))
        self.assertEqual(result["knowledge_content_version"], 8)
        self.assertEqual((result["chunk_start_offset"],result["chunk_end_offset"]), (10,21))
        self.assertEqual(result["text"],"def")

    def test_citation_outside_scope_rejected(self):
        hit = SimpleNamespace(text="real content")
        for item in ({"passage_id":42,"text":"real"},
                     {"passage_id":3,"text":"invented"},
                     {"passage_id":3,"text":""}):
            with self.assertRaises(RuntimeError):
                cited_sources([item], {3:hit}, UUID(int=1), 1)
        self.assertEqual(cited_sources([], {}, UUID(int=1), 1), [])


if __name__ == "__main__":
    unittest.main()
