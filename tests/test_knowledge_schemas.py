"""Regression coverage for consistent timestamps across database backends."""
import unittest
from datetime import datetime, timedelta, timezone
from uuid import UUID

from app.knowledge.schemas import BaseResponse, DocumentResponse


class KnowledgeTimestampTests(unittest.TestCase):
    def test_response_timestamps_are_normalized_to_utc(self):
        instant = datetime(2026, 12, 30, 12, 44, 51, 402625, tzinfo=timezone.utc)
        representations = (
            instant,
            instant.replace(tzinfo=None),
            instant.astimezone(timezone(timedelta(hours=8))),
        )
        expected = "2026-12-30T12:44:51.402625Z"
        base_id = UUID(int=1)
        for value in representations:
            with self.subTest(value=value):
                base = BaseResponse(
                    id=base_id, name="Test", description="", content_version=0,
                    created_at=value, updated_at=value,
                ).model_dump(mode="json")
                document = DocumentResponse(
                    id=UUID(int=2), knowledge_base_id=base_id, filename="test.md",
                    content_hash="abc", source_bytes=3, chunk_count=1,
                    status="parsed", created_at=value,
                ).model_dump(mode="json")
                self.assertEqual(base["created_at"], expected)
                self.assertEqual(base["updated_at"], expected)
                self.assertEqual(document["created_at"], expected)


if __name__ == "__main__":
    unittest.main()
