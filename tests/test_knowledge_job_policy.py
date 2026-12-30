import unittest
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from uuid import UUID

from app.knowledge.job_policy import claimable, lease_valid, retry_at


class JobPolicyTests(unittest.TestCase):
    def test_queued_and_expired(self):
        t = datetime(2026, 12, 30, tzinfo=timezone.utc)
        job = SimpleNamespace(status="queued", available_at=t.replace(tzinfo=None), lease_until=None)
        self.assertTrue(claimable(job, t))
        self.assertFalse(claimable(job, t-timedelta(seconds=1)))
        job.status = "running"
        job.lease_until = t+timedelta(seconds=2)
        self.assertFalse(claimable(job, t))
        self.assertTrue(claimable(job, t+timedelta(seconds=2)))

    def test_token_fencing_and_terminal(self):
        t = datetime(2026, 12, 30, tzinfo=timezone.utc)
        job = SimpleNamespace(status="running", lease_token=UUID(int=1),
                              lease_until=t+timedelta(seconds=1), available_at=t)
        self.assertTrue(lease_valid(job, UUID(int=1), t))
        self.assertFalse(lease_valid(job, UUID(int=2), t))
        self.assertFalse(lease_valid(job, UUID(int=1), t+timedelta(seconds=1)))
        job.status = "succeeded"
        self.assertFalse(lease_valid(job, UUID(int=1), t))
        self.assertFalse(claimable(job, t))

    def test_backoff_bounded(self):
        t = datetime(2026, 12, 30, tzinfo=timezone.utc)
        self.assertEqual(retry_at(t, 1, 1)-t, timedelta(seconds=1))
        self.assertEqual(retry_at(t, 3, 1)-t, timedelta(seconds=4))
        self.assertEqual(retry_at(t, 20, 1)-t, timedelta(seconds=30))


if __name__ == "__main__":
    unittest.main()
