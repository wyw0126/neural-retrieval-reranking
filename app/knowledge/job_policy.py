"""Small pure lease/retry policy shared by worker and tests."""
from datetime import timedelta, timezone


def utc(value):
    return value.replace(tzinfo=timezone.utc) if value.tzinfo is None else value.astimezone(timezone.utc)


def claimable(job, instant):
    return ((job.status == "queued" and utc(job.available_at) <= instant) or
            (job.status == "running" and job.lease_until is not None
             and utc(job.lease_until) <= instant))


def lease_valid(job, token, instant):
    return (job is not None and job.status == "running" and job.lease_token == token
            and job.lease_until is not None and utc(job.lease_until) > instant)


def retry_at(instant, attempts, base_seconds):
    return instant + timedelta(seconds=min(30.0, base_seconds * 2 ** max(0, attempts - 1)))
