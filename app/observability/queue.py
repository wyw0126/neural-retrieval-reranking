"""Sample durable queue outside the scrape path; no raw job data or tenant labels."""
import asyncio
import time
import logging

from app.observability.metrics import JOB_STATES

log = logging.getLogger(__name__)


async def sample(factory, metrics):
    from sqlalchemy import func, select
    from app.conversation.models import KnowledgeIndexJob
    async with factory() as db:
        rows = (await db.execute(select(KnowledgeIndexJob.status, func.count())
                                .group_by(KnowledgeIndexJob.status))).all()
    counts = dict(rows)
    for status in JOB_STATES:
        metrics.jobs.labels(status).set(counts.get(status, 0))
    metrics.job_sample_timestamp.set(time.time())
    metrics.job_snapshot_ok.set(1)


async def sample_loop(factory, metrics, stop, *, interval=15):
    while not stop.is_set():
        try:
            await asyncio.wait_for(sample(factory, metrics), timeout=5)
        except Exception as exc:
            metrics.job_snapshot_ok.set(0)
            log.warning("index_queue_sample_error=%s", type(exc).__name__)
        try:
            await asyncio.wait_for(stop.wait(), timeout=interval)
        except asyncio.TimeoutError:
            pass
