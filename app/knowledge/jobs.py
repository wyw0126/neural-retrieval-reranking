"""Database-backed lease queue. All document-changing transitions take the base lock first."""
from dataclasses import dataclass
from datetime import timedelta
from uuid import UUID, uuid4

from sqlalchemy import and_, or_, select
from sqlalchemy.orm import defer

from app.conversation.models import KnowledgeBase, KnowledgeDocument, KnowledgeIndexJob
from app.conversation.service import now
from app.knowledge.indexing import publish_embeddings
from app.knowledge.job_policy import claimable, lease_valid, retry_at
from app.observability.metrics import job_transition


ACTIVE = ("queued", "running")


async def get_job(db, document_id, *, lock=False):
    stmt = select(KnowledgeIndexJob).where(KnowledgeIndexJob.document_id == document_id)
    return await db.scalar(stmt.with_for_update() if lock else stmt)


async def enqueue(db, base, doc, fingerprint, max_attempts):
    """Caller owns base row lock; insert/update in the same transaction as document."""
    job = await get_job(db, doc.id, lock=True)
    if job is not None and job.status in ACTIVE:
        return job
    if doc.status == "ready" and doc.indexed_model == fingerprint:
        return None
    t = now()
    if job is None:
        job = KnowledgeIndexJob(document_id=doc.id)
        db.add(job)
    job.status = "queued"
    job.fingerprint = fingerprint
    job.attempts = 0
    job.max_attempts = max_attempts
    job.available_at = t
    job.lease_token = job.lease_until = job.error_code = None
    job.created_at = job.updated_at = t
    if doc.status == "ready":
        # Reindex removes the old version from searchable ready evidence.
        base.content_version += 1
        base.updated_at = t
    doc.status = "parsed"
    return job


@dataclass(frozen=True)
class Claim:
    base_id: UUID
    owner: UUID
    document_id: UUID
    source: str
    content_hash: str
    fingerprint: str
    token: UUID


def terminal(job, doc, code, t):
    job.status = "failed"
    job.error_code = code
    job.lease_token = job.lease_until = None
    job.updated_at = t
    doc.status = "failed"


async def claim_next(factory, fingerprint, lease_seconds):
    t = now()
    async with factory() as db:
        candidates = list((await db.execute(select(
            KnowledgeIndexJob.document_id, KnowledgeDocument.knowledge_base_id)
            .join(KnowledgeDocument, KnowledgeDocument.id == KnowledgeIndexJob.document_id)
            .where(or_(
                and_(KnowledgeIndexJob.status == "queued", KnowledgeIndexJob.available_at <= t),
                and_(KnowledgeIndexJob.status == "running", KnowledgeIndexJob.lease_until <= t)))
            .order_by(KnowledgeIndexJob.available_at, KnowledgeIndexJob.document_id).limit(32))).all())
    for candidate in candidates:
        # Base -> job -> document lock order, identical to upload/delete/publication.
        # Skipping locked bases permits independent knowledge bases to progress.
        async with factory.begin() as db:
            base = await db.scalar(select(KnowledgeBase).where(
                KnowledgeBase.id == candidate.knowledge_base_id).with_for_update(skip_locked=True))
            if base is None:
                continue
            job = await get_job(db, candidate.document_id, lock=True)
            t = now()
            if job is None or not claimable(job, t):
                continue
            doc = await db.scalar(select(KnowledgeDocument).where(
                KnowledgeDocument.id == candidate.document_id,
                KnowledgeDocument.knowledge_base_id == base.id))
            if doc is None:
                continue
            if job.fingerprint != fingerprint:
                terminal(job, doc, "MODEL_CHANGED", t)
                continue
            if job.attempts >= job.max_attempts:
                terminal(job, doc, "LEASE_EXHAUSTED", t)
                continue
            token = uuid4()
            job.status = "running"
            job.attempts += 1
            job.lease_token = token
            job.lease_until = t + timedelta(seconds=lease_seconds)
            job.updated_at = t
            job.error_code = None
            doc.status = "indexing"
            return Claim(base.id, base.user_id, doc.id, doc.source_text,
                         doc.content_hash, fingerprint, token)
    return None


async def renew(factory, claim, lease_seconds):
    # Heartbeat only locks the job, never waits for a base lock.
    async with factory.begin() as db:
        job = await get_job(db, claim.document_id, lock=True)
        t = now()
        if not lease_valid(job, claim.token, t):
            return False
        job.lease_until = t + timedelta(seconds=lease_seconds)
        job.updated_at = t
        return True


async def locked_claim(db, claim):
    base = await db.scalar(select(KnowledgeBase).where(KnowledgeBase.id == claim.base_id,
        KnowledgeBase.user_id == claim.owner).with_for_update())
    if base is None:
        return None
    job = await get_job(db, claim.document_id, lock=True)
    if not lease_valid(job, claim.token, now()):
        return None
    doc = await db.scalar(select(KnowledgeDocument).options(
        defer(KnowledgeDocument.source_text, raiseload=True)).where(
        KnowledgeDocument.id == claim.document_id, KnowledgeDocument.knowledge_base_id == base.id))
    if (doc is None or doc.content_hash != claim.content_hash or doc.status != "indexing"
            or job.fingerprint != claim.fingerprint):
        return None
    return base, job, doc


async def complete(factory, claim, encoded, cache=None):
    async with factory.begin() as db:
        locked = await locked_claim(db, claim)
        if locked is None:
            return False
        base, job, doc = locked
        await publish_embeddings(db, base, doc, encoded, claim.fingerprint)
        job.status = "succeeded"
        job.error_code = job.lease_token = job.lease_until = None
        job.updated_at = now()
        if cache is not None:
            cache.invalidate(claim.owner, claim.base_id)
        return True


async def fail(factory, claim, code, *, retryable, retry_base_seconds):
    async with factory.begin() as db:
        locked = await locked_claim(db, claim)
        if locked is None:
            return False
        _, job, doc = locked
        t = now()
        if retryable and job.attempts < job.max_attempts:
            job.status = "queued"
            job.error_code = code
            job.lease_token = job.lease_until = None
            job.available_at = retry_at(t, job.attempts, retry_base_seconds)
            job.updated_at = t
            doc.status = "parsed"
            outcome = "retry_scheduled"
        else:
            terminal(job, doc, code, t)
            outcome = "failed"
    job_transition(outcome)
    return True
