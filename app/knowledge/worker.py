"""One cooperative worker per app process; durable queue, shared model/compute slots."""
import asyncio
import logging

from app.knowledge import jobs
from app.observability.metrics import current, job_error, job_transition
from app.knowledge.indexing import encode_document, IndexCapacityError

log = logging.getLogger(__name__)


class IndexWorker:
    def __init__(self, factory, engine, settings, slots, cache=None):
        self.factory = factory
        self.engine = engine
        self.settings = settings
        self.slots = slots
        self.cache = cache
        self.stop = asyncio.Event()

    async def pause(self, seconds):
        try:
            await asyncio.wait_for(self.stop.wait(), timeout=seconds)
        except asyncio.TimeoutError:
            pass

    async def heartbeat(self, claim, finished):
        lease = self.settings.knowledge_index_lease_seconds
        while not finished.is_set():
            try:
                await asyncio.wait_for(finished.wait(), timeout=lease / 3)
                return
            except asyncio.TimeoutError:
                pass
            try:
                if not await jobs.renew(self.factory, claim, lease):
                    return
            except Exception as exc:
                # Later renewal/publication will recheck the token and deadline.
                job_error("heartbeat")
                log.warning("knowledge_index_heartbeat_error=%s", type(exc).__name__)

    async def execute(self, claim):
        finished = asyncio.Event()
        heartbeat = asyncio.create_task(self.heartbeat(claim, finished))
        try:
            # Compute owns the shared slot until the native call finishes.
            encoded = await asyncio.to_thread(encode_document, self.engine, claim.source,
                                               self.settings.embedding_dim)
            if self.engine.knowledge_fingerprint != claim.fingerprint:
                changed = await jobs.fail(self.factory, claim, "MODEL_CHANGED", retryable=False,
                                retry_base_seconds=self.settings.knowledge_index_retry_base_seconds)
                if not changed:
                    job_transition("lease_lost")
                return
            completed = await jobs.complete(self.factory, claim, encoded, self.cache)
            job_transition("succeeded" if completed else "lease_lost")
        except Exception as exc:
            if isinstance(exc, IndexCapacityError):
                code, retryable = "CAPACITY_EXCEEDED", False
            elif isinstance(exc, ValueError):
                code, retryable = "ENCODING_INVALID", False
            else:
                code, retryable = "INDEX_EXECUTION_FAILED", True
            log.warning("knowledge_index_failure=%s type=%s", code, type(exc).__name__)
            changed = await jobs.fail(self.factory, claim, code, retryable=retryable,
                            retry_base_seconds=self.settings.knowledge_index_retry_base_seconds)
            if not changed:
                job_transition("lease_lost")
        finally:
            finished.set()
            await heartbeat

    async def run(self):
        while not self.stop.is_set():
            worked = False
            try:
                if not self.slots.locked():
                    await self.slots.acquire()
                    metrics = current.get()
                    started = metrics.begin("knowledge_compute") if metrics is not None else None
                    outcome = "error"
                    try:
                        if self.stop.is_set():
                            outcome = "success"
                            return
                        claim = await jobs.claim_next(self.factory, self.engine.knowledge_fingerprint,
                                                      self.settings.knowledge_index_lease_seconds)
                        if claim is not None:
                            worked = True
                            job_transition("claimed")
                            await self.execute(claim)
                        outcome = "success"
                    finally:
                        self.slots.release()
                        if metrics is not None:
                            metrics.end("knowledge_compute", started, outcome, observe=worked or outcome == "error")
            except Exception as exc:
                worked = False
                job_error("loop")
                log.warning("knowledge_index_worker_error=%s", type(exc).__name__)
            if not worked:
                await self.pause(self.settings.knowledge_index_poll_seconds)
