"""Opt-in JWT-scoped knowledge resources and bounded private retrieval."""
import asyncio
from pathlib import PurePath
from time import perf_counter
from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, HTTPException, Query, Request, Response
from fastapi.responses import PlainTextResponse
from sqlalchemy import delete, func, select
from sqlalchemy.orm import defer

from app.conversation.api import Owner, Limit, factory
from app.conversation.guard import GuardedBusinessRoute
from app.conversation.models import User, KnowledgeBase, KnowledgeDocument, KnowledgeChunk, KnowledgeIndexJob
from app.conversation.service import now, owned_knowledge
from app.schemas import SearchRequest
from app.knowledge.chunking import MAX_UPLOAD_BYTES, chunk_text, parse_text
from app.knowledge.schemas import (BaseInput, BasePatch, BaseResponse, BasePage, DocumentResponse,
                                    DocumentPage, ChunkResponse, ChunkPage, KnowledgeHit, KnowledgeSearchResponse, IndexJobResponse)

router = APIRouter(prefix="/knowledge-bases", tags=["knowledge"], route_class=GuardedBusinessRoute)
MAX_BASES_PER_USER = 50
MAX_DOCUMENTS_PER_BASE = 100
Filename = Annotated[str, Query(min_length=1, max_length=200)]


def db_factory(request):
    db = factory(request)
    if not request.app.state.settings.knowledge_enabled:
        raise HTTPException(503, "Knowledge API unavailable")
    return db


async def owned(db, owner, base_id, *, lock=False):
    return await owned_knowledge(db, owner, base_id, lock=lock)


async def owned_document(db, owner, base_id, document_id, *, lock=False, include_source=False):
    base = await owned(db, owner, base_id, lock=lock)
    stmt = select(KnowledgeDocument).where(
        KnowledgeDocument.id == document_id, KnowledgeDocument.knowledge_base_id == base.id)
    if not include_source:
        stmt = stmt.options(defer(KnowledgeDocument.source_text, raiseload=True))
    doc = await db.scalar(stmt)
    if doc is None:
        raise HTTPException(404, "Document not found")
    return base, doc


def invalidate_snapshot(request, owner, base_id):
    cache = getattr(request.app.state, "knowledge_cache", None)
    if cache is not None:
        cache.invalidate(owner, base_id)


def touch(base):
    base.content_version += 1
    base.updated_at = now()


@router.post("", response_model=BaseResponse, status_code=201)
async def create_base(body: BaseInput, request: Request, owner: Owner):
    async with db_factory(request).begin() as db:
        # Serialize each user's knowledge base creation, including the quota check.
        if await db.scalar(select(User.id).where(User.id == owner).with_for_update()) is None:
            raise HTTPException(401, "Invalid credentials")
        count = await db.scalar(select(func.count()).select_from(KnowledgeBase).where(
            KnowledgeBase.user_id == owner))
        if count >= MAX_BASES_PER_USER:
            raise HTTPException(409, "Knowledge base quota exceeded")
        base = KnowledgeBase(user_id=owner, name=body.name, description=body.description,
                             content_version=0, created_at=now(), updated_at=now())
        db.add(base)
        await db.flush()
        return BaseResponse.model_validate(base)


@router.get("", response_model=BasePage)
async def list_bases(request: Request, owner: Owner, limit: Limit=20, cursor: UUID | None=None):
    async with db_factory(request)() as db:
        stmt = select(KnowledgeBase).where(KnowledgeBase.user_id == owner)
        if cursor is not None:
            await owned(db, owner, cursor)
            stmt = stmt.where(KnowledgeBase.id > cursor)
        rows = list((await db.scalars(stmt.order_by(KnowledgeBase.id).limit(limit+1))).all())
        return BasePage(items=[BaseResponse.model_validate(r) for r in rows[:limit]],
                        next_cursor=rows[limit-1].id if len(rows)>limit else None)


@router.get("/{base_id}", response_model=BaseResponse)
async def get_base(base_id: UUID, request: Request, owner: Owner):
    async with db_factory(request)() as db:
        return BaseResponse.model_validate(await owned(db, owner, base_id))


@router.patch("/{base_id}", response_model=BaseResponse)
async def update_base(base_id: UUID, body: BasePatch, request: Request, owner: Owner):
    changes = body.model_dump(exclude_unset=True)
    if not changes or any(value is None for value in changes.values()):
        raise HTTPException(422, "Provide non-null fields to update")
    async with db_factory(request).begin() as db:
        base = await owned(db, owner, base_id, lock=True)
        for field, value in changes.items():
            setattr(base, field, value)
        base.updated_at = now()
        await db.flush()
        return BaseResponse.model_validate(base)


@router.delete("/{base_id}", status_code=204)
async def delete_base(base_id: UUID, request: Request, owner: Owner):
    async with db_factory(request).begin() as db:
        base = await owned(db, owner, base_id, lock=True)
        documents = select(KnowledgeDocument.id).where(KnowledgeDocument.knowledge_base_id == base.id)
        await db.execute(delete(KnowledgeIndexJob).where(KnowledgeIndexJob.document_id.in_(documents))
                         .execution_options(synchronize_session=False))
        await db.execute(delete(KnowledgeChunk).where(KnowledgeChunk.document_id.in_(documents))
                         .execution_options(synchronize_session=False))
        await db.execute(delete(KnowledgeDocument).where(KnowledgeDocument.knowledge_base_id == base.id))
        await db.delete(base)
        invalidate_snapshot(request, owner, base_id)
    return Response(status_code=204)


async def receive_text(request, filename):
    # The supplied name is metadata only. No path is constructed for reading/writing.
    if (filename != filename.strip() or "/" in filename or "\\" in filename
            or any(ord(c) < 32 or 127 <= ord(c) <= 159 for c in filename)):
        raise HTTPException(422, "Invalid filename")
    suffix = PurePath(filename).suffix.lower()
    if suffix not in (".txt", ".md"):
        raise HTTPException(415, "Only TXT and Markdown are supported")
    mime = request.headers.get("content-type", "").split(";", 1)[0].strip().lower()
    if mime not in ("text/plain", "text/markdown", "application/octet-stream"):
        raise HTTPException(415, "Send a raw text document body")
    declared = request.headers.get("content-length")
    if declared is not None:
        try:
            length = int(declared)
        except ValueError:
            raise HTTPException(400, "Invalid Content-Length") from None
        if length < 0:
            raise HTTPException(400, "Invalid Content-Length")
        if length > MAX_UPLOAD_BYTES:
            raise HTTPException(413, "Document exceeds 1 MiB")
    slots = request.app.state.knowledge_upload_slots
    if slots.locked():
        raise HTTPException(429, "Knowledge ingestion busy", headers={"Retry-After": "1"})
    await slots.acquire()
    task = None
    async def read():
        body = bytearray()
        async for data in request.stream():
            if len(body) + len(data) > MAX_UPLOAD_BYTES:
                raise HTTPException(413, "Document exceeds 1 MiB")
            body.extend(data)
        return bytes(body)
    def parse(raw):
        parsed = parse_text(raw, suffix)
        return parsed, chunk_text(parsed.text)
    try:
        try:
            raw = await asyncio.wait_for(read(), timeout=30)
        except asyncio.TimeoutError:
            raise HTTPException(408, "Upload deadline exceeded") from None
        # Parsing can continue after client cancellation; release only at actual completion.
        task = asyncio.create_task(asyncio.to_thread(parse, raw))
        def finished(done):
            slots.release()
            if not done.cancelled():
                done.exception()
        task.add_done_callback(finished)
        try:
            return await asyncio.shield(task)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from None
    finally:
        if task is None:
            slots.release()


@router.post("/{base_id}/documents", response_model=DocumentResponse, status_code=201)
async def upload_document(base_id: UUID, filename: Filename, request: Request,
                          response: Response, owner: Owner):
    factory_ = db_factory(request)
    # Authenticate scope before accepting the potentially expensive body.
    async with factory_() as db:
        await owned(db, owner, base_id)
    parsed, chunks = await receive_text(request, filename)
    async with factory_.begin() as db:
        # Recheck after parsing; serializes upload/delete and duplicate claims for this base.
        base = await owned(db, owner, base_id, lock=True)
        duplicate = await db.scalar(select(KnowledgeDocument).options(defer(KnowledgeDocument.source_text, raiseload=True)).where(
            KnowledgeDocument.knowledge_base_id == base_id,
            KnowledgeDocument.content_hash == parsed.source_sha256))
        if duplicate is not None:
            response.status_code = 200
            return DocumentResponse.model_validate(duplicate)
        count = await db.scalar(select(func.count()).select_from(KnowledgeDocument).where(
            KnowledgeDocument.knowledge_base_id == base_id))
        if count >= MAX_DOCUMENTS_PER_BASE:
            raise HTTPException(409, "Document quota exceeded")
        doc = KnowledgeDocument(knowledge_base_id=base_id, filename=filename,
            content_hash=parsed.source_sha256, source_text=parsed.text,
            source_bytes=parsed.source_bytes, chunk_count=len(chunks), status="parsed", created_at=now())
        db.add(doc)
        await db.flush()
        db.add_all([KnowledgeChunk(document_id=doc.id, ordinal=c.ordinal,
                    start_offset=c.start, end_offset=c.end, content=c.text) for c in chunks])
        touch(base)
        invalidate_snapshot(request, owner, base_id)
        if request.app.state.settings.knowledge_async_indexing_enabled:
            from app.knowledge.jobs import enqueue
            await enqueue(db, base, doc, vector_engine(request).knowledge_fingerprint,
                          request.app.state.settings.knowledge_index_max_attempts)
        await db.flush()
        return DocumentResponse.model_validate(doc)


@router.get("/{base_id}/documents", response_model=DocumentPage)
async def list_documents(base_id: UUID, request: Request, owner: Owner,
                         limit: Limit=20, cursor: UUID | None=None):
    async with db_factory(request)() as db:
        await owned(db, owner, base_id)
        stmt = select(KnowledgeDocument).options(defer(KnowledgeDocument.source_text, raiseload=True)).where(
            KnowledgeDocument.knowledge_base_id == base_id)
        if cursor is not None:
            await owned_document(db, owner, base_id, cursor)
            stmt = stmt.where(KnowledgeDocument.id > cursor)
        rows = list((await db.scalars(stmt.order_by(KnowledgeDocument.id).limit(limit+1))).all())
        return DocumentPage(items=[DocumentResponse.model_validate(r) for r in rows[:limit]],
                            next_cursor=rows[limit-1].id if len(rows)>limit else None)


@router.get("/{base_id}/documents/{document_id}", response_model=DocumentResponse)
async def get_document(base_id: UUID, document_id: UUID, request: Request, owner: Owner):
    async with db_factory(request)() as db:
        _, doc = await owned_document(db, owner, base_id, document_id)
        return DocumentResponse.model_validate(doc)


@router.get("/{base_id}/documents/{document_id}/source", response_class=PlainTextResponse)
async def get_source(base_id: UUID, document_id: UUID, request: Request, owner: Owner):
    async with db_factory(request)() as db:
        _, doc = await owned_document(db, owner, base_id, document_id, include_source=True)
        return PlainTextResponse(doc.source_text, headers={"Cache-Control": "no-store", "X-Content-Type-Options": "nosniff"})


@router.get("/{base_id}/documents/{document_id}/chunks", response_model=ChunkPage)
async def list_chunks(base_id: UUID, document_id: UUID, request: Request, owner: Owner,
                      limit: Limit=20, cursor: Annotated[int | None, Query(ge=0, le=4095)]=None):
    async with db_factory(request)() as db:
        await owned_document(db, owner, base_id, document_id)
        stmt = select(KnowledgeChunk).options(defer(KnowledgeChunk.embedding, raiseload=True)).where(KnowledgeChunk.document_id == document_id)
        if cursor is not None:
            stmt = stmt.where(KnowledgeChunk.ordinal > cursor)
        rows = list((await db.scalars(stmt.order_by(KnowledgeChunk.ordinal).limit(limit+1))).all())
        return ChunkPage(items=[ChunkResponse.model_validate(r) for r in rows[:limit]],
                         next_cursor=rows[limit-1].ordinal if len(rows)>limit else None)


@router.delete("/{base_id}/documents/{document_id}", status_code=204)
async def delete_document(base_id: UUID, document_id: UUID, request: Request, owner: Owner):
    async with db_factory(request).begin() as db:
        base, doc = await owned_document(db, owner, base_id, document_id, lock=True)
        await db.execute(delete(KnowledgeIndexJob).where(KnowledgeIndexJob.document_id == doc.id))
        await db.execute(delete(KnowledgeChunk).where(KnowledgeChunk.document_id == doc.id))
        await db.delete(doc)
        touch(base)
        invalidate_snapshot(request, owner, base_id)
    return Response(status_code=204)


async def compute(request, operation, *args):
    """Bound work and hold its slot until the actual thread finishes."""
    slots = request.app.state.knowledge_compute_slots
    metrics = getattr(request.app.state, "metrics", None)
    if slots.locked():
        if metrics is not None:
            metrics.rejected.labels("knowledge_compute").inc()
        raise HTTPException(429, "Knowledge compute busy", headers={"Retry-After": "1"})
    await slots.acquire()
    tasks = request.app.state.knowledge_tasks
    task = asyncio.create_task(asyncio.to_thread(operation, *args))
    tasks.add(task)
    started = metrics.begin("knowledge_compute") if metrics is not None else None

    def finished(done):
        tasks.discard(done)
        slots.release()
        if metrics is not None:
            metrics.task_done("knowledge_compute", started, done)
        if not done.cancelled():
            done.exception()

    task.add_done_callback(finished)
    return await asyncio.shield(task)


def vector_engine(request):
    engine = request.app.state.engine
    if not all(hasattr(engine, name) for name in (
            "knowledge_fingerprint", "encode_knowledge_document", "encode_knowledge_query")):
        raise HTTPException(503, "Knowledge encoder unavailable")
    return engine


@router.post("/{base_id}/documents/{document_id}/index", response_model=DocumentResponse)
async def index_document(base_id: UUID, document_id: UUID, request: Request,
                         response: Response, owner: Owner):
    """Sync by default; opt-in background mode queues or retries a durable job."""
    from app.knowledge.indexing import encode_document, publish_embeddings, IndexCapacityError
    from app.knowledge.jobs import enqueue, get_job, ACTIVE

    factory_ = db_factory(request)
    settings = request.app.state.settings
    if settings.knowledge_async_indexing_enabled:
        async with factory_.begin() as db:
            base, doc = await owned_document(db, owner, base_id, document_id, lock=True)
            fingerprint = vector_engine(request).knowledge_fingerprint
            job = await enqueue(db, base, doc, fingerprint, settings.knowledge_index_max_attempts)
            if job is not None:
                response.status_code = 202
                invalidate_snapshot(request, owner, base_id)
            await db.flush()
            return DocumentResponse.model_validate(doc)

    async with factory_() as db:
        _, doc = await owned_document(db, owner, base_id, document_id, include_source=True)
        engine = vector_engine(request)
        fingerprint = engine.knowledge_fingerprint
        job = await get_job(db, document_id)
        if job is not None and job.status in ACTIVE:
            raise HTTPException(409, "Background index job pending; enable indexing worker")
        if doc.status == "ready" and doc.indexed_model == fingerprint:
            return DocumentResponse.model_validate(doc)
        source = doc.source_text
        content_hash = doc.content_hash
    try:
        encoded = await compute(request, encode_document, engine, source, settings.embedding_dim)
    except ValueError:
        raise HTTPException(422, "Document cannot be encoded within model limits") from None

    async with factory_.begin() as db:
        base, doc = await owned_document(db, owner, base_id, document_id, lock=True)
        job = await get_job(db, document_id, lock=True)
        if job is not None and job.status in ACTIVE:
            raise HTTPException(409, "Background index job pending")
        if doc.content_hash != content_hash or engine.knowledge_fingerprint != fingerprint:
            raise HTTPException(409, "Document or model changed; retry indexing")
        if doc.status == "ready" and doc.indexed_model == fingerprint:
            return DocumentResponse.model_validate(doc)
        try:
            await publish_embeddings(db, base, doc, encoded, fingerprint)
        except IndexCapacityError:
            raise HTTPException(409, "Knowledge base indexed chunk quota exceeded") from None
        invalidate_snapshot(request, owner, base_id)
        await db.flush()
        return DocumentResponse.model_validate(doc)


@router.get("/{base_id}/documents/{document_id}/index-job", response_model=IndexJobResponse)
async def get_index_job(base_id: UUID, document_id: UUID, request: Request, owner: Owner):
    from app.knowledge.jobs import get_job
    async with db_factory(request)() as db:
        await owned_document(db, owner, base_id, document_id)
        job = await get_job(db, document_id)
        if job is None:
            raise HTTPException(404, "Index job not found")
        return IndexJobResponse.model_validate(job)


@router.post("/{base_id}/search", response_model=KnowledgeSearchResponse)
async def search_base(base_id: UUID, body: SearchRequest, request: Request, owner: Owner):
    return await scoped_search(base_id, body, request, owner)


async def scoped_search(base_id, body, request, owner, *, expected_version=None):
    """Internal service shared by direct search and private Agent tools."""
    from app.knowledge.vectors import exact_top_k, MAX_READY_CHUNKS
    from app.knowledge.index_cache import FaissSnapshot, SnapshotKey
    from app.retrieval.document_store import Document

    started = perf_counter()
    factory_ = db_factory(request)
    settings = request.app.state.settings
    backend = settings.knowledge_search_backend
    cache = request.app.state.knowledge_cache
    k = body.retrieve_top_k if body.retrieve_top_k is not None else settings.retrieve_top_k
    n = body.rerank_top_k if body.rerank_top_k is not None else min(k, settings.rerank_top_k)
    if n > k:
        raise HTTPException(422, "rerank_top_k must not exceed retrieve_top_k")

    async with factory_.begin() as db:
        base = await owned(db, owner, base_id, lock=True)
        engine = vector_engine(request)
        if expected_version is not None and base.content_version != expected_version:
            raise HTTPException(409, "Knowledge base changed during turn; start a new session if needed")
        key = SnapshotKey(owner, base_id, base.content_version,
                          engine.knowledge_fingerprint, settings.embedding_dim)
        stale = await db.scalar(select(KnowledgeDocument.id).where(
            KnowledgeDocument.knowledge_base_id == base_id, KnowledgeDocument.status == "ready",
            (KnowledgeDocument.indexed_model.is_(None)) |
            (KnowledgeDocument.indexed_model != key.fingerprint)
        ).limit(1))
        if stale is not None:
            raise HTTPException(409, "Model changed; reindex ready documents")
        snapshot = cache.get(key) if cache is not None else None
        cache_status = "disabled" if cache is None else ("hit" if snapshot is not None else "miss")
        rows = []
        if snapshot is None:
            rows = list((await db.execute(select(KnowledgeChunk.id, KnowledgeChunk.embedding)
              .join(KnowledgeDocument, KnowledgeDocument.id == KnowledgeChunk.document_id)
              .where(KnowledgeDocument.knowledge_base_id == base_id,
                     KnowledgeDocument.status == "ready",
                     KnowledgeDocument.indexed_model == key.fingerprint)
              .order_by(KnowledgeChunk.id).limit(MAX_READY_CHUNKS + 1))).all())
            if len(rows) > MAX_READY_CHUNKS:
                raise HTTPException(409, "Knowledge base indexed chunk quota exceeded")
    read_done = perf_counter()

    def recall():
        current = snapshot
        if backend == "faiss" and current is None:
            current = FaissSnapshot(key, rows)
        if (current is not None and current.count == 0) or (current is None and not rows):
            return current, [], 0.0, 0.0
        encoded_at = perf_counter()
        query_vector = engine.encode_knowledge_query(body.query)
        search_at = perf_counter()
        dense = (current.search(query_vector, k) if current is not None else
                 exact_top_k(rows, query_vector, key.dim, k))
        return current, dense, (search_at - encoded_at)*1000, (perf_counter()-search_at)*1000

    def check_version(base):
        if base.content_version != key.version or engine.knowledge_fingerprint != key.fingerprint:
            raise HTTPException(409, "Knowledge base changed; retry search")

    try:
        built, dense, encode_ms, search_ms = await compute(request, recall)
    except ValueError:
        raise HTTPException(422, "Knowledge query or stored vectors cannot be processed") from None
    recall_done = perf_counter()
    # Re-fetch only selected text and provenance, never store them in the cache.
    async with factory_.begin() as db:
        base = await owned(db, owner, base_id, lock=True)
        check_version(base)
        ids = [pid for pid, _ in dense]
        candidates = []
        if ids:
            candidates = list((await db.execute(select(
                KnowledgeChunk.id, KnowledgeChunk.content, KnowledgeChunk.start_offset,
                KnowledgeChunk.end_offset, KnowledgeDocument.id.label("document_id"),
                KnowledgeDocument.filename,
            ).join(KnowledgeDocument, KnowledgeDocument.id == KnowledgeChunk.document_id)
              .where(KnowledgeDocument.knowledge_base_id == base_id,
                     KnowledgeDocument.status == "ready",
                     KnowledgeDocument.indexed_model == key.fingerprint,
                     KnowledgeChunk.id.in_(ids)))).all())
        if {r.id for r in candidates} != set(ids):
            raise HTTPException(409, "Knowledge candidates changed; retry search")
    lookup_done = perf_counter()

    def rank():
        metadata = {r.id: r for r in candidates}
        scores = {pid: (score, i) for i, (pid, score) in enumerate(dense, 1)}
        if body.use_reranker and dense:
            ranked = engine.rerank(body.query, [Document(pid, metadata[pid].content)
                                               for pid, _ in dense], n)
            if len(ranked) != min(n, len(dense)) or len({r.passage_id for r in ranked}) != len(ranked):
                raise RuntimeError("Invalid private reranking count")
            ordered = []
            for i, item in enumerate(ranked, 1):
                if (item.passage_id not in scores or item.rank != i
                        or item.original_rank != scores[item.passage_id][1]
                        or item.text != metadata[item.passage_id].content):
                    raise RuntimeError("Invalid private reranking identity")
                ordered.append((item.passage_id, item.rerank_score))
        else:
            ordered = [(pid, None) for pid, _ in dense[:n]]
        hits = []
        for i, (pid, rerank_score) in enumerate(ordered, 1):
            r = metadata[pid]
            score, original = scores[pid]
            hits.append(KnowledgeHit(passage_id=pid, text=r.content,
                retrieval_score=score, rerank_score=rerank_score, retrieval_rank=original,
                rank=i, document_id=r.document_id, filename=r.filename,
                start_offset=r.start_offset, end_offset=r.end_offset))
        return hits

    try:
        hits = await compute(request, rank) if dense else []
    except ValueError:
        raise HTTPException(422, "Knowledge query cannot be reranked") from None
    rank_done = perf_counter()
    async with factory_.begin() as db:
        base = await owned(db, owner, base_id, lock=True)
        check_version(base)
        if cache is not None and snapshot is None and built is not None:
            if not cache.publish(built):
                cache_status = "bypass"
    ended = perf_counter()
    return KnowledgeSearchResponse(knowledge_base_id=base_id, content_version=key.version,
        candidate_count=len(dense), results=hits, search_backend=backend, cache_status=cache_status,
        timings_ms={"snapshot_read": (read_done-started)*1000,
                    "recall_stage": (recall_done-read_done)*1000,
                    "query_encode": encode_ms, "vector_search": search_ms,
                    "candidate_lookup": (lookup_done-recall_done)*1000,
                    "rank_stage": (rank_done-lookup_done)*1000,
                    "finalize": (ended-rank_done)*1000, "total": (ended-started)*1000})
