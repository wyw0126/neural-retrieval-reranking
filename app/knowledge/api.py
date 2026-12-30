"""Opt-in JWT-scoped parsed knowledge resources; indexing is intentionally separate."""
import asyncio
from pathlib import PurePath
from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, HTTPException, Query, Request, Response
from fastapi.responses import PlainTextResponse
from sqlalchemy import delete, func, select
from sqlalchemy.orm import defer

from app.conversation.api import Owner, Limit, factory
from app.conversation.models import User, KnowledgeBase, KnowledgeDocument, KnowledgeChunk
from app.conversation.service import now
from app.knowledge.chunking import MAX_UPLOAD_BYTES, chunk_text, parse_text
from app.knowledge.schemas import (BaseInput, BasePatch, BaseResponse, BasePage, DocumentResponse,
                                    DocumentPage, ChunkResponse, ChunkPage)

router = APIRouter(prefix="/knowledge-bases", tags=["knowledge"])
MAX_BASES_PER_USER = 50
MAX_DOCUMENTS_PER_BASE = 100
Filename = Annotated[str, Query(min_length=1, max_length=200)]


def db_factory(request):
    db = factory(request)
    if not request.app.state.settings.knowledge_enabled:
        raise HTTPException(503, "Knowledge API unavailable")
    return db


async def owned(db, owner, base_id, *, lock=False):
    stmt = select(KnowledgeBase).where(KnowledgeBase.id == base_id, KnowledgeBase.user_id == owner)
    if lock:
        stmt = stmt.with_for_update()
    base = await db.scalar(stmt)
    if base is None:
        raise HTTPException(404, "Knowledge base not found")
    return base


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
        await db.execute(delete(KnowledgeChunk).where(KnowledgeChunk.document_id.in_(documents))
                         .execution_options(synchronize_session=False))
        await db.execute(delete(KnowledgeDocument).where(KnowledgeDocument.knowledge_base_id == base.id))
        await db.delete(base)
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
        stmt = select(KnowledgeChunk).where(KnowledgeChunk.document_id == document_id)
        if cursor is not None:
            stmt = stmt.where(KnowledgeChunk.ordinal > cursor)
        rows = list((await db.scalars(stmt.order_by(KnowledgeChunk.ordinal).limit(limit+1))).all())
        return ChunkPage(items=[ChunkResponse.model_validate(r) for r in rows[:limit]],
                         next_cursor=rows[limit-1].ordinal if len(rows)>limit else None)


@router.delete("/{base_id}/documents/{document_id}", status_code=204)
async def delete_document(base_id: UUID, document_id: UUID, request: Request, owner: Owner):
    async with db_factory(request).begin() as db:
        base, doc = await owned_document(db, owner, base_id, document_id, lock=True)
        await db.execute(delete(KnowledgeChunk).where(KnowledgeChunk.document_id == doc.id))
        await db.delete(doc)
        touch(base)
    return Response(status_code=204)
