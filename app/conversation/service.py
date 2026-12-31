"""Short business transactions; never hold a row lock during model inference."""
from datetime import datetime, timezone
from dataclasses import dataclass
from uuid import UUID

from fastapi import HTTPException
from sqlalchemy import select, tuple_

from app.conversation.models import KnowledgeBase, Message, Session
from app.conversation.schemas import MessagePage, MessageResponse, SessionPage, SessionResponse, TurnResponse, TurnStatusResponse


def now():
    return datetime.now(timezone.utc)


async def owned(db, user_id, session_id, *, lock=False, include_deleted=False):
    stmt = select(Session).where(Session.id == session_id, Session.user_id == user_id)
    if not include_deleted:
        stmt = stmt.where(Session.deleted_at.is_(None))
    if lock:
        stmt = stmt.with_for_update()
    session = await db.scalar(stmt)
    if session is None:
        raise HTTPException(404, "Session not found")
    return session


@dataclass(frozen=True)
class KnowledgeScope:
    base_id: UUID
    version: int


async def owned_knowledge(db, user_id, base_id, *, lock=False):
    stmt = select(KnowledgeBase).where(KnowledgeBase.id == base_id,
                                      KnowledgeBase.user_id == user_id)
    if lock:
        stmt = stmt.with_for_update()
    base = await db.scalar(stmt)
    if base is None:
        raise HTTPException(404, "Knowledge base not found")
    return base


async def list_sessions(factory, user_id, limit, cursor):
    async with factory() as db:
        stmt = select(Session).where(Session.user_id == user_id, Session.deleted_at.is_(None))
        if cursor is not None:
            anchor = await owned(db, user_id, cursor, include_deleted=True)
            stmt = stmt.where(tuple_(Session.created_at, Session.id) < (anchor.created_at, anchor.id))
        rows = list(await db.scalars(stmt.order_by(Session.created_at.desc(), Session.id.desc()).limit(limit+1)))
        return SessionPage(items=[SessionResponse.model_validate(s) for s in rows[:limit]],
                           next_cursor=rows[limit-1].id if len(rows)>limit else None)


async def list_messages(factory, user_id, session_id, limit, cursor):
    async with factory() as db:
        await owned(db, user_id, session_id)
        stmt = select(Message).where(Message.session_id == session_id)
        if cursor is not None:
            stmt = stmt.where(Message.id < cursor)
        rows = list(await db.scalars(stmt.order_by(Message.id.desc()).limit(limit+1)))
        return MessagePage(items=[MessageResponse.model_validate(m) for m in rows[:limit]],
                           next_cursor=rows[limit-1].id if len(rows)>limit else None)


async def request_message(db, session_id, request_id, role="user"):
    return await db.scalar(select(Message).where(Message.session_id == session_id,
                                                 Message.request_id == request_id, Message.role == role))


async def turn_status(factory, user_id, session_id, request_id):
    async with factory() as db:
        await owned(db, user_id, session_id)
        user = await request_message(db, session_id, request_id)
        if user is None:
            raise HTTPException(404, "Message request not found")
        pair = None
        if user.status == "completed":
            assistant = await request_message(db, session_id, request_id, "assistant")
            if assistant is None:
                raise RuntimeError("Missing completed assistant message")
            pair = TurnResponse(user=MessageResponse.model_validate(user),
                                assistant=MessageResponse.model_validate(assistant))
        return TurnStatusResponse(request_id=request_id, status=user.status, turn=pair)


async def unresolved(db, session_id, *, include_failed=True):
    statuses = ("pending", "failed") if include_failed else ("pending",)
    return await db.scalar(select(Message.id).where(Message.session_id == session_id,
                         Message.role == "user", Message.status.in_(statuses)).limit(1))


async def claim(factory, user_id, session_id, request_id, query, *, knowledge_enabled=False):
    """Return cached pair or commit a pending user message before calling Agent.

    The owner row serializes competing claims across connections/processes.
    An unresolved request fails closed; replaying it might duplicate a checkpoint.
    """
    async with factory.begin() as db:
        session = await owned(db, user_id, session_id, lock=True)
        existing = await request_message(db, session_id, request_id)
        if existing is not None:
            if existing.content != query:
                raise HTTPException(409, "Idempotency key already used for a different query")
            if existing.status != "completed":
                raise HTTPException(409, "Request pending or failed; check message history")
            assistant = await request_message(db, session_id, request_id, "assistant")
            if assistant is None:
                raise RuntimeError("Missing completed assistant message")
            return TurnResponse(user=MessageResponse.model_validate(existing),
                                assistant=MessageResponse.model_validate(assistant)), None, None
        if await unresolved(db, session_id) is not None:
            raise HTTPException(409, "Session has an unresolved request; check message history")
        scope = None
        if session.knowledge_base_id is not None:
            if not knowledge_enabled:
                raise HTTPException(503, "Knowledge API unavailable")
            base = await owned_knowledge(db, user_id, session.knowledge_base_id, lock=True)
            scope = KnowledgeScope(base.id, base.content_version)
        user = Message(session_id=session_id, role="user", content=query,
                       request_id=request_id, status="pending", details={})
        db.add(user)
        session.updated_at = now()
        await db.flush()
        return None, session.thread_id, scope


async def finish(factory, user_id, session_id, request_id, result, *, scope=None):
    answer = result["answer"]
    details = {"resolved_question": result["resolved_question"],
               "citations": answer["citations"], "insufficient_evidence": answer["insufficient_evidence"],
               "cited_evidence": result.get("cited_evidence", [])}
    async with factory.begin() as db:
        session = await owned(db, user_id, session_id, lock=True)
        if session.knowledge_base_id != (scope.base_id if scope else None):
            raise RuntimeError("Session scope mismatch")
        if scope is not None:
            base = await owned_knowledge(db, user_id, scope.base_id, lock=True)
            if base.content_version != scope.version:
                raise HTTPException(409, "Knowledge base changed during turn")
            details.update(knowledge_base_id=str(scope.base_id),
                           knowledge_content_version=scope.version)
        user = await request_message(db, session_id, request_id)
        if user is None or user.status != "pending":
            raise RuntimeError("Missing pending user message")
        assistant = Message(session_id=session_id, role="assistant", content=answer["answer"],
                            request_id=request_id, status="completed", details=details)
        user.status = "completed"
        db.add(assistant)
        session.updated_at = now()
        await db.flush()
        return TurnResponse(user=MessageResponse.model_validate(user),
                            assistant=MessageResponse.model_validate(assistant))


async def mark_failed(factory, user_id, session_id, request_id):
    async with factory.begin() as db:
        await owned(db, user_id, session_id, lock=True)
        user = await request_message(db, session_id, request_id)
        if user is not None and user.status == "pending":
            user.status = "failed"
