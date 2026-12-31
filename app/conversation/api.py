"""Opt-in multi-user API; legacy /agent endpoints retain their original API key."""
import asyncio
import json
import logging
from time import perf_counter
from typing import Annotated
from uuid import UUID, uuid4

import jwt
from fastapi import APIRouter, Depends, Header, HTTPException, Path, Query, Request, Response
from fastapi.responses import StreamingResponse, JSONResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError

from app.api.agent import bounded, start_agent_task, await_agent_task, agent_busy
from app.api.errors import error_response, http_handler
from app.agent.progress import sink, emit
from app.conversation.sse import ProgressBuffer, stream_events
from app.conversation import security, service
from app.conversation.guard import GuardedBusinessRoute, BusinessRateLimited, is_compute
from app.conversation.models import Session, User
from app.conversation.schemas import (Credentials, MessageInput, MessagePage, SessionInput,
    SessionPage, SessionPatch, SessionResponse, TokenResponse, TurnResponse, TurnStatusResponse, UserResponse)

router = APIRouter(tags=["conversation"], route_class=GuardedBusinessRoute)
bearer = HTTPBearer(auto_error=False, scheme_name="ConversationJWT")
log = logging.getLogger(__name__)


def factory(request: Request):
    db = getattr(request.app.state, "business_db", None)
    if db is None or not request.app.state.ready:
        raise HTTPException(503, "Conversation API unavailable")
    return db


def unauthorized():
    return HTTPException(401, "Invalid credentials", headers={"WWW-Authenticate": "Bearer"})


async def current_user(request: Request,
                       credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(bearer)]):
    db_factory = factory(request)
    if credentials is None:
        raise unauthorized()
    try:
        user_id = security.token_user(credentials.credentials, request.app.state.settings)
    except (jwt.InvalidTokenError, ValueError, TypeError):
        raise unauthorized() from None
    guard = getattr(request.app.state, "business_guard", None)
    if guard is not None:
        wait = await guard.check_user(user_id, expensive=is_compute(request))
        if wait:
            raise BusinessRateLimited(wait)
    async with db_factory() as db:
        if await db.get(User, user_id) is None:
            raise unauthorized()
    return user_id


Owner = Annotated[UUID, Depends(current_user)]
Limit = Annotated[int, Query(ge=1, le=100)]
IdempotencyKey = Annotated[str, Header(alias="Idempotency-Key", min_length=1, max_length=64,
                                      pattern=r"^[A-Za-z0-9_-]+$")]


async def password_work(request, operation, *args):
    slots = request.app.state.business_auth_slots
    if slots.locked():
        raise HTTPException(429, "Authentication service busy", headers={"Retry-After": "1"})
    await slots.acquire()
    task = asyncio.create_task(asyncio.to_thread(operation, *args))
    # Thread work is not cancelled by a disconnected client.
    def done(t):
        slots.release()
        if not t.cancelled():
            t.exception()
    task.add_done_callback(done)
    return await asyncio.shield(task)


@router.post("/auth/register", response_model=UserResponse, status_code=201)
async def register(body: Credentials, request: Request):
    db_factory = factory(request)
    encoded = await password_work(request, security.hash_password, body.password)
    try:
        async with db_factory.begin() as db:
            user = User(username=body.username.lower(), password_hash=encoded)
            db.add(user)
            await db.flush()
            return UserResponse.model_validate(user)
    except IntegrityError:
        raise HTTPException(409, "Username unavailable") from None


@router.post("/auth/login", response_model=TokenResponse)
async def login(body: Credentials, request: Request, response: Response):
    db_factory = factory(request)
    async with db_factory() as db:
        user = await db.scalar(select(User).where(User.username == body.username.lower()))
    if not await password_work(request, security.verify_password, body.password,
                               user.password_hash if user else None):
        raise unauthorized()
    response.headers["Cache-Control"] = "no-store"
    return TokenResponse(access_token=security.issue_token(user.id, request.app.state.settings))


@router.post("/sessions", response_model=SessionResponse, status_code=201)
async def create_session(body: SessionInput, request: Request, owner: Owner):
    session_id = uuid4()
    async with factory(request).begin() as db:
        # Old HTTP threads are 64 hex digits; business threads use a separate namespace.
        if body.knowledge_base_id is not None:
            if not request.app.state.settings.knowledge_enabled:
                raise HTTPException(503, "Knowledge API unavailable")
            await service.owned_knowledge(db, owner, body.knowledge_base_id, lock=True)
        created = service.now()
        session = Session(id=session_id, user_id=owner, thread_id="biz_"+session_id.hex, title=body.title,
                          knowledge_base_id=body.knowledge_base_id,
                          created_at=created, updated_at=created)
        db.add(session)
        await db.flush()
        return SessionResponse.model_validate(session)


@router.get("/sessions", response_model=SessionPage)
async def sessions(request: Request, owner: Owner, limit: Limit=20, cursor: UUID | None=None):
    return await service.list_sessions(factory(request), owner, limit, cursor)


@router.get("/sessions/{session_id}", response_model=SessionResponse)
async def get_session(session_id: UUID, request: Request, owner: Owner):
    async with factory(request)() as db:
        return SessionResponse.model_validate(await service.owned(db, owner, session_id))


@router.patch("/sessions/{session_id}", response_model=SessionResponse)
async def rename_session(session_id: UUID, body: SessionPatch, request: Request, owner: Owner):
    async with factory(request).begin() as db:
        session = await service.owned(db, owner, session_id, lock=True)
        session.title = body.title
        session.updated_at = service.now()
        await db.flush()
        return SessionResponse.model_validate(session)


@router.delete("/sessions/{session_id}", status_code=204)
async def delete_session(session_id: UUID, request: Request, owner: Owner):
    async with factory(request).begin() as db:
        session = await service.owned(db, owner, session_id, lock=True, include_deleted=True)
        if session.deleted_at is None:
            if await service.unresolved(db, session_id, include_failed=False) is not None:
                raise HTTPException(409, "Session has a pending request")
            session.deleted_at = session.updated_at = service.now()
    return Response(status_code=204)


@router.get("/sessions/{session_id}/messages", response_model=MessagePage)
async def messages(session_id: UUID, request: Request, owner: Owner, limit: Limit=20,
                   cursor: Annotated[int | None, Query(ge=1, le=2**63-1)]=None):
    return await service.list_messages(factory(request), owner, session_id, limit, cursor)


async def execute_turn(request, db_factory, owner, session_id, request_id, query):
    """Both transports share the same claim, graph invocation and commit."""
    settings = request.app.state.settings
    emit("claim", "started")
    cached, thread, scope = await service.claim(db_factory, owner, session_id, request_id, query,
                                                 knowledge_enabled=settings.knowledge_enabled)
    emit("claim", "completed")
    if cached is not None:
        emit("replay", "completed")
        return cached
    try:
        conversation = request.app.state.conversation
        options = {"evidence_retention": settings.agent_iterative_enabled}
        if scope is not None:
            from app.agent.graph import AgentEngine
            from app.knowledge.agent_backend import ScopedKnowledgeBackend
            backend = ScopedKnowledgeBackend(request, owner, scope)
            scoped_agent = AgentEngine(settings, backend, conversation.llm, private_corpus=True)
            result = await conversation.answer(thread, query, scoped_agent=scoped_agent, **options)
            result = backend.attach_provenance(result)
        else:
            result = await conversation.answer(thread, query, **options)
        t = perf_counter()
        emit("persist", "started")
        try:
            completed = await service.finish(db_factory, owner, session_id, request_id, result, scope=scope)
        except Exception:
            emit("persist", "failed", (perf_counter()-t)*1000)
            raise
        emit("persist", "completed", (perf_counter()-t)*1000)
        return completed
    except Exception:
        # Never replay an ambiguous checkpoint automatically.
        try:
            await service.mark_failed(db_factory, owner, session_id, request_id)
        except Exception:
            log.error("Could not mark failed business request; pending claim preserved")
        raise


async def authorize_turn(request, owner, session_id):
    db_factory = factory(request)
    async with db_factory() as db:
        await service.owned(db, owner, session_id)
    return db_factory


@router.post("/sessions/{session_id}/messages", response_model=TurnResponse)
async def send_message(session_id: UUID, body: MessageInput, request: Request,
                       owner: Owner, request_id: IdempotencyKey):
    db_factory = await authorize_turn(request, owner, session_id)
    return await bounded(request, lambda: execute_turn(
        request, db_factory, owner, session_id, request_id, body.query))


@router.get("/sessions/{session_id}/messages/{request_id}/status",
            response_model=TurnStatusResponse)
async def message_status(session_id: UUID, request: Request, owner: Owner,
                         request_id: Annotated[str, Path(min_length=1, max_length=64,
                                             pattern=r"^[A-Za-z0-9_-]+$")]):
    return await service.turn_status(factory(request), owner, session_id, request_id)


@router.post("/sessions/{session_id}/messages/stream", response_class=StreamingResponse,
             responses={200: {"content": {"text/event-stream": {"schema": {"type": "string"}}}}})
async def stream_message(session_id: UUID, body: MessageInput, request: Request,
                         owner: Owner, request_id: IdempotencyKey):
    db_factory = await authorize_turn(request, owner, session_id)
    if not request.app.state.settings.business_stream_enabled:
        raise HTTPException(503, "Conversation streaming unavailable")
    progress = ProgressBuffer()

    async def run():
        token = sink.set(progress.emit)
        try:
            return await execute_turn(request, db_factory, owner, session_id, request_id, body.query)
        finally:
            sink.reset(token)

    task = await start_agent_task(request, run)
    if task is None:
        return agent_busy(request)
    deadline = asyncio.get_running_loop().time() + request.app.state.settings.agent_request_timeout

    async def result():
        try:
            value = await await_agent_task(request, task,
                timeout=deadline-asyncio.get_running_loop().time())
            if not isinstance(value, JSONResponse):
                return "done", {"turn": TurnResponse.model_validate(value).model_dump(mode="json")}
        except HTTPException as exc:
            value = await http_handler(request, exc)
        except Exception as exc:
            log.error("request_id=%s stream_error=%s", request.state.request_id, type(exc).__name__)
            value = error_response(request, 500, "INTERNAL_ERROR", "Internal server error")
        return "error", {"http_status": value.status_code, "error": json.loads(value.body)}

    return StreamingResponse(stream_events(progress, result, request_id),
        media_type="text/event-stream",
        headers={"Cache-Control":"no-store", "X-Accel-Buffering":"no"})
