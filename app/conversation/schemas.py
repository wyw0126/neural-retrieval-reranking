from datetime import datetime
from typing import Annotated, Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from app.schemas import QueryText, RequestModel


class Credentials(RequestModel):
    username: Annotated[str, StringConstraints(strip_whitespace=True, min_length=3, max_length=64,
                                                pattern=r"^[A-Za-z0-9_.-]+$")]
    password: Annotated[str, StringConstraints(min_length=12, max_length=128)]


class UserResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: UUID
    username: str
    created_at: datetime


class TokenResponse(BaseModel):
    access_token: str
    token_type: Literal["bearer"] = "bearer"


Title = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=200)]


class SessionInput(RequestModel):
    title: Title = "New conversation"
    knowledge_base_id: Annotated[UUID, Field(strict=False)] | None = None


class SessionPatch(RequestModel):
    title: Title


class SessionResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: UUID
    title: str
    knowledge_base_id: UUID | None = None
    created_at: datetime
    updated_at: datetime


class MessageInput(RequestModel):
    query: QueryText


class MessageResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: int
    session_id: UUID
    role: Literal["user", "assistant"]
    content: str
    status: Literal["pending", "completed", "failed"]
    request_id: str
    details: dict
    created_at: datetime


class SessionPage(BaseModel):
    items: list[SessionResponse]
    next_cursor: UUID | None


class MessagePage(BaseModel):
    items: list[MessageResponse]
    next_cursor: int | None


class TurnResponse(BaseModel):
    user: MessageResponse
    assistant: MessageResponse


class TurnStatusResponse(BaseModel):
    request_id: str
    status: Literal["pending", "completed", "failed"]
    turn: TurnResponse | None = None
