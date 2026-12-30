"""Private knowledge resource response contracts (never return source text implicitly)."""
from datetime import datetime
from typing import Annotated, Literal
from uuid import UUID

from pydantic import StringConstraints

from app.schemas import RequestModel, ResponseModel


Name = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=200)]
Description = Annotated[str, StringConstraints(max_length=2000)]


class BaseInput(RequestModel):
    name: Name
    description: Description = ""


class BasePatch(RequestModel):
    name: Name | None = None
    description: Description | None = None


class BaseResponse(ResponseModel):
    id: UUID
    name: str
    description: str
    content_version: int
    created_at: datetime
    updated_at: datetime


class BasePage(ResponseModel):
    items: list[BaseResponse]
    next_cursor: UUID | None


class DocumentResponse(ResponseModel):
    id: UUID
    knowledge_base_id: UUID
    filename: str
    content_hash: str
    source_bytes: int
    chunk_count: int
    status: Literal["parsed", "indexing", "ready", "failed"]
    created_at: datetime


class DocumentPage(ResponseModel):
    items: list[DocumentResponse]
    next_cursor: UUID | None


class ChunkResponse(ResponseModel):
    id: int
    ordinal: int
    start_offset: int
    end_offset: int
    content: str


class ChunkPage(ResponseModel):
    items: list[ChunkResponse]
    next_cursor: int | None
