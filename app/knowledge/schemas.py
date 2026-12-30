"""Private knowledge resource response contracts (never return source text implicitly)."""
from datetime import datetime, timezone
from typing import Annotated, Literal
from uuid import UUID

from pydantic import AfterValidator, Field, StringConstraints

from app.schemas import RequestModel, ResponseModel, SearchHitResponse


Name = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=200)]
Description = Annotated[str, StringConstraints(max_length=2000)]


def as_utc(value: datetime) -> datetime:
    # Knowledge timestamps are written in UTC. SQLite drops timezone metadata
    # on read-back; PostgreSQL may return an aware value in another timezone.
    if value.tzinfo is None or value.utcoffset() is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


UtcDateTime = Annotated[datetime, AfterValidator(as_utc)]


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
    created_at: UtcDateTime
    updated_at: UtcDateTime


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
    created_at: UtcDateTime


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


class KnowledgeHit(SearchHitResponse):
    document_id: UUID
    filename: str
    start_offset: int
    end_offset: int


class KnowledgeSearchResponse(ResponseModel):
    knowledge_base_id: UUID
    content_version: int
    candidate_count: int
    results: list[KnowledgeHit]
    search_backend: Literal["exact", "faiss"] = "exact"
    cache_status: Literal["disabled", "hit", "miss", "bypass"] = "disabled"
    timings_ms: dict[str, float] = Field(default_factory=dict)


class IndexJobResponse(ResponseModel):
    document_id: UUID
    status: Literal["queued", "running", "succeeded", "failed"]
    attempts: int
    max_attempts: int
    error_code: str | None
    available_at: UtcDateTime
    created_at: UtcDateTime
    updated_at: UtcDateTime
