"""Business tables, deliberately separate from LangGraph checkpoint tables."""
from datetime import datetime
from uuid import UUID, uuid4

from sqlalchemy import (BigInteger, Integer, JSON, LargeBinary, CheckConstraint, DateTime, ForeignKey, Identity,
                        Index, String, Text, UniqueConstraint, Uuid, func, text)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


class Base(DeclarativeBase):
    pass


class User(Base):
    __tablename__ = "users"
    id: Mapped[UUID] = mapped_column(Uuid, primary_key=True, default=uuid4)
    username: Mapped[str] = mapped_column(String(64), unique=True)
    password_hash: Mapped[str] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class Session(Base):
    __tablename__ = "sessions"
    id: Mapped[UUID] = mapped_column(Uuid, primary_key=True, default=uuid4)
    user_id: Mapped[UUID] = mapped_column(ForeignKey("users.id", ondelete="RESTRICT"))
    thread_id: Mapped[str] = mapped_column(String(64), unique=True)
    # Retain the scope ID after knowledge-base deletion: never fall back to public.
    # Ownership/existence are checked transactionally by the business service.
    knowledge_base_id: Mapped[UUID | None] = mapped_column(Uuid)
    title: Mapped[str] = mapped_column(String(200))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    deleted_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    __table_args__ = (Index("ix_sessions_owner_created", "user_id", "created_at", "id",
                            postgresql_where=text("deleted_at IS NULL")),)


class Message(Base):
    __tablename__ = "messages"
    id: Mapped[int] = mapped_column(BigInteger().with_variant(Integer(), "sqlite"), Identity(), primary_key=True)
    session_id: Mapped[UUID] = mapped_column(ForeignKey("sessions.id", ondelete="RESTRICT"))
    role: Mapped[str] = mapped_column(String(16))
    content: Mapped[str] = mapped_column(Text)
    request_id: Mapped[str] = mapped_column(String(64))
    status: Mapped[str] = mapped_column(String(16))
    details: Mapped[dict] = mapped_column("metadata", JSON().with_variant(JSONB(), "postgresql"), server_default=text("'{}'"))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    __table_args__ = (
        UniqueConstraint("session_id", "request_id", "role", name="uq_message_request_role"),
        CheckConstraint("role IN ('user', 'assistant')", name="ck_message_role"),
        CheckConstraint("status IN ('pending', 'completed', 'failed')", name="ck_message_status"),
        CheckConstraint("role = 'user' OR status = 'completed'", name="ck_assistant_completed"),
        Index("ix_messages_session_id", "session_id", "id"),
        Index("uq_messages_pending_session", "session_id", unique=True,
              postgresql_where=text("role = 'user' AND status = 'pending'"),
              sqlite_where=text("role = 'user' AND status = 'pending'")),
    )


class KnowledgeBase(Base):
    __tablename__ = "knowledge_bases"
    id: Mapped[UUID] = mapped_column(Uuid, primary_key=True, default=uuid4)
    user_id: Mapped[UUID] = mapped_column(ForeignKey("users.id", ondelete="RESTRICT"))
    name: Mapped[str] = mapped_column(String(200))
    description: Mapped[str] = mapped_column(Text, default="")
    content_version: Mapped[int] = mapped_column(BigInteger, server_default=text("0"))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    __table_args__ = (Index("ix_knowledge_bases_owner_id", "user_id", "id"),
                      CheckConstraint("content_version >= 0", name="ck_kb_content_version"))


class KnowledgeDocument(Base):
    __tablename__ = "knowledge_documents"
    id: Mapped[UUID] = mapped_column(Uuid, primary_key=True, default=uuid4)
    knowledge_base_id: Mapped[UUID] = mapped_column(ForeignKey("knowledge_bases.id", ondelete="CASCADE"))
    filename: Mapped[str] = mapped_column(String(200))
    source_text: Mapped[str] = mapped_column(Text)
    content_hash: Mapped[str] = mapped_column(String(64))
    source_bytes: Mapped[int] = mapped_column(Integer)
    chunk_count: Mapped[int] = mapped_column(Integer)
    indexed_model: Mapped[str | None] = mapped_column(String(128))
    status: Mapped[str] = mapped_column(String(16))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    __table_args__ = (
        UniqueConstraint("knowledge_base_id", "content_hash", name="uq_knowledge_document_hash"),
        Index("ix_knowledge_documents_base_id", "knowledge_base_id", "id"),
        CheckConstraint("source_bytes > 0 AND source_bytes <= 1048576", name="ck_kdoc_bytes"),
        CheckConstraint("chunk_count > 0 AND chunk_count <= 4096", name="ck_kdoc_chunks"),
        CheckConstraint("status IN ('parsed', 'indexing', 'ready', 'failed')", name="ck_kdoc_status"),
    )


class KnowledgeChunk(Base):
    __tablename__ = "knowledge_chunks"
    id: Mapped[int] = mapped_column(BigInteger().with_variant(Integer(), "sqlite"), Identity(), primary_key=True)
    document_id: Mapped[UUID] = mapped_column(ForeignKey("knowledge_documents.id", ondelete="CASCADE"))
    ordinal: Mapped[int] = mapped_column(Integer)
    start_offset: Mapped[int] = mapped_column(Integer)
    end_offset: Mapped[int] = mapped_column(Integer)
    content: Mapped[str] = mapped_column(Text)
    embedding: Mapped[bytes | None] = mapped_column(LargeBinary)
    __table_args__ = (
        UniqueConstraint("document_id", "ordinal", name="uq_knowledge_chunk_ordinal"),
        CheckConstraint("ordinal >= 0 AND start_offset >= 0 AND end_offset > start_offset",
                        name="ck_kchunk_offsets"),
    )


class KnowledgeIndexJob(Base):
    """One durable, restartable indexing job per document (latest execution)."""
    __tablename__ = "knowledge_index_jobs"
    document_id: Mapped[UUID] = mapped_column(
        ForeignKey("knowledge_documents.id", ondelete="CASCADE"), primary_key=True)
    status: Mapped[str] = mapped_column(String(16))
    fingerprint: Mapped[str] = mapped_column(String(128))
    attempts: Mapped[int] = mapped_column(Integer)
    max_attempts: Mapped[int] = mapped_column(Integer)
    available_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    lease_token: Mapped[UUID | None] = mapped_column(Uuid)
    lease_until: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    error_code: Mapped[str | None] = mapped_column(String(64))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    __table_args__ = (
        CheckConstraint("status IN ('queued', 'running', 'succeeded', 'failed')", name="ck_kjob_status"),
        CheckConstraint("attempts >= 0 AND attempts <= max_attempts AND max_attempts >= 1",
                        name="ck_kjob_attempts"),
        CheckConstraint("(status = 'running' AND lease_token IS NOT NULL AND lease_until IS NOT NULL) OR "
                        "(status <> 'running' AND lease_token IS NULL AND lease_until IS NULL)",
                        name="ck_kjob_lease"),
        Index("ix_kjob_available", "status", "available_at", "document_id"),
        Index("ix_kjob_lease", "status", "lease_until"),
    )
