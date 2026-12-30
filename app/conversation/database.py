"""Process-scoped asynchronous PostgreSQL engine. Migrations are explicit."""
from contextlib import asynccontextmanager

from sqlalchemy import text
from sqlalchemy.engine import make_url
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine


def database_url(settings):
    try:
        url = make_url(settings.business_database_url.get_secret_value())
    except Exception:
        raise ValueError("Invalid BUSINESS_DATABASE_URL") from None
    if url.drivername not in ("postgresql", "postgresql+psycopg"):
        raise ValueError("BUSINESS_DATABASE_URL must use PostgreSQL with psycopg")
    return url.set(drivername="postgresql+psycopg")


@asynccontextmanager
async def open_database(settings):
    engine = create_async_engine(database_url(settings), pool_pre_ping=True,
                                 pool_size=settings.business_pool_size, max_overflow=0,
                                 pool_timeout=10, hide_parameters=True)
    try:
        async with engine.connect() as conn:
            # Fail on missing migrations, never create or change production tables here.
            revision = await conn.scalar(text("SELECT version_num FROM conversation_alembic_version"))
            valid_revisions = {"0003_knowledge_vectors"} if settings.knowledge_enabled else {"0001_conversations", "0002_knowledge", "0003_knowledge_vectors"}
            if revision not in valid_revisions:
                raise RuntimeError("Run conversation database migrations before startup")
            tables = ("users", "sessions", "messages")
            if settings.knowledge_enabled:
                tables += ("knowledge_bases", "knowledge_documents", "knowledge_chunks")
            for table in tables:
                await conn.execute(text(f"SELECT 1 FROM {table} LIMIT 0"))
        yield async_sessionmaker(engine, expire_on_commit=False)
    finally:
        await engine.dispose()
