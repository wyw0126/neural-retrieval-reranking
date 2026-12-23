"""Only manage the business schema (never LangGraph tables)."""
import asyncio

from alembic import context
from sqlalchemy.ext.asyncio import create_async_engine
from sqlalchemy.pool import NullPool

from app.config import load_settings
from app.conversation.database import database_url
from app.conversation.models import Base

url = database_url(load_settings())


def include_object(obj, name, type_, reflected, compare_to):
    if type_ == "table":
        return name in Base.metadata.tables
    if type_ in ("index", "unique_constraint", "foreign_key_constraint"):
        return obj.table.name in Base.metadata.tables
    return True


def configure(**kwargs):
    context.configure(target_metadata=Base.metadata, include_object=include_object,
                      version_table="conversation_alembic_version", **kwargs)
    with context.begin_transaction():
        context.run_migrations()


def offline():
    configure(url=url, literal_binds=True, dialect_opts={"paramstyle": "named"})


async def online():
    engine = create_async_engine(url, poolclass=NullPool, hide_parameters=True)
    try:
        async with engine.connect() as conn:
            await conn.run_sync(lambda sync: configure(connection=sync))
    finally:
        await engine.dispose()


if context.is_offline_mode():
    offline()
else:
    asyncio.run(online())
