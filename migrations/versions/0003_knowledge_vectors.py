"""Persist private embeddings separately from the public corpus."""
from alembic import op
import sqlalchemy as sa

revision = "0003_knowledge_vectors"
down_revision = "0002_knowledge"
branch_labels = None
depends_on = None


def upgrade():
    op.add_column("knowledge_documents", sa.Column("indexed_model", sa.String(128), nullable=True))
    op.add_column("knowledge_chunks", sa.Column("embedding", sa.LargeBinary(), nullable=True))


def downgrade():
    # A downgraded database must not claim documents still have vectors.
    op.execute("UPDATE knowledge_documents SET status = 'parsed' WHERE status = 'ready'")
    op.drop_column("knowledge_chunks", "embedding")
    op.drop_column("knowledge_documents", "indexed_model")
