"""Knowledge base metadata and parsed text; leave legacy/checkpoint data untouched."""
from alembic import op
import sqlalchemy as sa

revision = "0002_knowledge"
down_revision = "0001_conversations"
branch_labels = None
depends_on = None


def upgrade():
    op.create_table("knowledge_bases",
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column("user_id", sa.Uuid(), sa.ForeignKey("users.id", ondelete="RESTRICT"), nullable=False),
        sa.Column("name", sa.String(200), nullable=False),
        sa.Column("description", sa.Text(), nullable=False),
        sa.Column("content_version", sa.BigInteger(), server_default=sa.text("0"), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.CheckConstraint("content_version >= 0", name="ck_kb_content_version"))
    op.create_index("ix_knowledge_bases_owner_id", "knowledge_bases", ["user_id", "id"])
    op.create_table("knowledge_documents",
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column("knowledge_base_id", sa.Uuid(), sa.ForeignKey("knowledge_bases.id", ondelete="CASCADE"), nullable=False),
        sa.Column("filename", sa.String(200), nullable=False),
        sa.Column("source_text", sa.Text(), nullable=False),
        sa.Column("content_hash", sa.String(64), nullable=False),
        sa.Column("source_bytes", sa.Integer(), nullable=False),
        sa.Column("chunk_count", sa.Integer(), nullable=False),
        sa.Column("status", sa.String(16), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.UniqueConstraint("knowledge_base_id", "content_hash", name="uq_knowledge_document_hash"),
        sa.CheckConstraint("source_bytes > 0 AND source_bytes <= 1048576", name="ck_kdoc_bytes"),
        sa.CheckConstraint("chunk_count > 0 AND chunk_count <= 4096", name="ck_kdoc_chunks"),
        sa.CheckConstraint("status IN ('parsed', 'indexing', 'ready', 'failed')", name="ck_kdoc_status"))
    op.create_index("ix_knowledge_documents_base_id", "knowledge_documents", ["knowledge_base_id", "id"])
    op.create_table("knowledge_chunks",
        sa.Column("id", sa.BigInteger(), sa.Identity(), primary_key=True),
        sa.Column("document_id", sa.Uuid(), sa.ForeignKey("knowledge_documents.id", ondelete="CASCADE"), nullable=False),
        sa.Column("ordinal", sa.Integer(), nullable=False),
        sa.Column("start_offset", sa.Integer(), nullable=False),
        sa.Column("end_offset", sa.Integer(), nullable=False),
        sa.Column("content", sa.Text(), nullable=False),
        sa.UniqueConstraint("document_id", "ordinal", name="uq_knowledge_chunk_ordinal"),
        sa.CheckConstraint("ordinal >= 0 AND start_offset >= 0 AND end_offset > start_offset", name="ck_kchunk_offsets"))


def downgrade():
    op.drop_table("knowledge_chunks")
    op.drop_table("knowledge_documents")
    op.drop_table("knowledge_bases")
