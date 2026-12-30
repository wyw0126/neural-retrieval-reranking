"""Durable latest indexing job, foreign-key scoped to its document."""
from alembic import op
import sqlalchemy as sa

revision = "0005_knowledge_jobs"
down_revision = "0004_session_knowledge"
branch_labels = None
depends_on = None


def upgrade():
    op.create_table("knowledge_index_jobs",
        sa.Column("document_id", sa.Uuid(), sa.ForeignKey("knowledge_documents.id", ondelete="CASCADE"), primary_key=True),
        sa.Column("status", sa.String(16), nullable=False),
        sa.Column("fingerprint", sa.String(128), nullable=False),
        sa.Column("attempts", sa.Integer(), nullable=False),
        sa.Column("max_attempts", sa.Integer(), nullable=False),
        sa.Column("available_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("lease_token", sa.Uuid(), nullable=True),
        sa.Column("lease_until", sa.DateTime(timezone=True), nullable=True),
        sa.Column("error_code", sa.String(64), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.CheckConstraint("status IN ('queued', 'running', 'succeeded', 'failed')", name="ck_kjob_status"),
        sa.CheckConstraint("attempts >= 0 AND attempts <= max_attempts AND max_attempts >= 1", name="ck_kjob_attempts"),
        sa.CheckConstraint("(status = 'running' AND lease_token IS NOT NULL AND lease_until IS NOT NULL) OR "
                           "(status <> 'running' AND lease_token IS NULL AND lease_until IS NULL)", name="ck_kjob_lease"))
    op.create_index("ix_kjob_available", "knowledge_index_jobs", ["status", "available_at", "document_id"])
    op.create_index("ix_kjob_lease", "knowledge_index_jobs", ["status", "lease_until"])


def downgrade():
    connection = op.get_bind()
    if connection.execute(sa.text(
        "SELECT 1 FROM knowledge_index_jobs WHERE status IN ('queued', 'running') LIMIT 1"
    )).first() is not None:
        raise RuntimeError("Cannot drop pending indexing jobs")
    op.drop_table("knowledge_index_jobs")
