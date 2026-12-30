"""Immutable session scope; existing sessions remain public."""
from alembic import op
import sqlalchemy as sa

revision = "0004_session_knowledge"
down_revision = "0003_knowledge_vectors"
branch_labels = None
depends_on = None


def upgrade():
    # Deliberately no ON DELETE SET NULL: deleted KB sessions must never become public.
    op.add_column("sessions", sa.Column("knowledge_base_id", sa.Uuid(), nullable=True))


def downgrade():
    # Do not let private conversations silently turn into public ones.
    connection = op.get_bind()
    if connection.execute(sa.text(
        "SELECT 1 FROM sessions WHERE knowledge_base_id IS NOT NULL LIMIT 1"
    )).first() is not None:
        raise RuntimeError("Cannot downgrade while private session bindings exist")
    op.drop_column("sessions", "knowledge_base_id")
