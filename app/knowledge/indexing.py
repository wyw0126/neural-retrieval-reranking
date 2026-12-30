"""Shared synchronous encoding and atomic publication for both indexing modes."""
from sqlalchemy import delete, func, select
from sqlalchemy.orm import defer

from app.conversation.models import KnowledgeDocument, KnowledgeChunk
from app.conversation.service import now
from app.knowledge.vectors import checked_matrix, MAX_READY_CHUNKS


class IndexCapacityError(ValueError):
    pass


def encode_document(engine, source, dim):
    chunks, values = engine.encode_knowledge_document(source)
    vectors = checked_matrix(values, len(chunks), dim)
    if not chunks or len(chunks) > MAX_READY_CHUNKS:
        raise ValueError("Invalid document chunk count")
    if any(c.ordinal != i or not 0 <= c.start < c.end <= len(source)
           or c.text != source[c.start:c.end] for i, c in enumerate(chunks)):
        raise ValueError("Invalid document offsets")
    return [(c, vector.tobytes()) for c, vector in zip(chunks, vectors)]


async def publish_embeddings(db, base, doc, encoded, fingerprint):
    """Caller holds the knowledge-base row lock and has verified the job token."""
    other_count = await db.scalar(select(func.coalesce(func.sum(KnowledgeDocument.chunk_count), 0))
        .where(KnowledgeDocument.knowledge_base_id == base.id,
               KnowledgeDocument.status == "ready", KnowledgeDocument.id != doc.id))
    if other_count + len(encoded) > MAX_READY_CHUNKS:
        raise IndexCapacityError("Knowledge base indexed chunk quota exceeded")
    old = list((await db.scalars(select(KnowledgeChunk).options(
        defer(KnowledgeChunk.embedding, raiseload=True)).where(
        KnowledgeChunk.document_id == doc.id).order_by(KnowledgeChunk.ordinal))).all())
    if len(old) == len(encoded) and all(
            (r.start_offset, r.end_offset, r.content) == (c.start, c.end, c.text)
            for r, (c, _) in zip(old, encoded)):
        for r, (_, blob) in zip(old, encoded):
            r.embedding = blob
    else:
        await db.execute(delete(KnowledgeChunk).where(KnowledgeChunk.document_id == doc.id))
        db.add_all([KnowledgeChunk(document_id=doc.id, ordinal=c.ordinal,
                    start_offset=c.start, end_offset=c.end, content=c.text, embedding=blob)
                    for c, blob in encoded])
    doc.chunk_count = len(encoded)
    doc.indexed_model = fingerprint
    doc.status = "ready"
    base.content_version += 1
    base.updated_at = now()
