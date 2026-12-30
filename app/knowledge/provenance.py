"""Attach trusted retrieval provenance, not locations invented by the LLM."""


def cited_sources(evidence, sources, base_id, version):
    output = []
    for item in evidence:
        hit = sources.get(item["passage_id"])
        if hit is None or not item["text"] or item["text"] not in hit.text:
            raise RuntimeError("Citation is outside private retrieved evidence")
        # Chunk interval stays exact even for truncated evidence; do not claim
        # a unique excerpt offset if identical text occurs multiple times.
        output.append({**item, "knowledge_base_id": str(base_id),
                       "document_id": str(hit.document_id), "filename": hit.filename,
                       "chunk_start_offset": hit.start_offset, "chunk_end_offset": hit.end_offset,
                       "knowledge_content_version": version})
    return output
