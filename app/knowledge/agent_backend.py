"""Private turn-bound retrieval adapter. No credentials or clients enter graph state."""
from app.schemas import SearchRequest, SearchResponse, SearchHitResponse
from app.knowledge.api import scoped_search
from app.knowledge.provenance import cited_sources


class ScopedKnowledgeBackend:
    def __init__(self, request, owner, scope):
        self.request = request
        self.owner = owner
        self.scope = scope
        self._sources = {}

    async def async_search(self, query, *, retrieve_top_k, rerank_top_k, use_reranker):
        body = SearchRequest(query=query, retrieve_top_k=retrieve_top_k,
                             rerank_top_k=rerank_top_k, use_reranker=use_reranker)
        result = await scoped_search(self.scope.base_id, body, self.request, self.owner,
                                     expected_version=self.scope.version)
        if (result.knowledge_base_id != self.scope.base_id
                or result.content_version != self.scope.version):
            raise RuntimeError("Private retrieval scope mismatch")
        for hit in result.results:
            previous = self._sources.get(hit.passage_id)
            if previous is not None and (previous.document_id, previous.start_offset,
                    previous.end_offset, previous.text) != (hit.document_id, hit.start_offset,
                    hit.end_offset, hit.text):
                raise RuntimeError("Private chunk identity changed")
            self._sources[hit.passage_id] = hit
        return SearchResponse(query=body.query, use_reranker=use_reranker,
            requested_retrieve_top_k=retrieve_top_k, requested_result_top_k=rerank_top_k,
            candidate_count=result.candidate_count, timings_ms=result.timings_ms,
            results=[SearchHitResponse.model_validate(hit.model_dump(
                include=set(SearchHitResponse.model_fields))) for hit in result.results])

    def attach_provenance(self, result):
        return {**result, "cited_evidence": cited_sources(
            result.get("cited_evidence", []), self._sources, self.scope.base_id,
            self.scope.version)}
