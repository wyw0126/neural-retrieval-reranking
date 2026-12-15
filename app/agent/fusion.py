"""Rank-based fusion across independent retrieval queries; scores are not comparable."""
from app.schemas import SearchResponse, SearchHitResponse

def fuse_results(runs: list[SearchResponse], top_k: int, rrf_k: int=60):
    if len(runs)==1:
        return list(runs[0].results[:top_k]), {}
    scores={}
    representatives={}
    for run in runs:
        seen=set()
        for position,hit in enumerate(sorted(run.results,key=lambda h:h.rank),1):
            pid=hit.passage_id
            if pid in seen:
                continue
            seen.add(pid)
            scores[pid]=scores.get(pid,0.0)+1.0/(rrf_k+position)
            previous=representatives.get(pid)
            if previous is None or position<previous[0]:
                representatives[pid]=(position,hit)
    ordered=sorted(scores,key=lambda pid:(-scores[pid],representatives[pid][0],pid))[:top_k]
    hits=[representatives[pid][1].model_copy(update={"rank":i})
          for i,pid in enumerate(ordered,1)]
    return hits,{pid:scores[pid] for pid in ordered}


def retain_evidence(runs, top_k, previous_context, grade, max_evidence, byte_budget,
                    *, max_protected=4):
    """Bounded, grader-guided retention, not a guarantee of aspect coverage.

    Keep exact previously visible text for protected passages. Reserve at least
    half of slots and half of context bytes for other candidates. All candidates
    still pass the ordinary ContextBuilder budget and duplicate checks.
    """
    from app.rag.context import render
    from dataclasses import replace
    limit=min(top_k,max_evidence)
    capacity=min(max_protected,limit//2)
    ranked,scores=fuse_results(runs,sum(len(r.results) for r in runs))
    by_id={h.passage_id:h for h in ranked}
    relevant=set(grade.relevant_evidence_ids)
    protected=[]
    visible=[]
    # Prefer earlier evidence in the previous context, not the LLM's ID order.
    for e in previous_context.evidence:
        if len(protected)>=capacity:
            break
        if e.evidence_id not in relevant or e.passage_id not in by_id:
            continue
        item=replace(e,evidence_id=len(visible)+1)
        if len(render([*visible,item]).encode("utf-8"))>byte_budget//2:
            continue
        visible.append(item)
        protected.append(by_id[e.passage_id].model_copy(update={"text":e.text}))
    ids={h.passage_id for h in protected}
    selected=protected+[h for h in ranked if h.passage_id not in ids][:top_k-len(protected)]
    return ([h.model_copy(update={"rank":i}) for i,h in enumerate(selected,1)],
            {h.passage_id:scores[h.passage_id] for h in selected if h.passage_id in scores},
            [h.passage_id for h in protected])
