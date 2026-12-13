"""Opt-in CPU IVF loader; preserve exact-index path and external passage IDs."""
import json
from pathlib import Path

from scripts.evaluation.freeze_retrieval_split import digest


def load_ivf(settings):
    import faiss
    from scripts.indexing.encode_corpus import model_identity
    path=settings.faiss_index
    if settings.faiss_device!="cpu":
        raise ValueError("IVF-Flat currently supports CPU FAISS only")
    m=json.loads((path.parent/"manifest.json").read_text(encoding="utf-8"))
    source=m["source_metadata"]
    model_hash=model_identity(settings.model_biencoder.resolve())
    if (m["index_type"]!="IndexIVFFlat" or m["metric"]!="inner_product"
        or source["index_type"]!="IndexIDMap2(IndexFlatIP)"
        or source["normalize_embeddings"] is not True
        or source["embedding_model_hash"]!=model_hash
        or source["embedding_dim"]!=m["embedding_dim"] or source["document_count"]!=m["document_count"]
        or m["embedding_dim"]!=settings.embedding_dim):
        raise ValueError("IVF model/index metadata mismatch")
    # Check the historical encoding manifest and canonical corpus separately.
    # Old encoding manifests bind corpus stat, not corpus content.
    ep=Path(source["embedding_manifest_path"])
    if digest(ep)!=source["embedding_manifest_sha256"]:
        raise ValueError("Embedding manifest mismatch")
    em=json.loads(ep.read_text(encoding="utf-8"))
    ident=em["identity"]
    stat=settings.collection_path.stat()
    if (not em["complete"] or ident["max_docs"] is not None
        or ident["model_hash"]!=model_hash or ident["normalize_embeddings"] is not True
        or em["embedding_dim"]!=m["embedding_dim"] or em["processed_docs"]!=m["document_count"]
        or ident["corpus_bytes"]!=stat.st_size or ident["corpus_mtime_ns"]!=stat.st_mtime_ns
        or digest(settings.collection_path)!=settings.collection_sha256):
        raise ValueError("IVF corpus/embedding provenance mismatch")
    if digest(path)!=m["index_sha256"]:
        raise ValueError("IVF index hash mismatch")
    index=faiss.read_index(str(path))
    if (not isinstance(index,faiss.IndexIVFFlat) or index.metric_type!=faiss.METRIC_INNER_PRODUCT
        or not index.is_trained or index.ntotal!=m["document_count"]
        or index.d!=m["embedding_dim"] or index.nlist!=m["nlist"]
        or not 1<=settings.faiss_nprobe<=index.nlist):
        raise ValueError("Invalid IVF index or nprobe")
    index.nprobe=settings.faiss_nprobe
    index.parallel_mode=settings.faiss_parallel_mode
    return model_hash,m,index
