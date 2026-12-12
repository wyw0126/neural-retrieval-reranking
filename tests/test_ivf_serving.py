import pytest
from app.config import Settings

def test_ivf_cpu_only():
    with pytest.raises(ValueError,match="CPU FAISS"):
        Settings(_env_file=None,faiss_index_type="ivf_flat",faiss_device="gpu")

def test_default_flat():
    assert Settings(_env_file=None).faiss_index_type=="flat"

def test_ivf_external_ids(monkeypatch,tmp_path):
    import faiss
    import numpy as np
    from app.retrieval import dense
    class FakeEncoder:
        max_seq_length=256
        def __init__(self,*a,**k): pass
        def eval(self): return self
        def get_sentence_embedding_dimension(self): return 2
        def encode(self,queries,**kwargs): return np.tile(np.array([[1,0]],dtype="float32"),(len(queries),1))
    x=np.tile(np.array([[1,0],[0,1],[-1,0]],dtype="float32"),(40,1))
    idx=faiss.IndexIVFFlat(faiss.IndexFlatIP(2),2,2,faiss.METRIC_INNER_PRODUCT)
    idx.train(x)
    idx.add_with_ids(x,np.arange(len(x),dtype="int64")+1000)
    idx.nprobe=2
    monkeypatch.setattr(dense,"load_ivf",lambda s:("fake",{"embedding_dim":2,"document_count":len(x)},idx))
    monkeypatch.setattr(dense,"SentenceTransformer",FakeEncoder)
    r=dense.DenseRetriever(Settings(_env_file=None,faiss_index_type="ivf_flat",embedding_dim=2,model_device="cpu",faiss_device="cpu"))
    hits=r.retrieve("first",3)
    assert len(hits)==3 and all(h.passage_id>=1000 and h.retrieval_score==1 for h in hits)
