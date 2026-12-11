import pytest
from scripts.evaluation.benchmark_ivf import overlap
from scripts.indexing.build_ivf_index import build

def test_overlap():
    assert overlap([1,2,3],[2,3,4],3)==pytest.approx(2/3)

def test_ivf_full_probe():
    faiss=pytest.importorskip("faiss")
    import numpy as np
    rng=np.random.default_rng(42)
    x=rng.normal(size=(200,8)).astype("float32")
    faiss.normalize_L2(x)
    source=faiss.IndexIDMap2(faiss.IndexFlatIP(8))
    source.add_with_ids(x,np.arange(200,dtype="int64")+1000)
    ivf,_=build(source,4,160,30,1,1)
    ivf.nprobe=4
    _,a=source.search(x[:5],10)
    _,b=ivf.search(x[:5],10)
    assert all(set(i)==set(j) for i,j in zip(a,b))
    assert ivf.ntotal==source.ntotal

def test_invalid_training_size():
    faiss=pytest.importorskip("faiss")
    import numpy as np
    source=faiss.IndexIDMap2(faiss.IndexFlatIP(2))
    source.add_with_ids(np.array([[1,0]],dtype="float32"),np.array([7],dtype="int64"))
    with pytest.raises(ValueError):
        build(source,2,1,1,1,1)
