import random
import json
import sys
import pytest
from scripts.evaluation.benchmark_ivf import overlap, sample_query_ids, main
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

def test_partial_sampling_preserves_historical_order():
    eligible=list(range(20))
    expected=random.Random(42).sample(eligible,8)
    evaluation,warmup=sample_query_ids(eligible,5,3,42)
    assert evaluation==expected[:5]
    assert warmup==expected[5:]
    assert not set(evaluation)&set(warmup)

def test_full_sampling_reuses_warmup_queries():
    eligible=list(range(6980))
    evaluation,warmup=sample_query_ids(eligible,6980,5,42)
    assert len(evaluation)==len(set(evaluation))==6980
    assert set(evaluation)==set(eligible)
    assert warmup==evaluation[:5]
    assert sample_query_ids(eligible,6980,5,42)==(evaluation,warmup)

@pytest.mark.parametrize("count",[3,10])
def test_zero_warmup(count):
    evaluation,warmup=sample_query_ids(list(range(10)),count,0,42)
    assert evaluation==random.Random(42).sample(list(range(10)),count)
    assert warmup==[]

@pytest.mark.parametrize("count,warmup",[(0,0),(11,0),(5,-1),(9,2),(10,11)])
def test_invalid_sampling(count,warmup):
    with pytest.raises(ValueError):
        sample_query_ids(list(range(10)),count,warmup,42)

def test_parallel_mode_dry_run(monkeypatch,capsys,tmp_path):
    monkeypatch.setattr(sys,"argv",["benchmark_ivf.py","--ivf",str(tmp_path),
        "--output",str(tmp_path/"report"),"--parallel-mode","1",
        "--progress-every","100","--threads","8"])
    main()
    plan=json.loads(capsys.readouterr().out)
    assert plan["parallel_mode"]==1
    assert plan["progress_every"]==100
    assert plan["threads"]==8
    assert not (tmp_path/"report").exists()

def test_parallel_mode_default(monkeypatch,capsys,tmp_path):
    monkeypatch.setattr(sys,"argv",["benchmark_ivf.py","--ivf",str(tmp_path),
        "--output",str(tmp_path/"report")])
    main()
    assert json.loads(capsys.readouterr().out)["parallel_mode"]==0

@pytest.mark.parametrize("flag,value",[("--parallel-mode","4"),("--progress-every","-1")])
def test_invalid_parallel_options(monkeypatch,tmp_path,flag,value):
    monkeypatch.setattr(sys,"argv",["benchmark_ivf.py","--ivf",str(tmp_path),
        "--output",str(tmp_path/"report"),flag,value])
    with pytest.raises(SystemExit) as exc:
        main()
    assert exc.value.code==2

def test_single_query_parallel_mode_preserves_candidates():
    faiss=pytest.importorskip("faiss")
    import numpy as np
    rng=np.random.default_rng(42)
    x=rng.normal(size=(200,8)).astype("float32")
    faiss.normalize_L2(x)
    source=faiss.IndexIDMap2(faiss.IndexFlatIP(8))
    source.add_with_ids(x,np.arange(200,dtype="int64")+1000)
    old_threads=faiss.omp_get_max_threads()
    try:
        ivf,_=build(source,4,160,30,1,1)
        ivf.nprobe=3
        faiss.omp_set_num_threads(2)
        ivf.parallel_mode=0
        _,a=ivf.search(x[:1],10)
        ivf.parallel_mode=1
        _,b=ivf.search(x[:1],10)
        assert set(a[0])==set(b[0])
    finally:
        faiss.omp_set_num_threads(old_threads)
