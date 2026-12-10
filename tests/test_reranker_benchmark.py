from pathlib import Path
import pytest
from scripts.evaluation.benchmark_rerankers import commands,MODELS
from scripts.evaluation.summarize_rerankers import interval


def test_plan():
    cmds=list(commands(list(MODELS),Path("out"),"cuda:0",64,256,5,"dev.small",Path("cache"),Path("queries"),Path("qrels")))
    assert len(cmds)==4
    assert all("--build-candidate-cache" not in c and c[c.index("--candidate-cache")+1]=="cache" for c in cmds)
    assert len({c[c.index("--output")+1] for c in cmds})==4


def test_constant_delta():
    result=interval([.2]*10,100)
    assert result["ci95"]==[.2,.2]


def test_reproducible():
    assert interval([0,1,-1],100)==interval([0,1,-1],100)


def test_empty():
    with pytest.raises(ValueError):
        interval([])
