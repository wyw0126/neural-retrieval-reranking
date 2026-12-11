import pytest
from pathlib import Path
from scripts.evaluation.freeze_retrieval_split import select,normalize,qrels
from scripts.evaluation.plan_embedding_benchmark import commands


def test_overlap():
    assert select({1:"one",2:" TWO ",3:"three",4:"THREE",5:"five"},{i:{8:1} for i in range(1,6)},[{1:"other",99:"two"}],None,42)==[3,5]


def test_empty():
    with pytest.raises(ValueError):
        select({1:"one"},{1:{2:1}},[{1:"one"}],None,42)


def test_label_conflict(tmp_path):
    p=tmp_path/"qrels"
    p.write_text("1 0 2 1\n1 0 2 0\n")
    with pytest.raises(ValueError):
        qrels(p)


def test_plan():
    cs=list(commands(Path("q"),Path("r"),Path("out"),"cuda:0"))
    assert len(cs)==5
    assert len({c[c.index("--index")+1] for c in cs})==5
    assert all("--candidate-cache" not in c for c in cs)
    assert "--query-prefix" in cs[-1]


def test_frozen_split_plan():
    cs=list(commands(Path("q"),Path("r"),Path("out"),"cpu",Path("manifest.json")))
    assert all(c[c.index("--split-manifest")+1]=="manifest.json" for c in cs)
