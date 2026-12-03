import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from agreprf import ceprf as P  # noqa: E402


def test_configs_parse_roundtrip():
    cs = P.configs()
    assert len(cs) == 3 * 9 + 3 and len(set(cs)) == len(cs)
    assert P.parse("ce|k5|a0.65") == ("ce", 5, 0.65)
    assert P.parse("agre|a0.8") == ("agre", None, 0.8)
    for c in cs:
        arm, k, a = P.parse(c)
        assert arm in P.ARMS and a in P.A_GRID and (k is None) == (arm == "agre")


def test_rocchio():
    q = np.array([1.0, 0, 0])
    s = np.array([[0, 1.0, 0], [0, 0, 1.0]])
    v = P.rocchio(q, s, [1, 1], 0.5)
    assert np.isclose(np.linalg.norm(v), 1)
    assert np.allclose(v, P.l2n(np.array([0.5, 0.25, 0.25])))
    v = P.rocchio(q, s, [3, 1], 0.5)                       # weighted centroid
    assert np.allclose(v, P.l2n(np.array([0.5, 0.375, 0.125])))
    assert np.allclose(P.rocchio(q, s, [0, 0], 0.5), P.rocchio(q, s, [1, 1], 0.5))   # zero weights → uniform
    assert np.allclose(P.rocchio(q, [], [], 0.5), q)
    assert np.allclose(P.rocchio(q, s, [1, 1], 1.0), q)


def test_seeds():
    d0 = ["a", "b", "c", "d", "e"]
    ce = ["c", "e", "a", "b", "d"]
    agree = [("b", 0.9), ("a", 0.8)]
    assert P.seeds("vprf", 2, d0, ce, agree, set()) == (["a", "b"], [1.0, 1.0])
    assert P.seeds("ce", 2, d0, ce, agree, set()) == (["c", "e"], [1.0, 1.0])
    assert P.seeds("agre", 2, d0, ce, agree, set()) == (["b", "a"], [0.9, 0.8])
    # ce_agree: CE order restricted to BM25-top docs, filled from CE order
    assert P.seeds("ce_agree", 3, d0, ce, agree, {"a", "d"})[0] == ["a", "d", "c"]
    assert P.seeds("ce_agree", 2, d0, ce, agree, {"e", "a", "b"})[0] == ["e", "a"]
    assert P.seeds("ce_agree", 2, d0, ce, agree, set())[0] == ["c", "e"]


def test_ce_order_stable():
    assert P.ce_order(["x", "y", "z"], [1.0, 2.0, 1.0]) == ["y", "x", "z"]


def test_union():
    assert P.union(["a", "b", "c"], ["c", "d", "a", "e"], 2) == ["a", "b", "c", "d"]
    assert P.union(["a", "b"], [], 2) == ["a", "b"]


def test_ndcg10():
    rel = {"a": 2, "b": 1, "x": -1}
    assert np.isclose(P.ndcg10(["a", "b"], rel), 1.0)
    assert P.ndcg10(["z"], rel) == 0.0
    assert P.ndcg10(["a"], {}) == 0.0
    v = P.ndcg10(["b", "a"], rel)
    assert 0 < v < 1
