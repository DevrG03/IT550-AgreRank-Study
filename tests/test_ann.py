import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from agreprf import ann  # noqa: E402

faiss = pytest.importorskip("faiss")


def _data(n=4000, d=32, nq=20, seed=0):
    rng = np.random.default_rng(seed)
    xb = rng.standard_normal((n, d)).astype(np.float32)
    xb /= np.linalg.norm(xb, axis=1, keepdims=True)
    q = xb[:nq] + 0.1 * rng.standard_normal((nq, d)).astype(np.float32)
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    return xb, q


def test_parse_spec():
    assert ann.parse_spec("hnsw32") == ("hnsw", {"M": 32})
    assert ann.parse_spec("ivfflat0") == ("ivfflat", {"nlist": 0})
    assert ann.parse_spec("ivfsq8256") == ("ivfsq8", {"nlist": 256})
    assert ann.parse_spec("ivfpq0x96") == ("ivfpq", {"nlist": 0, "m": 96})
    with pytest.raises(ValueError):
        ann.parse_spec("lsh")


def test_auto_nlist():
    assert ann.auto_nlist(8_841_823) == 16384
    assert ann.auto_nlist(5183) == 256
    assert ann.auto_nlist(10) == 16


@pytest.mark.parametrize("spec,param", [("hnsw16", 400), ("ivfflat0", 64), ("ivfsq80", 64), ("ivfpq0x8", 64)])
def test_build_and_search_close_to_exact(spec, param):
    xb, q = _data()
    exact = np.argsort(-(q @ xb.T), axis=1)[:, :10]
    idx = ann.build(spec, xb, n_sample=4000, chunk=1500)
    assert idx.ntotal == len(xb)
    ann.set_param(idx, param)
    I, S = ann.search(idx, q, 10)
    assert I.shape == (len(q), 10) and S.shape == (len(q), 10)
    rec = np.mean([len(set(a) & set(b)) / 10 for a, b in zip(I, exact)])
    assert rec > (0.5 if spec.startswith("ivfpq") else 0.9), rec
    assert ann.index_bytes(idx) > 0


def test_ivf_nprobe_all_lists_is_exact():
    xb, q = _data()
    idx = ann.build("ivfflat0", xb, n_sample=4000)
    ann.set_param(idx, 10_000)
    I, _ = ann.search(idx, q, 10)
    exact = np.argsort(-(q @ xb.T), axis=1)[:, :10]
    assert all(set(a) == set(b) for a, b in zip(I, exact))


def test_train_sample_blocks():
    xb = np.arange(100_000 * 4, dtype=np.float32).reshape(100_000, 4)
    s = ann.train_sample(xb, 20_000, block=5000)
    assert s.shape == (20_000, 4) and s.dtype == np.float32
    assert ann.train_sample(xb[:100], 1000).shape == (100, 4)


def test_drop_self():
    ids, sc = ann.drop_self(["q1", "a", "b"], [3.0, 2.0, 1.0], "q1")
    assert ids == ["a", "b"] and sc == [2.0, 1.0]


def test_agre_seeds_consensus_and_fallback():
    bm = [f"d{i}" for i in range(200)]
    de = [f"d{i}" for i in range(200)]
    s = ann.agre_seeds(bm, de)
    assert len(s) == 15 and s[0][0] == "d0" and s[0][1] == pytest.approx(1.0)
    # disjoint lists → RRF fallback of 10 docs with zero weight
    s2 = ann.agre_seeds(bm, [f"x{i}" for i in range(200)])
    assert len(s2) == 10 and all(w == 0.0 for _, w in s2)


def test_gate_and_blend():
    g = ann.gate([1.0, 1.0], [1.0, -0.5], beta=0.5)
    assert g.tolist() == [1.0, 0.5]
    p = ann.pct_paper([3.0, 1.0, 2.0])
    assert p.tolist() == [1.0, 0.0, 0.5]
    b = ann.paper_blend([0.0, 0.0], [2.0, 1.0])
    assert b[0] > b[1] and b[0] == pytest.approx(0.75)


def test_metrics():
    rel = {"a": 2, "b": 1, "c": 0}
    assert ann.ndcg10(["a", "b"], rel) == pytest.approx(1.0)
    assert ann.recall(["x", "a"], rel, 2) == pytest.approx(0.5)


def test_flat_reader_matches_index(tmp_path):
    xb, _ = _data(n=1000, d=16)
    ix = faiss.IndexFlatIP(16)
    ix.add(xb)
    p = tmp_path / "index"
    faiss.write_index(ix, str(p))
    r = ann.FlatReader.from_index(str(p))
    assert r.shape == (1000, 16)
    assert np.array_equal(r[0:1000], xb)
    assert np.array_equal(r[10:20], xb[10:20])
    assert np.array_equal(r[[5, 999, 0, 5]], xb[[5, 999, 0, 5]])
    assert np.array_equal(r[np.array([3])], xb[[3]])
    # works as the corpus of the exact search and of index building
    I, _ = ann.search(ann.build("ivfflat0", r, n_sample=1000, chunk=300), xb[:3], 1)
    assert I.shape == (3, 1)
