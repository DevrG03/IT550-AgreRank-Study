import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from agreprf import densesearch as D  # noqa: E402


@pytest.mark.parametrize("chunk", [7, 100, 10_000])
def test_topk_ip_matches_numpy(chunk):
    rng = np.random.default_rng(0)
    corpus = rng.normal(size=(1234, 32)).astype(np.float32)
    q = rng.normal(size=(5, 32)).astype(np.float32)
    idx, sc = D.topk_ip(q, corpus, k=50, chunk=chunk, device="cpu")
    full = q @ corpus.T
    for r in range(5):
        exp = np.argsort(-full[r], kind="stable")[:50]
        assert idx[r].tolist() == exp.tolist()
        np.testing.assert_allclose(sc[r], full[r, exp], rtol=1e-5, atol=1e-5)


def test_topk_ip_ties_lower_index_first():
    corpus = np.ones((10, 4), dtype=np.float32)
    idx, _ = D.topk_ip(np.ones((1, 4), dtype=np.float32), corpus, k=4, chunk=3, device="cpu")
    assert idx[0].tolist() == [0, 1, 2, 3]


def test_topk_ip_memmap(tmp_path):
    rng = np.random.default_rng(1)
    arr = rng.normal(size=(300, 8)).astype(np.float32)
    mm = np.memmap(tmp_path / "x.f32", dtype=np.float32, mode="w+", shape=arr.shape)
    mm[:] = arr
    mm.flush()
    mm = np.memmap(tmp_path / "x.f32", dtype=np.float32, mode="r", shape=arr.shape)
    q = rng.normal(size=(2, 8)).astype(np.float32)
    idx, _ = D.topk_ip(q, mm, k=10, chunk=64, device="cpu")
    assert idx[0].tolist() == np.argsort(-(q @ arr.T)[0], kind="stable")[:10].tolist()


def test_faiss_flat_vectors_roundtrip(tmp_path):
    faiss = pytest.importorskip("faiss")
    rng = np.random.default_rng(2)
    x = rng.normal(size=(100, 16)).astype(np.float32)
    index = faiss.IndexFlatIP(16)
    index.add(x)
    faiss.write_index(index, str(tmp_path / "index"))
    xb = D.faiss_flat_vectors(str(tmp_path / "index"))
    np.testing.assert_array_equal(xb, x)


def test_bge_query_encoder_matches_pyserini():
    """Our encoder must equal Pyserini's AutoQueryEncoder used by 2CR (skipped if the model is not cached)."""
    pytest.importorskip("pyserini")
    from huggingface_hub import try_to_load_from_cache
    if try_to_load_from_cache(D.BGE_MODEL, "config.json") is None:
        pytest.skip("BGE not cached")
    from pyserini.encode import AutoQueryEncoder
    qs = ["what is the daily life of thai people", "axon terminals or synaptic knob definition"]
    ours = D.encode_queries_bge(qs, device="cpu")
    ref = AutoQueryEncoder(D.BGE_MODEL, device="cpu", pooling="cls", l2_norm=True, prefix=D.BGE_PREFIX)
    theirs = np.vstack([np.asarray(ref.encode(q)).reshape(-1) for q in qs])
    np.testing.assert_allclose(ours, theirs, atol=1e-5)
