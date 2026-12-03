import sys
from pathlib import Path

import numpy as np
import pytest
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from agreprf import agrerank as A  # noqa: E402


# ---------------------------------------------------------------------------------------------------------------
# Oracle: verbatim port of the released enhanced_reranker (agre_rank_with_baselines.py), CE injected as a function
# ---------------------------------------------------------------------------------------------------------------
def _repo_pct(s):
    if len(s) < 2:
        return np.zeros_like(s, dtype=float)
    return stats.rankdata(s, method="average") / len(s)


def _repo_std(s):
    if len(s) < 2:
        return np.zeros_like(s, dtype=float)
    m, sd = np.mean(s), np.std(s)
    if sd == 0:
        return np.zeros_like(s)
    return np.clip((s - m) / sd, -3, 3)


def _repo_l2n(V, eps=1e-12):
    if V.ndim == 1:
        return V / max(np.linalg.norm(V), eps)
    return V / np.maximum(np.linalg.norm(V, axis=1, keepdims=True), eps)


def repo_enhanced_reranker(q_vec_flat, doc_vecs, sparse_scores_raw, ce_fn, cross_encoder_k):
    q_vec_2d = q_vec_flat.reshape(1, -1)
    dense_scores_raw = (q_vec_2d @ doc_vecs.T)[0]
    dense_scores = _repo_pct(dense_scores_raw)
    sparse_scores = _repo_pct(sparse_scores_raw)
    dense_ranks = np.argsort(np.argsort(dense_scores_raw)[::-1])
    sparse_ranks = np.argsort(np.argsort(sparse_scores_raw)[::-1])
    rrf_scores = np.array([1.0 / (60.0 + dense_ranks[i] + 1) + 1.0 / (60.0 + sparse_ranks[i] + 1)
                           for i in range(len(doc_vecs))])
    agreement_boost = ((dense_scores > 0.8) & (sparse_scores > 0.8)).astype(float) * 0.5
    initial_scores = _repo_std(rrf_scores + agreement_boost)
    initial_ranking = np.argsort(initial_scores)[::-1]
    top = doc_vecs[initial_ranking[:15]]
    exp_q = _repo_l2n((0.65 * q_vec_flat + 0.35 * np.mean(top, axis=0)).reshape(1, -1))[0]
    expanded = _repo_pct((exp_q.reshape(1, -1) @ doc_vecs.T)[0])
    orig_alignment = np.maximum((q_vec_2d @ doc_vecs.T)[0], 0.0)
    all_scores = expanded * (0.5 + 0.5 * orig_alignment)
    ce_pool_k = min(cross_encoder_k * 2, len(doc_vecs))
    ce_idx = np.argsort(all_scores)[-ce_pool_k:]
    raw = ce_fn(ce_idx)
    ce_min, ce_max = raw.min(), raw.max()
    t_min, t_max = all_scores.min(), all_scores.max()
    denom = (ce_max - ce_min) if (ce_max - ce_min) > 1e-9 else 1.0
    calib = (raw - ce_min) / denom * (t_max - t_min) + t_min
    for i, idx in enumerate(ce_idx):
        all_scores[idx] = 0.5 * calib[i] + 0.5 * all_scores[idx]
    return all_scores


def _pool(n=300, dim=16, seed=0):
    rng = np.random.default_rng(seed)
    q = A.l2n(rng.normal(size=dim))
    docs = A.l2n(rng.normal(size=(n, dim)) + 0.6 * q)
    sparse = rng.gamma(2.0, 3.0, size=n) + 5 * (docs @ q)          # correlated with dense
    ce_logits = rng.normal(size=n) * 3
    return q, docs, sparse, ce_logits


# ---------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_code_variant_matches_released_code(seed):
    q, docs, sparse, logits = _pool(seed=seed)
    ce = lambda idx: logits[idx]  # noqa: E731
    expect = repo_enhanced_reranker(q, docs, sparse, ce, cross_encoder_k=100)
    out = A.agrerank(sparse, q, docs, variant="code", p=A.Params(rerank_depth=200), ce=ce)
    np.testing.assert_allclose(out.final, expect, rtol=0, atol=1e-12)


def test_percentiles():
    s = np.array([3.0, 1.0, 2.0, 2.0])
    np.testing.assert_allclose(A.percentile_paper(s), [1.0, 0.0, 0.5, 0.5])
    np.testing.assert_allclose(A.percentile_code(s), [1.0, 0.25, 0.625, 0.625])
    assert A.percentile_paper(np.array([5.0])).tolist() == [0.0]


def test_rrf_matches_definition():
    a, b = np.array([3.0, 2.0, 1.0]), np.array([1.0, 3.0, 2.0])
    np.testing.assert_allclose(A.rrf([a, b], 60), [1/61 + 1/63, 1/62 + 1/61, 1/63 + 1/62])


def test_seeds_paper_consensus_cap_and_weights():
    n = 100
    phi_s = np.linspace(0, 1, n)
    phi_d = np.linspace(0, 1, n)
    out = A.seeds_paper(phi_s, phi_d, np.zeros(n), A.Params(tau=0.8, max_seeds=15, min_seeds=5))
    assert not out.fallback
    assert out.n_consensus == int(((phi_s > 0.8) & (phi_d > 0.8)).sum())
    assert len(out.idx) == 15 and set(out.idx) <= set(range(81, 100))
    assert out.idx[0] == 99                                   # largest w_d first
    np.testing.assert_allclose(out.weights, phi_s[out.idx] * phi_d[out.idx])


def test_seeds_paper_fallback_uses_rrf_top10():
    n = 50
    phi_s = np.linspace(0, 1, n)
    phi_d = phi_s[::-1].copy()                                # anti-correlated -> no consensus
    rrf_scores = np.arange(n, dtype=float)
    out = A.seeds_paper(phi_s, phi_d, rrf_scores, A.Params())
    assert out.fallback and out.n_consensus == 0
    assert out.idx.tolist() == list(range(49, 39, -1))


def test_gate_bounds():
    q, docs, _, _ = _pool()
    g = A.gate(q, docs, 0.5)
    assert g.min() >= 0.5 - 1e-12 and g.max() <= 1.0 + 1e-12


def test_expand_query_alpha_one_is_identity():
    q, docs, sparse, _ = _pool()
    sd = A.Seeds(np.arange(5), np.ones(5), 5, False)
    np.testing.assert_allclose(A.expand_query(q, docs, sd, 1.0), q, atol=1e-12)


def test_paper_ce_fusion_reranked_above_rest_and_eq6():
    q, docs, sparse, logits = _pool()
    p = A.Params(rerank_depth=50)
    out = A.agrerank(sparse, q, docs, variant="paper", p=p, ce=lambda idx: logits[idx])
    rest = np.setdiff1d(np.arange(len(sparse)), out.ce_idx)
    assert out.final[out.ce_idx].min() > out.final[rest].max()
    phi3 = A.percentile_paper(out.stage3)
    i = out.ce_idx[0]
    assert out.final[i] == pytest.approx(0.5 * A.sigmoid(logits[i]) + 0.5 * phi3[i])


def test_ce_on_top_pure_and_blend():
    s = np.array([5.0, 4.0, 3.0, 2.0, 1.0])
    logits = np.array([0.0, 3.0, -1.0, 9.0, 9.0])
    f = A.ce_on_top(s, 3, lambda idx: logits[idx])
    assert np.argsort(-f)[:3].tolist() == [1, 0, 2]           # CE order on the top-3
    assert f[[3, 4]].max() < f[[0, 1, 2]].min()
    fb = A.ce_on_top(s, 3, lambda idx: logits[idx], blend_gamma=0.5)
    assert fb[[3, 4]].max() < fb[[0, 1, 2]].min()


# ---------------------------------------------------------------------------------------------------------------
# Full-corpus variant on a synthetic corpus with brute-force "ANN"
# ---------------------------------------------------------------------------------------------------------------
def _corpus(n=2000, dim=16, seed=5):
    rng = np.random.default_rng(seed)
    q = A.l2n(rng.normal(size=dim))
    vecs = A.l2n(rng.normal(size=(n, dim)) + 0.3 * q)
    ids = [f"d{i}" for i in range(n)]
    lex = rng.gamma(2.0, 0.5, size=n) + 20 * (vecs @ q)        # strongly agrees with dense -> consensus
    return q, vecs, ids, lex


def test_full_variant_end_to_end():
    q, vecs, ids, lex = _corpus()
    pos = {d: i for i, d in enumerate(ids)}
    k = 200
    top_b = np.argsort(-lex)[:k]
    top_d = np.argsort(-(vecs @ q))[:k]
    bm25_hits = {ids[i]: float(lex[i]) for i in top_b}
    dense_hits = {ids[i]: float(vecs[i] @ q) for i in top_d}
    get_vecs = lambda dids: vecs[[pos[d] for d in dids]]  # noqa: E731

    def ann(v, kk):
        s = vecs @ v
        o = np.argsort(-s)[:kk]
        return [ids[i] for i in o], s[o]

    out = A.agrerank_full(bm25_hits, dense_hits, q, get_vecs, ann, A.Params(rerank_depth=50), k=k,
                          ce=lambda dids: np.zeros(len(dids)))
    assert len(out.docids) == k and len(out.final) == k
    assert 1 <= len(out.seeds) <= 15
    assert not out.fallback and out.n_consensus >= 5
    assert all(d in bm25_hits and d in dense_hits for d in out.seeds)          # consensus seeds
    # stage 3 = cos(v_q', v_d) * G(d) over the re-query list (Eq. 4-5)
    v = get_vecs(out.docids)
    w = np.array([A.percentile_paper(np.array(list(bm25_hits.values())))[list(bm25_hits).index(d)] *
                  A.percentile_paper(np.array(list(dense_hits.values())))[list(dense_hits).index(d)]
                  for d in out.seeds])
    vq2 = A.expand_query(q, get_vecs(out.seeds), A.Seeds(np.arange(len(out.seeds)), w, 0, False), 0.65)
    np.testing.assert_allclose(out.stage3, (v @ vq2) * A.gate(q, v, 0.5), atol=1e-10)
    assert np.isfinite(out.final).all()
    top50 = np.argsort(-out.final)[:50]
    assert set(top50) == set(np.argsort(-out.stage3, kind="stable")[:50])                  # CE re-ranks the top-M only


def test_use_weights_false_gives_uniform_centroid():
    rng = np.random.default_rng(3)
    n, d = 300, 16
    dv = A.l2n(rng.normal(size=(n, d)))
    qv = A.l2n(rng.normal(size=d))
    dense = dv @ qv
    sparse = dense + 0.3 * rng.normal(size=n)
    w = A.agrerank(sparse, qv, dv, variant="paper")
    u = A.agrerank(sparse, qv, dv, variant="paper", use_weights=False)
    assert not w.seeds.fallback
    np.testing.assert_array_equal(w.seeds.idx, u.seeds.idx)
    assert np.allclose(u.seeds.weights, 1.0)
    exp = A.l2n(0.65 * qv + 0.35 * dv[u.seeds.idx].mean(axis=0))
    np.testing.assert_allclose(u.expanded, exp, atol=1e-9)
