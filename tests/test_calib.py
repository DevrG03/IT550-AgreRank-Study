import numpy as np

from agreprf import calib as C


def q(first, rer, docs=None):
    docs = docs or [f"d{i}" for i in range(len(first))]
    return {"docs": docs, "first": list(first), "rer": {"r": list(rer)}}


def test_none_and_gamma_zero_keep_first_stage_order():
    x = q([5, 4, 3, 2], [0, 9, 1, 8])
    assert C.order(x, C.NONE) == ["d0", "d1", "d2", "d3"]
    assert C.order(x, ("r", 4, 0.0)) == ["d0", "d1", "d2", "d3"]


def test_gamma_one_is_reranker_order_within_m_only():
    x = q([5, 4, 3, 2], [0, 9, 1, 8])
    assert C.order(x, ("r", 4, 1.0)) == ["d1", "d3", "d2", "d0"]
    assert C.order(x, ("r", 2, 1.0)) == ["d1", "d0", "d2", "d3"]       # d3 is below M: stays last


def test_m_larger_than_list_and_constant_scores():
    x = q([3, 2, 1], [1, 1, 1])
    assert C.order(x, ("r", 100, 0.5)) == ["d0", "d1", "d2"]           # constant reranker → z = 0 → first order


def test_nonfinite_reranker_scores_rank_last():
    x = q([3, 2, 1], [float("-inf"), 5, float("nan")])
    assert C.order(x, ("r", 3, 1.0))[0] == "d1"
    assert C.order(q([3, 2], [float("nan")] * 2), ("r", 2, 1.0)) == ["d0", "d1"]


def test_blend_matches_hand_computation():
    f, r = np.array([3.0, 2.0, 1.0]), np.array([0.0, 0.0, 3.0])
    s = 0.5 * C.zs(f) + 0.5 * C.zs(r)
    want = [f"d{i}" for i in np.argsort(-s, kind="stable")]
    assert C.order(q(f, r), ("r", 3, 0.5)) == want


def test_metrics():
    assert C.rr10(["a", "b", "c"], {"b": 1}) == 0.5
    assert C.rr10(["a"] * 12, {"z": 1}) == 0.0
    assert C.ndcg10(["a", "b"], {"a": 1}) == 1.0
    assert abs(C.ndcg10(["b", "a"], {"a": 1}) - 1 / np.log2(3)) < 1e-12
    assert C.ndcg10(["a"], {}) == 0.0


def test_grid_order_and_select():
    g = C.grid(["r"], ms=(2, 4), gammas=(0.5, 1.0))
    assert g[0] == C.NONE and len(g) == 5
    qs = {"q1": q([5, 4, 3, 2], [0, 9, 1, 8]), "q2": q([5, 4, 3, 2], [0, 1, 9, 8])}
    rels = {"q1": {"d1": 1}, "q2": {"d2": 1}}
    p = C.perf(qs, rels, g, C.rr10)
    assert p[C.NONE].tolist() == [0.5, 1 / 3]
    assert p[("r", 4, 1.0)].tolist() == [1.0, 1.0]
    assert p[("r", 2, 1.0)].tolist() == [1.0, 1 / 3]                    # depth 2 cannot reach d2
    best = C.select(p, g)
    assert best[1] == 4 and p[best].mean() == 1.0                       # ties go to the earlier (lower-γ) config
    assert best == next(c for c in g if p[c].mean() == 1.0)


def test_se_rule_prefers_simpler_config_when_difference_is_noise():
    rng = np.random.default_rng(0)
    base = rng.random(200)
    p = {C.NONE: base, ("r", 10, 0.5): base + rng.normal(0.0005, 0.05, 200), ("r", 10, 1.0): base + 0.2}
    assert C.select(p, list(p), se_rule=True) == ("r", 10, 1.0)        # a real gain is kept
    p2 = {C.NONE: base, ("r", 10, 0.5): base + rng.normal(0.0005, 0.05, 200)}
    assert C.select(p2, list(p2), se_rule=True) == C.NONE              # noise → simplest


def test_syn_rels():
    assert C.syn_rels({"s1": {"src": "d9"}}) == {"s1": {"d9": 1}}


def test_match_weights_equalises_distribution():
    rng = np.random.default_rng(1)
    real = rng.normal(0.5, 0.05, 500)                 # real queries: lower dense confidence
    syn = np.r_[rng.normal(0.5, 0.05, 100), rng.normal(0.8, 0.02, 400)]   # mostly too easy
    w = C.match_weights(syn, real)
    assert abs(w.mean() - 1) < 1e-9
    assert w[100:].mean() < 0.1 and w[:100].mean() > 3   # easy ones down-weighted, matching ones up-weighted
    assert abs(np.average(syn, weights=w) - real.mean()) < 0.02


def test_match_weights_degenerate_and_weighted_select():
    assert C.match_weights([1, 2, 3], [5, 5, 5]).tolist() == [1, 1, 1]
    p = {C.NONE: np.array([1.0, 0.0]), ("r", 10, 1.0): np.array([0.0, 0.9])}
    assert C.select(p, list(p)) == C.NONE
    assert C.select(C.weighted(p, [0.1, 1.9]), list(p)) == ("r", 10, 1.0)
