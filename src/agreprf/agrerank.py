"""AgreRank (Subedi & Shen, SIGIR 2026) in pool mode: two variants.

* ``paper``: as written in the paper (Eq. 1-6, Table 1).
* ``code``:  as released (github.com/Nischal1011/agrerank-retrieval, src/reranker_eval/agre_rank_with_baselines.py,
  ``enhanced_reranker``), checked line by line in tests/test_agrerank.py.

Everything works on one query's candidate pool of n documents (arrays aligned with ``cand_ids``). Full-corpus
re-query (paper §3.3) is handled by the caller: it passes the expanded vector to an ANN index and merges pools.

Decisions not fixed by the paper (logged in LAB_NOTEBOOK.md, 2026-11-15):
  D1 Percentile ties: average rank (as code; scipy ``rankdata(method='average')``).
  D2 Fallback seeds (paper): RRF top-10, weighted with the same w_d = Φ_sp·Φ_de.
  D3 Consensus seeds when > 15 qualify (paper): keep the 15 with largest w_d.
  D4 CE score in Eq. 6 (paper): sigmoid of the MiniLM logit, so it is in [0, 1] like Φ(S3) (paper §3.5).
  D5 Φ(S3) in Eq. 6 is computed over the whole pool; documents outside the top-M keep their stage-3 order below
     all re-ranked documents.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional, Sequence

import numpy as np
from scipy import stats


# ----------------------------------------------------------------------------------------------------------------
# Normalisation and fusion helpers
# ----------------------------------------------------------------------------------------------------------------
def percentile_paper(scores: np.ndarray) -> np.ndarray:
    """Eq. 1: (rank - 1) / (|S| - 1) with ascending average ranks; in [0, 1]."""
    s = np.asarray(scores, dtype=float)
    if s.size < 2:
        return np.zeros_like(s)
    return (stats.rankdata(s, method="average") - 1.0) / (s.size - 1.0)


def percentile_code(scores: np.ndarray) -> np.ndarray:
    """Released code: rank / |S|; in (0, 1]."""
    s = np.asarray(scores, dtype=float)
    if s.size < 2:
        return np.zeros_like(s)
    return stats.rankdata(s, method="average") / s.size


def standard_normalize(scores: np.ndarray) -> np.ndarray:
    """Released code: z-score clipped to [-3, 3]."""
    s = np.asarray(scores, dtype=float)
    if s.size < 2:
        return np.zeros_like(s)
    std = s.std()
    if std == 0:
        return np.zeros_like(s)
    return np.clip((s - s.mean()) / std, -3, 3)


def descending_ranks(scores: np.ndarray) -> np.ndarray:
    """1-based rank of each element when sorted by descending score (ties broken by argsort order, as the code)."""
    s = np.asarray(scores, dtype=float)
    return np.argsort(np.argsort(s)[::-1]) + 1


def rrf(score_lists: Sequence[np.ndarray], k: float = 60.0) -> np.ndarray:
    """Reciprocal rank fusion over aligned score arrays (Cormack et al. 2009)."""
    return sum(1.0 / (k + descending_ranks(s)) for s in score_lists)


def l2n(v: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    v = np.asarray(v, dtype=float)
    if v.ndim == 1:
        return v / max(np.linalg.norm(v), eps)
    return v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), eps)


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.asarray(x, dtype=float)))


# ----------------------------------------------------------------------------------------------------------------
# Stages
# ----------------------------------------------------------------------------------------------------------------
@dataclass
class Params:
    tau: float = 0.8          # consensus threshold
    max_seeds: int = 15       # anchor count cap
    min_seeds: int = 5        # fallback trigger
    fallback_k: int = 10      # RRF top-k used as fallback seeds
    alpha: float = 0.65       # query weight in Eq. 3
    beta: float = 0.5         # gating floor, Eq. 4
    gamma: float = 0.5        # CE weight, Eq. 6
    rerank_depth: int = 200   # M (paper); code uses 2 x cross_encoder_k
    rrf_k: float = 60.0
    code_boost: float = 0.5   # code: agreement boost added to RRF


@dataclass
class Seeds:
    idx: np.ndarray           # indices into the pool
    weights: np.ndarray       # same length as idx
    n_consensus: int          # |{d: Φ_sp > τ ∧ Φ_de > τ}|
    fallback: bool            # True if fallback seeds were used (paper) / would have been (code)


def seeds_paper(phi_s: np.ndarray, phi_d: np.ndarray, rrf_scores: np.ndarray, p: Params) -> Seeds:
    """Eq. 2 + Table 1: strict consensus set, ≤ max_seeds by w_d (D3); RRF top-k fallback if < min_seeds (D2)."""
    w = phi_s * phi_d
    mask = (phi_s > p.tau) & (phi_d > p.tau)
    n_cons = int(mask.sum())
    if n_cons >= p.min_seeds:
        cand = np.flatnonzero(mask)
        idx = cand[np.argsort(-w[cand], kind="stable")][: p.max_seeds]
        return Seeds(idx, w[idx], n_cons, False)
    idx = np.argsort(-rrf_scores, kind="stable")[: p.fallback_k]
    return Seeds(idx, w[idx], n_cons, True)


def seeds_code(phi_s: np.ndarray, phi_d: np.ndarray, rrf_scores: np.ndarray, p: Params) -> Seeds:
    """Released code: top-max_seeds of standard_normalize(RRF + boost·consensus), uniform weights."""
    mask = (phi_d > p.tau) & (phi_s > p.tau)
    init = standard_normalize(rrf_scores + mask.astype(float) * p.code_boost)
    idx = np.argsort(init)[::-1][: p.max_seeds]
    n_cons = int(mask.sum())
    return Seeds(idx, np.ones(len(idx)), n_cons, n_cons < p.min_seeds)


def expand_query(q_vec: np.ndarray, doc_vecs: np.ndarray, seeds: Seeds, alpha: float) -> np.ndarray:
    """Eq. 3: v_q' = α v_q + (1-α) Σ w_d v_d / Σ w_d, then L2-normalised (as code; cosine is scale-free)."""
    q = np.asarray(q_vec, dtype=float).reshape(-1)
    if len(seeds.idx) == 0:
        return l2n(q)
    w = np.asarray(seeds.weights, dtype=float)
    if w.sum() <= 0:
        w = np.ones_like(w)
    centroid = (w[:, None] * doc_vecs[seeds.idx]).sum(axis=0) / w.sum()
    return l2n(alpha * q + (1 - alpha) * centroid)


def gate(q_vec: np.ndarray, doc_vecs: np.ndarray, beta: float) -> np.ndarray:
    """Eq. 4: G(d) = β + (1-β) max(0, cos(v_q, v_d)); vectors assumed L2-normalised."""
    return beta + (1 - beta) * np.maximum(doc_vecs @ np.asarray(q_vec).reshape(-1), 0.0)


# ----------------------------------------------------------------------------------------------------------------
# Full pool-mode pipeline
# ----------------------------------------------------------------------------------------------------------------
@dataclass
class Output:
    stage3: np.ndarray        # gated scores before CE (pool order)
    final: np.ndarray         # final scores (pool order); higher is better
    seeds: Seeds
    expanded: np.ndarray      # expanded query vector
    ce_idx: np.ndarray        # pool indices sent to the CE (empty if no CE)


CEFn = Callable[[np.ndarray], np.ndarray]   # pool indices -> raw CE logits


def agrerank(sparse: np.ndarray, q_vec: np.ndarray, doc_vecs: np.ndarray, variant: str = "paper",
             p: Optional[Params] = None, ce: Optional[CEFn] = None,
             use_gating: bool = True, use_consensus: bool = True, use_weights: bool = True) -> Output:
    """Run AgreRank on one pool.

    sparse: BM25 scores of the pool; q_vec (dim,), doc_vecs (n, dim): L2-normalised dense vectors.
    use_consensus=False → seeds = RRF top-max_seeds, uniform weights (ablation "− Consensus (use RRF seeds)").
    use_weights=False → same seeds, uniform centroid weights instead of w_d = Φ_sp·Φ_de (ablation "− Weighting").
    """
    p = p or Params()
    sparse = np.asarray(sparse, dtype=float)
    dense = doc_vecs @ np.asarray(q_vec).reshape(-1)
    pct = percentile_paper if variant == "paper" else percentile_code
    phi_s, phi_d = pct(sparse), pct(dense)
    rrf_scores = rrf([dense, sparse], p.rrf_k)

    if not use_consensus:
        idx = np.argsort(-rrf_scores, kind="stable")[: p.max_seeds]
        sd = Seeds(idx, np.ones(len(idx)), int(((phi_s > p.tau) & (phi_d > p.tau)).sum()), False)
    elif variant == "paper":
        sd = seeds_paper(phi_s, phi_d, rrf_scores, p)
    elif variant == "code":
        sd = seeds_code(phi_s, phi_d, rrf_scores, p)
    else:
        raise ValueError(variant)
    if not use_weights:
        sd = Seeds(sd.idx, np.ones(len(sd.idx)), sd.n_consensus, sd.fallback)

    vq2 = expand_query(q_vec, doc_vecs, sd, p.alpha)
    exp_scores = doc_vecs @ vq2
    g = gate(q_vec, doc_vecs, p.beta) if use_gating else np.ones(len(sparse))
    if variant == "paper":
        stage3 = exp_scores * g                               # Eq. 5
    else:
        stage3 = percentile_code(exp_scores) * g              # code: percentile of expanded scores, then gate

    if ce is None:
        return Output(stage3, stage3.copy(), sd, vq2, np.array([], dtype=int))

    if variant == "paper":
        ce_idx = np.argsort(-stage3, kind="stable")[: min(p.rerank_depth, len(stage3))]
        final = fuse_ce_paper(stage3, np.asarray(ce(ce_idx), float), ce_idx, p.gamma)   # Eq. 6, D4, D5
        return Output(stage3, final, sd, vq2, ce_idx)

    # code variant: CE on top rerank_depth (caller passes 2 x cross_encoder_k), min-max calibrated into stage-3 range
    m = min(p.rerank_depth, len(stage3))
    ce_idx = np.argsort(stage3)[-m:]
    raw = np.asarray(ce(ce_idx), dtype=float)
    final = stage3.copy()
    if raw.size:
        denom = (raw.max() - raw.min()) if (raw.max() - raw.min()) > 1e-9 else 1.0
        calib = (raw - raw.min()) / denom * (stage3.max() - stage3.min()) + stage3.min()
        final[ce_idx] = p.gamma * calib + (1 - p.gamma) * stage3[ce_idx]
    return Output(stage3, final, sd, vq2, ce_idx)


# ----------------------------------------------------------------------------------------------------------------
# Full-corpus paper variant (Kaggle, Phase 1D)
# ----------------------------------------------------------------------------------------------------------------
@dataclass
class FullOutput:
    docids: list              # stage-3 / final list (re-query results), best first after ranking by ``final``
    stage3: np.ndarray
    final: np.ndarray
    seeds: list               # seed docids
    n_consensus: int
    fallback: bool


@dataclass
class FullExpansion:
    seeds: list               # seed docids
    weights: np.ndarray
    n_consensus: int
    fallback: bool
    expanded: np.ndarray      # v_q'


def full_expand(bm25_hits: dict, dense_hits: dict, q_vec: np.ndarray, get_vecs: Callable[[list], np.ndarray],
                p: Optional[Params] = None, use_consensus: bool = True) -> FullExpansion:
    """Stages 1-2 over the full corpus.

    bm25_hits / dense_hits: {docid: score} for the top-k of each retriever; get_vecs(docids) -> (n, dim) L2-normalised.
    D6: Φ of each modality is computed within its own top-k list; a document missing from a list gets Φ = 0.
    use_consensus=False: seeds = RRF top-max_seeds with uniform weights (ablation "− Consensus").
    """
    p = p or Params()
    union = list(dict.fromkeys(list(bm25_hits) + list(dense_hits)))

    def phi_of(hits):
        ids = list(hits)
        ph = dict(zip(ids, percentile_paper(np.array([hits[d] for d in ids]))))
        return np.array([ph.get(d, 0.0) for d in union])

    phi_s, phi_d = phi_of(bm25_hits), phi_of(dense_hits)
    absent = -1e9                                          # absent from a list → ranked after every listed doc
    rrf_scores = rrf([np.array([bm25_hits.get(d, absent) for d in union]),
                      np.array([dense_hits.get(d, absent) for d in union])], p.rrf_k)
    if use_consensus:
        sd = seeds_paper(phi_s, phi_d, rrf_scores, p)
    else:
        idx = np.argsort(-rrf_scores, kind="stable")[: p.max_seeds]
        sd = Seeds(idx, np.ones(len(idx)), int(((phi_s > p.tau) & (phi_d > p.tau)).sum()), False)
    seed_ids = [union[i] for i in sd.idx]
    vq2 = expand_query(q_vec, get_vecs(seed_ids), Seeds(np.arange(len(seed_ids)), sd.weights, sd.n_consensus,
                                                         sd.fallback), p.alpha)
    return FullExpansion(seed_ids, np.asarray(sd.weights), sd.n_consensus, sd.fallback, vq2)


def full_stage3(exp_scores: np.ndarray, orig_scores: np.ndarray, beta: float) -> np.ndarray:
    """Eq. 4-5 on the re-query list: cos(v_q', v_d) · (β + (1-β)·max(0, cos(v_q, v_d))).

    D7: the stage-3 list is the top-k of the ANN re-query with v_q'. Both cosines are stored by the Kaggle job, so β
    can be swept afterwards without another corpus scan.
    """
    return np.asarray(exp_scores, float) * (beta + (1 - beta) * np.maximum(np.asarray(orig_scores, float), 0.0))


def fuse_ce_paper(stage3: np.ndarray, ce_logits_top: np.ndarray, top: np.ndarray, gamma: float) -> np.ndarray:
    """Eq. 6 on the top-M (D4, D5): γ·sigmoid(CE) + (1-γ)·Φ(S3); others kept below in stage-3 order."""
    phi3 = percentile_paper(stage3)
    final = phi3 - 2.0
    final[top] = gamma * sigmoid(ce_logits_top) + (1 - gamma) * phi3[top]
    return final


def agrerank_full(bm25_hits: dict, dense_hits: dict, q_vec: np.ndarray,
                  get_vecs: Callable[[list], np.ndarray],
                  ann_search: Callable[[np.ndarray, int], tuple],
                  p: Optional[Params] = None, k: int = 1000,
                  ce: Optional[Callable[[list], np.ndarray]] = None) -> FullOutput:
    """Paper variant over the full corpus = full_expand → ANN re-query → full_stage3 → (CE, Eq. 6)."""
    p = p or Params()
    ex = full_expand(bm25_hits, dense_hits, q_vec, get_vecs, p)
    ids3, s3 = ann_search(ex.expanded, k)
    ids3 = list(ids3)
    stage3 = full_stage3(s3, get_vecs(ids3) @ np.asarray(q_vec).reshape(-1), p.beta)
    final = stage3.copy()
    if ce is not None:
        top = np.argsort(-stage3, kind="stable")[: min(p.rerank_depth, len(stage3))]
        final = fuse_ce_paper(stage3, np.asarray(ce([ids3[i] for i in top]), float), top, p.gamma)
    return FullOutput(ids3, stage3, final, ex.seeds, ex.n_consensus, ex.fallback)


# ----------------------------------------------------------------------------------------------------------------
# Baselines on the same pool
# ----------------------------------------------------------------------------------------------------------------
def ce_on_top(scores: np.ndarray, k: int, ce: CEFn, blend_gamma: Optional[float] = None) -> np.ndarray:
    """Baseline + CE on the top-k of ``scores``.

    blend_gamma=None: pure CE order above the rest (as the released code).
    blend_gamma=γ:    γ·sigmoid(CE) + (1-γ)·Φ(scores), the same interpolation AgreRank gets (validation V7).
    """
    s = np.asarray(scores, dtype=float)
    idx = np.argsort(-s, kind="stable")[: min(k, len(s))]
    logits = np.asarray(ce(idx), dtype=float)
    if blend_gamma is None:
        final = s - s.max() - 1.0              # all <= -1: strictly below every re-ranked doc
        final[idx] = logits - logits.min()     # all >= 0
        return final
    phi = percentile_paper(s)
    final = phi - 2.0
    final[idx] = blend_gamma * sigmoid(logits) + (1 - blend_gamma) * phi[idx]
    return final
