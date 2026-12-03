"""Phase 2d (idea 3): cross-encoder-verified feedback seeds + full-corpus dense re-query.

AgreRank picks its feedback seeds by BM25–dense agreement (Phase 2a: no more precise than dense top-k) and only
re-orders the BM25 pool. Here the seeds come from the first cross-encoder pass (the most precise relevance signal
the pipeline already pays for), the Rocchio query (AgreRank Eq. 3) is searched against the WHOLE corpus, and a
second CE pass scores the documents the re-query brings in. Arms (same Rocchio + re-query, only the seeds differ):

  vprf      dense top-k                                   (vector PRF; Li et al. 2021)
  agre      AgreRank paper seeds from the full BM25/dense runs, weights Φ_s·Φ_d (paper §3.2–3.3)
  ce        CE top-k of the dense top-M                    (idea 3)
  ce_agree  CE order restricted to agreement docs (BM25 rank ≤ 200 of 1000, i.e. Φ_s > .8), filled from CE order

Candidates for the second CE pass ("union"): dense top-M ∪ re-query top-M, so the CE budget is M + |new docs|.
"""
from __future__ import annotations

import numpy as np

K_GRID = [3, 5, 10]
A_GRID = [0.5, 0.65, 0.8]
ARMS = ["vprf", "agre", "ce", "ce_agree"]


def configs(arms=ARMS):
    out = []
    for arm in arms:
        for a in A_GRID:
            if arm == "agre":
                out.append(f"agre|a{a}")
            else:
                out.extend(f"{arm}|k{k}|a{a}" for k in K_GRID)
    return out


def parse(cfg: str):
    parts = cfg.split("|")
    arm, alpha = parts[0], float(parts[-1][1:])
    k = int(parts[1][1:]) if len(parts) == 3 else None
    return arm, k, alpha


def l2n(v):
    v = np.asarray(v, dtype=np.float64)
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.maximum(n, 1e-12)


def rocchio(q, seed_vecs, weights, alpha):
    """AgreRank Eq. 3: l2n(α q + (1−α) Σ w v / Σ w). No seeds → q."""
    q = np.asarray(q, dtype=np.float64).reshape(-1)
    if seed_vecs is None or len(seed_vecs) == 0:
        return l2n(q)
    w = np.asarray(weights, dtype=np.float64)
    if w.sum() <= 0:
        w = np.ones_like(w)
    c = (w[:, None] * np.asarray(seed_vecs, dtype=np.float64)).sum(0) / w.sum()
    return l2n(alpha * q + (1 - alpha) * c)


def ce_order(docids, logits):
    """Docids sorted by descending CE logit (stable: ties keep first-stage order)."""
    o = np.argsort(-np.asarray(logits, dtype=float), kind="stable")
    return [docids[i] for i in o]


def seeds(arm, k, d0, ce_ranked, agree_seeds, bm25_top):
    """→ (docids, weights). d0: dense ranking; ce_ranked: CE order of d0[:M]; agree_seeds: [(docid, w)];
    bm25_top: set of docids with BM25 rank ≤ 200."""
    if arm == "vprf":
        s = list(d0[:k])
        return s, [1.0] * len(s)
    if arm == "agre":
        return [d for d, _ in agree_seeds], [w for _, w in agree_seeds]
    if arm == "ce":
        s = list(ce_ranked[:k])
        return s, [1.0] * len(s)
    if arm == "ce_agree":
        s = [d for d in ce_ranked if d in bm25_top][:k]
        s += [d for d in ce_ranked if d not in set(s)][: k - len(s)]
        return s, [1.0] * len(s)
    raise ValueError(arm)


def union(d0, rq, m):
    """dense top-m, then re-query top-m docs not already in it (order: d0 first)."""
    head = list(d0[:m])
    seen = set(head)
    return head + [d for d in rq[:m] if d not in seen]


def ndcg10(order, rel):
    g = np.array([rel.get(d, 0) for d in order[:10]], dtype=float)
    disc = 1 / np.log2(np.arange(2, 12))
    ideal = np.sort(np.array([max(v, 0) for v in rel.values()], dtype=float))[::-1][:10]
    idcg = (ideal * disc[:len(ideal)]).sum()
    g = np.maximum(g, 0)
    return float((g * disc[:len(g)]).sum() / idcg) if idcg > 0 else 0.0
