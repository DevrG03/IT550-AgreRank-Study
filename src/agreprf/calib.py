"""Phase 5: label-free per-collection calibration of the rerank stage.

Earlier phases: per-QUERY label-free controllers never beat one fixed setting (Phases 2b, 2c, 3c), but per-COLLECTION
tuning with labels gains ~.04 nDCG@10 (Phase 2c), and the big failures are collection-level (a reranker that is worse
than the first stage on a domain). Here the per-collection setting (reranker, depth M, fusion weight γ) is chosen
WITHOUT relevance labels, on synthetic queries: an LLM writes one query per sampled corpus document (in the style of
the collection's real, unlabelled queries); the source document is the only known positive.

A query is a dict: docs [docid], first [first-stage score, descending], rer {tag: [reranker score per doc]}.
A config is (tag, M, γ): the top-M of the first stage is re-ordered by (1−γ)·z(first) + γ·z(reranker), z-scores taken
over those M documents; documents below M keep their first-stage order. ("none", 0, 0.0) = first stage only.
"""
from __future__ import annotations

import numpy as np

NONE = ("none", 0, 0.0)
M_GRID = (10, 20, 50, 100)
G_GRID = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0)


def grid(tags, ms=M_GRID, gammas=G_GRID):
    """Configs ordered from simplest to most reranker-heavy (ties in selection go to the earlier one)."""
    return [NONE] + [(t, m, g) for t in tags for m in ms for g in gammas]


def zs(x):
    x = np.asarray(x, dtype=float)
    s = x.std()
    return (x - x.mean()) / s if s > 0 else np.zeros_like(x)


def order(q, cfg):
    """Docids of query q re-ordered under cfg. Non-finite reranker scores rank below every scored document."""
    tag, m, g = cfg
    docs = list(q["docs"])
    if tag == "none" or m <= 1 or g <= 0:
        return docs
    m = min(m, len(docs))
    f = np.asarray(q["first"][:m], dtype=float)
    r = np.asarray(q["rer"][tag][:m], dtype=float)
    ok = np.isfinite(r)
    if not ok.any():
        return docs
    r = np.where(ok, r, r[ok].min() - max(float(np.ptp(r[ok])), 1.0))     # strictly below every scored doc
    s = (1 - g) * zs(f) + g * zs(r)
    o = np.argsort(-s, kind="stable")
    return [docs[i] for i in o] + docs[m:]


def rr10(ranked, rel):
    for i, d in enumerate(ranked[:10]):
        if rel.get(d, 0) > 0:
            return 1.0 / (i + 1)
    return 0.0


def ndcg10(ranked, rel):
    g = np.array([max(rel.get(d, 0), 0) for d in ranked[:10]], dtype=float)
    disc = 1 / np.log2(np.arange(2, 12))
    ideal = np.sort(np.array([max(v, 0) for v in rel.values()], dtype=float))[::-1][:10]
    idcg = (ideal * disc[:len(ideal)]).sum()
    return float((g * disc[:len(g)]).sum() / idcg) if idcg > 0 else 0.0


def perf(queries, rels, cfgs, metric=ndcg10):
    """{cfg: per-query array}. queries {qid: query dict}; rels {qid: {docid: gain}}. Query order = sorted qids."""
    qids = sorted(queries)
    return {c: np.array([metric(order(queries[q], c), rels[q]) for q in qids]) for c in cfgs}


def select(p, cfgs=None, se_rule=False):
    """Config with the best mean. se_rule: the EARLIEST config (simplest, see grid) whose mean is within one
    standard error (paired, vs the best) of the best — avoids chasing noise on a few hundred synthetic queries."""
    cfgs = list(cfgs or p)
    means = np.array([p[c].mean() for c in cfgs])
    b = int(np.argmax(means))
    if not se_rule:
        return cfgs[b]
    for c in cfgs:
        d = p[cfgs[b]] - p[c]
        se = d.std(ddof=1) / np.sqrt(len(d)) if len(d) > 1 else 0.0
        if d.mean() <= se:
            return c
    return cfgs[b]


def syn_rels(syn):
    """Synthetic queries: the source document is the only positive."""
    return {s: {v["src"]: 1} for s, v in syn.items()}


def match_weights(syn_feat, real_feat, bins=10):
    """Label-free difficulty matching: weight each synthetic query so the weighted distribution of a first-stage
    feature (e.g. dense top-1 score) matches the real queries' distribution. Bins = quantiles of the REAL feature;
    weight = P_real(bin) / P_syn(bin); synthetic queries in bins without real queries get 0. Normalised to mean 1."""
    s, r = np.asarray(syn_feat, dtype=float), np.asarray(real_feat, dtype=float)
    edges = np.unique(np.quantile(r, np.linspace(0, 1, bins + 1)))
    if len(edges) < 2:
        return np.ones(len(s))
    bs = np.clip(np.searchsorted(edges, s, side="right") - 1, 0, len(edges) - 2)
    br = np.clip(np.searchsorted(edges, r, side="right") - 1, 0, len(edges) - 2)
    outside = (s < edges[0]) | (s > edges[-1])
    pr = np.bincount(br, minlength=len(edges) - 1) / len(r)
    ps = np.bincount(bs[~outside], minlength=len(edges) - 1) / max((~outside).sum(), 1)
    w = np.where(outside, 0.0, pr[bs] / np.maximum(ps[bs], 1e-12))
    return w / w.mean() if w.sum() > 0 else np.ones(len(s))


def weighted(p, w):
    """Re-weight a perf dict ({cfg: per-query array}) so that select() optimises the weighted mean."""
    w = np.asarray(w, dtype=float)
    return {c: v * w for c, v in p.items()}
