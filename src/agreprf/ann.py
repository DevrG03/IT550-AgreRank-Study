"""Phase 4 helpers: approximate FAISS indexes (HNSW, IVF-Flat, IVF-SQ8, IVF-PQ) vs exact search, and the AgreRank
full-corpus pipeline run against any index.

All vectors are L2-normalised BGE embeddings, so the metric is inner product throughout.
Index specs (strings):  "hnsw<M>"  ·  "ivfflat<nlist>"  ·  "ivfsq8<nlist>"  ·  "ivfpq<nlist>x<m>"
Search parameter: efSearch for HNSW, nprobe for IVF.  nlist = 0 → 4·sqrt(N) rounded to a power of two (≥ 16).
"""
from __future__ import annotations

import math
import re
from collections import defaultdict

import numpy as np

K_PCT = 1000            # AgreRank percentiles are ranks within the top-1000 lists (as phase2a/phase2d)


# ---------------------------------------------------------------------------------------------- index building
def auto_nlist(n: int) -> int:
    return max(16, 2 ** int(round(math.log2(4 * math.sqrt(n)))))


def parse_spec(spec: str):
    """'hnsw32' → ('hnsw', {'M': 32}); 'ivfpq0x96' → ('ivfpq', {'nlist': 0, 'm': 96}); …"""
    m = re.fullmatch(r"hnsw(\d+)", spec)
    if m:
        return "hnsw", {"M": int(m.group(1))}
    m = re.fullmatch(r"ivf(flat|sq8)(\d+)", spec)
    if m:
        return "ivf" + m.group(1), {"nlist": int(m.group(2))}
    m = re.fullmatch(r"ivfpq(\d+)x(\d+)", spec)
    if m:
        return "ivfpq", {"nlist": int(m.group(1)), "m": int(m.group(2))}
    raise ValueError(spec)


def train_sample(xb, n_sample: int, seed: int = 0, block: int = 5000) -> np.ndarray:
    """Training rows drawn as random contiguous blocks (cheap on a memory-mapped 27 GB matrix)."""
    n = xb.shape[0]
    if n <= n_sample:
        return np.ascontiguousarray(xb[:], dtype=np.float32)
    rng = np.random.default_rng(seed)
    nb = max(1, n_sample // block)
    starts = np.sort(rng.choice(max(1, n - block), size=nb, replace=False))
    return np.ascontiguousarray(np.vstack([xb[s:s + block] for s in starts]), dtype=np.float32)


def build(spec: str, xb, n_sample: int = 200_000, chunk: int = 500_000, log=print):
    """Build a FAISS index (inner product) over xb (N, d) float32, adding in chunks."""
    import faiss
    kind, p = parse_spec(spec)
    n, d = xb.shape
    ip = faiss.METRIC_INNER_PRODUCT
    if kind == "hnsw":
        index = faiss.index_factory(d, f"HNSW{p['M']},Flat", ip)
        index.hnsw.efConstruction = 80
    else:
        nlist = p["nlist"] or auto_nlist(n)
        nlist = min(nlist, max(1, n // 39))                 # FAISS wants ≥ 39 training points per centroid
        code = {"ivfflat": "Flat", "ivfsq8": "SQ8"}.get(kind, f"PQ{p.get('m')}")
        index = faiss.index_factory(d, f"IVF{nlist},{code}", ip)
        xt = train_sample(xb, max(n_sample, 39 * nlist))
        index.train(xt)
    for s in range(0, n, chunk):
        index.add(np.ascontiguousarray(xb[s:s + chunk], dtype=np.float32))
    return index


def set_param(index, value: int):
    import faiss
    if hasattr(index, "hnsw"):
        index.hnsw.efSearch = int(value)
    else:
        faiss.extract_index_ivf(index).nprobe = int(value)


def index_bytes(index) -> int:
    import faiss
    return int(faiss.serialize_index(index).nbytes)


def search(index, Q: np.ndarray, k: int):
    S, I = index.search(np.ascontiguousarray(Q, dtype=np.float32), k)
    return I, S


# ---------------------------------------------------------------------------------------------- ranking helpers
def drop_self(ids, scores, qid):
    """ArguAna: queries are corpus documents; Pyserini drops the query's own document from the ranking."""
    keep = [i for i, d in enumerate(ids) if d != qid and d is not None]
    return [ids[i] for i in keep], [scores[i] for i in keep]


def phi_ranks(lst, K: int = K_PCT):
    return {d: 1 - i / (K - 1) for i, d in enumerate(lst)}


def agre_seeds(bm, de, tau=0.8, max_seeds=15, min_seeds=5, fb=10, K: int = K_PCT):
    """AgreRank paper seeds from ranked BM25 and dense lists (percentile = rank within the top-K), w = Φ_s·Φ_d;
    RRF top-`fb` fallback when fewer than `min_seeds` documents pass τ in both lists.
    Identical to scripts/phase2d_prepare_kaggle.agre_seeds. Returns [(docid, weight), ...]."""
    ps, pd = phi_ranks(bm, K), phi_ranks(de, K)
    cons = sorted((d for d in ps if d in pd and ps[d] > tau and pd[d] > tau), key=lambda d: -ps[d] * pd[d])
    if len(cons) >= min_seeds:
        sel = cons[:max_seeds]
    else:
        rrf = defaultdict(float)
        for lst in (bm, de):
            for i, d in enumerate(lst):
                rrf[d] += 1 / (60 + i + 1)
        sel = sorted(rrf, key=lambda d: -rrf[d])[:fb]
    return [(d, ps.get(d, 0.0) * pd.get(d, 0.0)) for d in sel]


def gate(exp_scores, cos_q, beta: float = 0.5):
    """AgreRank stage 3: s(q', d) · (β + (1 − β) · max(0, cos(q, d)))."""
    return np.asarray(exp_scores, dtype=np.float64) * (beta + (1 - beta) * np.maximum(0.0, np.asarray(cos_q)))


def pct_paper(scores):
    """Percentile of each score within its list, 1 = best (as agrerank.percentile_paper on a list)."""
    s = np.asarray(scores, dtype=np.float64)
    n = len(s)
    if n <= 1:
        return np.ones(n)
    r = np.empty(n)
    r[np.argsort(-s, kind="stable")] = np.arange(n)
    return 1 - r / (n - 1)


def paper_blend(ce_logits, first_scores, gamma: float = 0.5):
    """AgreRank Eq. 6: γ σ(CE) + (1 − γ) Φ(first stage)."""
    ce = np.asarray(ce_logits, dtype=np.float64)
    return gamma / (1 + np.exp(-ce)) + (1 - gamma) * pct_paper(first_scores)


def ndcg10(order, rel):
    g = np.array([rel.get(d, 0) for d in order[:10]], dtype=float)
    disc = 1 / np.log2(np.arange(2, 12))
    ideal = np.sort(np.array(list(rel.values()), dtype=float))[::-1][:10]
    idcg = (ideal * disc[:len(ideal)]).sum()
    return float((g * disc[:len(g)]).sum() / idcg) if idcg > 0 else 0.0


def recall(order, rel, k: int, rel_min: int = 1):
    R = {d for d, v in rel.items() if v >= rel_min}
    return len(R & set(order[:k])) / len(R) if R else 0.0


# ---------------------------------------------------------------------------------------------- low-RAM vector access
class FlatReader:
    """Row access to the vectors of a FAISS IndexFlat file with plain file reads (no mmap).

    A memory map of the 27 GB MS MARCO matrix keeps every touched page resident in the notebook's cgroup
    (29.5 GB RSS after one exact pass → OOM on the next allocation). Here contiguous slices are read with
    np.fromfile and the pages are dropped again with posix_fadvise(DONTNEED); fancy indexing reads single rows.
    The vectors are the last ntotal·d float32 values of the file (IndexFlat stores xb at the end).
    """

    def __init__(self, path: str, ntotal: int, d: int):
        import os
        self.path, self.n, self.d = str(path), int(ntotal), int(d)
        self.row = self.d * 4
        size = os.path.getsize(self.path)
        self.offset = size - self.n * self.row
        assert self.offset > 0, (size, self.n, self.d)
        self.fd = os.open(self.path, os.O_RDONLY)
        self.shape = (self.n, self.d)
        self.dtype = np.dtype(np.float32)

    @classmethod
    def from_index(cls, path: str):
        import faiss
        ix = faiss.read_index(str(path), faiss.IO_FLAG_MMAP | faiss.IO_FLAG_READ_ONLY)
        n, d = ix.ntotal, ix.d
        del ix
        return cls(path, n, d)

    def __len__(self):
        return self.n

    def _drop(self, off, length):
        import os
        try:
            os.posix_fadvise(self.fd, off, length, os.POSIX_FADV_DONTNEED)
        except (AttributeError, OSError):
            pass

    def __getitem__(self, key):
        import os
        if isinstance(key, slice):
            start, stop, step = key.indices(self.n)
            assert step == 1, "only contiguous slices"
            cnt = max(0, stop - start)
            off = self.offset + start * self.row
            buf = os.pread(self.fd, cnt * self.row, off)
            self._drop(off, cnt * self.row)
            return np.frombuffer(buf, dtype=np.float32).reshape(cnt, self.d).copy()
        idx = np.asarray(key, dtype=np.int64).reshape(-1)
        out = np.empty((len(idx), self.d), dtype=np.float32)
        for j, i in enumerate(idx):
            out[j] = np.frombuffer(os.pread(self.fd, self.row, self.offset + int(i) * self.row), dtype=np.float32)
        return out
