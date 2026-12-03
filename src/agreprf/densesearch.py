"""Exact (brute-force) inner-product top-k over a large memory-mapped matrix, in chunks, on GPU/MPS/CPU via torch.

Used on Kaggle against the raw vector array of Pyserini's FAISS flat index msmarco-v1-passage.bge-base-en-v1.5
(8.8M x 768 float32 = 27 GB): one sequential pass over the corpus scores *all* queries at once, which is far cheaper
than one FAISS search per query on a memory-mapped index.
"""
from __future__ import annotations

from typing import Iterable, Optional

import numpy as np
import torch

BGE_MODEL = "BAAI/bge-base-en-v1.5"
BGE_PREFIX = "Represent this sentence for searching relevant passages:"


def topk_ip(queries: np.ndarray, corpus: np.ndarray, k: int, chunk: int = 500_000,
            device: Optional[str] = None, progress: bool = False):
    """Exact top-k by inner product.

    queries (nq, d) float32; corpus (N, d) float32 (np.memmap is fine, read chunk by chunk).
    Returns (idx (nq, k) int64, scores (nq, k) float32), each row sorted by descending score.
    Ties are broken towards the lower corpus index (deterministic).
    """
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    q = torch.as_tensor(np.ascontiguousarray(queries, dtype=np.float32), device=device)
    nq, n = q.shape[0], corpus.shape[0]
    k = min(k, n)
    best_s = torch.full((nq, k), -float("inf"), device=device)
    best_i = torch.full((nq, k), -1, dtype=torch.int64, device=device)
    starts = range(0, n, chunk)
    for c, start in enumerate(starts):
        block = torch.from_numpy(np.array(corpus[start:start + chunk], dtype=np.float32)).to(device)   # copy: memmap is read-only
        s = q @ block.T                                                     # (nq, b)
        kk = min(k, s.shape[1])
        cs, ci = torch.topk(s, kk, dim=1)                                   # within-chunk top-k
        all_s = torch.cat([best_s, cs], dim=1)
        all_i = torch.cat([best_i, ci + start], dim=1)
        # sort by (score desc, index asc): stable sort on index first, then on score
        o = torch.argsort(all_i, dim=1)
        all_s, all_i = torch.gather(all_s, 1, o), torch.gather(all_i, 1, o)
        o = torch.argsort(-all_s, dim=1, stable=True)[:, :k]
        best_s, best_i = torch.gather(all_s, 1, o), torch.gather(all_i, 1, o)
        if progress and c % 5 == 0:
            print(f"    chunk {c + 1}/{len(starts)}", flush=True)
    return best_i.cpu().numpy(), best_s.cpu().numpy()


def encode_queries_bge(texts: Iterable[str], device: Optional[str] = None, batch: int = 64,
                       model_name: str = BGE_MODEL, prefix: str = BGE_PREFIX) -> np.ndarray:
    """BGE query encoder identical to Pyserini's AutoQueryEncoder(pooling='cls', l2_norm=True, prefix=...):
    text = f"{prefix} {query}", CLS pooling, L2 normalisation."""
    from transformers import AutoModel, AutoTokenizer
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name).to(device).eval()
    texts = [f"{prefix} {t}" if prefix else t for t in texts]
    out = []
    with torch.inference_mode():
        for i in range(0, len(texts), batch):
            enc = tok(texts[i:i + batch], padding=True, truncation=True, max_length=512, return_tensors="pt").to(device)
            cls = model(**enc).last_hidden_state[:, 0]
            out.append(torch.nn.functional.normalize(cls, dim=-1).cpu().numpy())
    return np.vstack(out).astype(np.float32)


def faiss_flat_vectors(index_path: str) -> np.ndarray:
    """Memory-mapped (N, d) float32 view of the vectors stored in a FAISS IndexFlat file, without loading 27 GB.

    Reads the index with IO_FLAG_MMAP and wraps its xb buffer. The returned array keeps a reference to the index.
    """
    import faiss
    index = faiss.read_index(index_path, faiss.IO_FLAG_MMAP | faiss.IO_FLAG_READ_ONLY)
    flat = faiss.downcast_index(index)
    xb = faiss.rev_swig_ptr(flat.get_xb(), flat.ntotal * flat.d).reshape(flat.ntotal, flat.d)
    xb = np.asarray(xb)
    faiss_flat_vectors._keepalive = (index, flat)   # the buffer lives as long as the index object
    return xb
