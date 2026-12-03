"""Phase 1C: build per-query candidate pools for pool-mode AgreRank on TREC DL19/20 (MS MARCO v1 passage).

Pool = Pyserini BM25 (k1 0.9, b 0.4) top-k from the Phase 1B run file (same pool the released AgreRank code uses).
For every pool we store: candidate ids, Pyserini BM25 scores, rank_bm25 scores recomputed on the pool (the released
code's sparse signal; validation V2), BGE-base query/passage vectors, and passage text (for the cross-encoder).

Encoders are Pyserini's own (AutoQueryEncoder / AutoDocumentEncoder): CLS pooling, L2-normalised, query prefix
"Represent this sentence for searching relevant passages:" — the 2CR setup of msmarco-v1-passage.bge-base-en-v1.5.

    source scripts/env.sh
    python scripts/phase1c_build_pools.py --topics dl19-passage --k 1000
    python scripts/phase1c_build_pools.py --topics dl19-passage --k 1000 --limit 2   # quick check on 2 queries
Output: runs/pools/<topics>.k<k>.npz  (+ .texts.json)
"""
import argparse
import json
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
BGE = "BAAI/bge-base-en-v1.5"
BGE_PREFIX = "Represent this sentence for searching relevant passages:"

# Released code's tokenizer for rank_bm25 (agre_rank_with_baselines.py)
_TOKEN_RE = re.compile(r"[A-Za-z0-9]+(?:[-_/][A-Za-z0-9]+)*")
_STOP = set("the a an and or for to of in on at by from with as is are was were be be be being this that these "
            "those which who whose where when".split())


def repo_tokenize(text: str):
    return [t for t in (x.lower() for x in _TOKEN_RE.findall(text or "")) if t not in _STOP and len(t) > 1]


def read_run(path: Path, k: int):
    run = defaultdict(list)
    for line in path.read_text().splitlines():
        qid, _, docid, rank, score, _ = line.split()
        if int(rank) <= k:
            run[qid].append((docid, float(score)))
    return {q: sorted(v, key=lambda x: -x[1]) for q, v in run.items()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--topics", required=True,
                    help="dl19-passage | dl20-passage | beir:<dataset> (e.g. beir:scifact)")
    ap.add_argument("--k", type=int, default=1000)
    ap.add_argument("--limit", type=int, default=None, help="only the first N queries (smoke test)")
    ap.add_argument("--batch", type=int, default=64)
    args = ap.parse_args()

    from pyserini.search import get_topics
    from pyserini.search.lucene import LuceneSearcher
    from pyserini.encode import AutoDocumentEncoder, AutoQueryEncoder
    from rank_bm25 import BM25Okapi

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    beir = args.topics.startswith("beir:")
    if beir:
        # BEIR: BM25 flat run from Phase 1B; passage vectors read from Pyserini's prebuilt BGE FAISS flat index
        # (no passage encoding); query prefix as 2CR (none for ArguAna / Quora); text = "title text".
        ds = args.topics.split(":", 1)[1]
        run_file = ROOT / "runs" / "phase1b" / f"run.beir.bm25-flat.{ds}.txt"
        raw_topics = get_topics(f"beir-v1.0.0-{ds}-test")
        topics = {str(k): v for k, v in raw_topics.items()}
        searcher = LuceneSearcher.from_prebuilt_index(f"beir-v1.0.0-{ds}.flat")
        from pyserini.search.faiss import FaissSearcher
        fs = FaissSearcher.from_prebuilt_index(f"beir-v1.0.0-{ds}.bge-base-en-v1.5", None)
        import faiss
        flat = faiss.downcast_index(fs.index)
        xb = faiss.rev_swig_ptr(flat.get_xb(), flat.ntotal * flat.d).reshape(flat.ntotal, flat.d)
        vpos = {d: i for i, d in enumerate(fs.docids)}
        prefix = None if ds in ("arguana", "quora") else BGE_PREFIX
        qenc = AutoQueryEncoder(BGE, device=device, pooling="cls", l2_norm=True, prefix=prefix)
        denc = None

        def doc_text(d):
            j = json.loads(searcher.doc(d).raw())
            return f"{j.get('title', '')} {j.get('text', '')}".strip()
        tag = f"beir-{ds}"
        order = lambda q: q  # noqa: E731
    else:
        run_file = ROOT / "runs" / "phase1b" / f"run.msmarco-v1-passage.bm25-default.{args.topics}.txt"
        topics = {str(k): v for k, v in get_topics(args.topics).items()}
        searcher = LuceneSearcher.from_prebuilt_index("msmarco-v1-passage")
        qenc = AutoQueryEncoder(BGE, device=device, pooling="cls", l2_norm=True, prefix=BGE_PREFIX)
        denc = AutoDocumentEncoder(BGE, device=device, pooling="cls", l2_norm=True)

        def doc_text(d):
            return json.loads(searcher.doc(d).raw())["contents"]
        tag = args.topics
        order = int
    run = read_run(run_file, args.k)
    # Only queries with relevance judgments (DL20 topic file has 200 topics, 54 judged; unjudged ones cannot be scored)
    from pyserini.search import get_qrels_file
    judged = {line.split()[0] for line in Path(get_qrels_file(
        f"beir-v1.0.0-{args.topics.split(':', 1)[1]}-test" if beir else args.topics)).read_text().splitlines() if line.strip()}
    qids = sorted((q for q in run if q in judged), key=order)[: args.limit]
    print(f"{args.topics}: {len(qids)} queries, k={args.k}, device={device}", flush=True)

    texts, cand, bm25, rbm25, qvecs, dvecs, offsets = {}, [], [], [], [], [], [0]
    t0 = time.time()
    for n, qid in enumerate(qids, 1):
        qtext = topics[qid]["title"]
        ids = [d for d, _ in run[qid]]
        for d in ids:
            if d not in texts:
                texts[d] = doc_text(d)
        ptexts = [texts[d] for d in ids]
        with torch.inference_mode():
            if denc is None:
                dvecs.append(np.array([vpos[d] for d in ids], dtype=np.int64))    # rows of xb; deduplicated at save
            else:
                vecs = [denc.encode(ptexts[i:i + args.batch], max_length=512)
                        for i in range(0, len(ptexts), args.batch)]
                dvecs.append(np.vstack(vecs).astype(np.float32))
            qv = qenc.encode(qtext)
        qvecs.append(np.asarray(qv, dtype=np.float32).reshape(-1))
        cand.extend(ids)
        bm25.extend(s for _, s in run[qid])
        rbm25.extend(BM25Okapi([repo_tokenize(t) for t in ptexts]).get_scores(repo_tokenize(qtext)).tolist())
        offsets.append(len(cand))
        el = time.time() - t0
        print(f"  [{n}/{len(qids)}] qid {qid}: {len(ids)} docs, {el/60:.1f} min elapsed, "
              f"eta {el/n*(len(qids)-n)/60:.1f} min", flush=True)

    out = ROOT / "runs" / "pools" / f"{tag}.k{args.k}{'.limit'+str(args.limit) if args.limit else ''}.npz"
    out.parent.mkdir(parents=True, exist_ok=True)
    common = dict(qids=np.array(qids), qtexts=np.array([topics[q]["title"] for q in qids]), offsets=np.array(offsets),
                  cand_ids=np.array(cand), bm25=np.array(bm25), rank_bm25=np.array(rbm25), q_vecs=np.vstack(qvecs))
    if denc is None:
        # BEIR: store each unique passage vector once (+ per-candidate row), e.g. ArguAna 1.4M candidates → 8.7k vectors
        rows = np.concatenate(dvecs)
        uniq, inv = np.unique(rows, return_inverse=True)
        np.savez_compressed(out, **common, uniq_vecs=np.asarray(xb[uniq], dtype=np.float32), cand_vec_idx=inv)
    else:
        np.savez_compressed(out, **common, doc_vecs=np.vstack(dvecs))
    out.with_suffix(".texts.json").write_text(json.dumps(texts))
    print(f"saved {out} ({out.stat().st_size/1e6:.0f} MB) in {(time.time()-t0)/60:.1f} min")


if __name__ == "__main__":
    sys.exit(main())
