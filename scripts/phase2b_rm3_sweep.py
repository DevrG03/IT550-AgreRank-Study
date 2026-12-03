"""Phase 2b: RM3 baselines + λ grid for M4 (one collection per call; resumable; run collections in parallel).

For each query: feedback sources (fb_docs = 10, fb_terms = 10)
    bm25      RM3 default: BM25 top-10, weighted by BM25 score              (Lavrenko & Croft; 2CR bm25-rm3-default)
    bm25u     BM25 top-10, uniform weights                                  (control for the weighting)
    dense     BGE-base full-corpus dense top-10, uniform                    (cross-retriever PRF, Jedidi & Lin 2026)
    rrf       RRF(BM25, dense) top-10, uniform                              (fused-list PRF, Roitman 2018)
and λ (original-query weight) ∈ {0, .1, …, .9}; λ = 1 is BM25 itself. bm25u only at λ = .5.
Stored per query: nDCG@10, AP, R@100, R@1000 (rel ≥ 2 DL / ≥ 1 BEIR) for every (source, λ), BM25 and dense alone,
plus agreement / QPP features of the first-stage lists → any per-query λ policy (M4, oracle) is a table lookup.

    python scripts/phase2b_rm3_sweep.py dl19-passage
    python scripts/phase2b_rm3_sweep.py beir:scifact
    python scripts/phase2b_rm3_sweep.py --validate          # DL19 λ=.5 bm25 vs the 2CR run
"""
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from agreprf.rm3 import RM3  # noqa: E402

LAMS = [round(x, 1) for x in np.arange(0, 1.0, 0.1)]
SOURCES = ["bm25", "dense", "rrf"]
OUT = ROOT / "results" / "phase2b"


def setup(arg):
    p1b, p1d = ROOT / "runs" / "phase1b", ROOT / "runs" / "kaggle_phase1d" / "phase1d"
    if arg.startswith("beir:"):
        b = arg.split(":", 1)[1]
        return dict(name=f"beir-{b}", index=f"beir-v1.0.0-{b}.flat", topics=f"beir-v1.0.0-{b}-test",
                    qrels=f"beir-v1.0.0-{b}-test", rel=1, bm25=p1b / f"run.beir.bm25-flat.{b}.txt",
                    dense=p1b / f"run.beir.bge-base-en-v1.5.faiss.{b}.txt")
    return dict(name=arg, index="msmarco-v1-passage", topics=arg, qrels=arg, rel=2,
                bm25=p1b / f"run.msmarco-v1-passage.bm25-default.{arg}.txt", dense=p1d / f"run.dense-bge-base.{arg}.txt")


def read_run(path):
    run = defaultdict(list)
    for line in open(path):
        q, _, d, r, s, *_ = line.split()
        run[q].append((int(r), d, float(s)))
    return {q: [(d, s) for _, d, s in sorted(v)][:1000] for q, v in run.items()}


def rrf(lists, k=60):
    sc = defaultdict(float)
    for L in lists:
        for i, (d, _) in enumerate(L):
            sc[d] += 1 / (k + i + 1)
    return sorted(sc.items(), key=lambda x: -x[1])


def features(bm, de):
    """Per-query agreement + simple QPP features of the first-stage lists (inputs for M4 controllers)."""
    b, d = [x for x, _ in bm], [x for x, _ in de]
    f = {f"overlap@{k}": len(set(b[:k]) & set(d[:k])) / k for k in (5, 10, 20, 50, 100)}
    sa, sb, s = set(), set(), 0.0
    for i in range(min(100, len(b), len(d))):
        sa.add(b[i]); sb.add(d[i]); s += 0.9 ** i * len(sa & sb) / (i + 1)
    f["rbo.9"] = 0.1 * s
    bs = np.array([x for _, x in bm[:100]]); ds = np.array([x for _, x in de[:100]])
    f.update(bm25_top1=float(bs[0]), bm25_std100=float(bs.std()), bm25_mean100=float(bs.mean()),
             dense_top1=float(ds[0]), dense_gap1_10=float(ds[0] - ds[min(9, len(ds) - 1)]),
             dense_std100=float(ds.std()))
    return f


def metrics(qrels, run_by_q, rel):
    import ir_measures
    from ir_measures import nDCG, AP, R
    ms = [nDCG @ 10, AP(rel=rel), R(rel=rel) @ 100, R(rel=rel) @ 1000]
    out = defaultdict(lambda: [0.0] * len(ms))
    for m in ir_measures.iter_calc(ms, qrels, run_by_q):
        out[m.query_id][ms.index(m.measure)] = m.value
    return out


def main():
    import ir_measures
    from pyserini.search import get_qrels_file, get_topics
    arg = sys.argv[1]
    if arg == "--validate":
        cfg = setup("dl19-passage")
        r = RM3(cfg["index"])
        topics = get_topics(cfg["topics"])
        bmrun = read_run(cfg["bm25"])
        run = {}
        for q, v in topics.items():
            fb = bmrun[str(q)][:10]
            run[str(q)] = dict(r.search_weighted(r.expanded(v["title"], r.feedback_model(*zip(*fb)), 0.5)))
        qr = list(ir_measures.read_trec_qrels(get_qrels_file("dl19-passage")))
        print({str(k): v for k, v in metrics(qr, run, 2).items()} and
              ir_measures.calc_aggregate([ir_measures.nDCG @ 10], qr, run), "(2CR bm25-rm3-default: nDCG@10 .5216)")
        return

    cfg = setup(arg)
    OUT.mkdir(parents=True, exist_ok=True)
    dst = OUT / f"{cfg['name']}.json"
    if dst.exists():
        print("exists", dst); return
    t0 = time.time()
    r = RM3(cfg["index"])
    topics = get_topics(cfg["topics"])
    qrels = list(ir_measures.read_trec_qrels(get_qrels_file(cfg["qrels"])))
    judged = {q.query_id for q in qrels if q.relevance >= cfg["rel"]}
    bmrun, derun = read_run(cfg["bm25"]), read_run(cfg["dense"])
    qids = [str(q) for q in topics if str(q) in judged and str(q) in bmrun and str(q) in derun]
    runs = defaultdict(dict)                     # (source, λ) → {qid: {docid: score}}
    feats = {}
    for n, q in enumerate(qids, 1):
        text = topics[q if q in topics else int(q)]["title"]
        bm, de = bmrun[q], derun[q]
        feats[q] = features(bm, de)
        fb = {"bm25": (bm[:10], True), "bm25u": (bm[:10], False), "dense": (de[:10], False),
              "rrf": (rrf([bm, de])[:10], False)}
        for src, (lst, weighted) in fb.items():
            docs = [d for d, _ in lst]
            model = r.feedback_model(docs, [s for _, s in lst] if weighted else [1.0] * len(docs))
            for lam in (LAMS if src in SOURCES else [0.5]):
                runs[(src, lam)][q] = dict(r.search_weighted(r.expanded(text, model, lam), 1000))
        runs[("bm25", 1.0)][q] = dict(bm)
        runs[("dense-only", None)][q] = dict(de)
        if n % 25 == 0 or n == len(qids):
            print(f"{cfg['name']}: {n}/{len(qids)} queries, {(time.time() - t0) / 60:.1f} min", flush=True)
    per = {}
    for (src, lam), run in runs.items():
        m = metrics(qrels, run, cfg["rel"])
        per[f"{src}|{lam}"] = {q: m[q] for q in qids}
    agg = {k: np.mean([v[q] for q in qids], axis=0).round(4).tolist() for k, v in per.items()}
    dst.write_text(json.dumps({"name": cfg["name"], "qids": qids, "metric_order": ["nDCG@10", "AP", "R@100", "R@1000"],
                               "mean": agg, "perquery": per, "features": feats,
                               "minutes": (time.time() - t0) / 60}))
    print(f"saved {dst} in {(time.time() - t0) / 60:.1f} min")
    for k in ("bm25|1.0", "dense-only|None", "bm25|0.5", "bm25u|0.5", "dense|0.5", "rrf|0.5"):
        print(f"  {k:16s} {agg[k]}")


if __name__ == "__main__":
    main()
