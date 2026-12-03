"""Phase 1D post-processing on the Mac: Kaggle full-corpus outputs → checks, β sweep, CE, comparisons.

Inputs: runs/kaggle_phase1d/phase1d/ (Kaggle notebook outputs), Phase 1B BM25 runs, local MS MARCO Lucene index
(passage text for the cross-encoder), CE cache shared with Phase 1C (runs/ce_cache/<topics>.json).

Checks / outputs:
  V1  full-corpus BGE dense vs 2CR (nDCG@10 .7016 / .6768, R@1K .8427 / .8547)
  enc Mac pool vectors (Pyserini AutoDocumentEncoder on MPS) vs prebuilt index vectors for 2,000 sampled passages
  V6  every Kaggle configuration (τ × α, no-consensus) × β ∈ {0.4, 0.5, 0.6, 1.0 (no gating)}, no CE
  V3  full-corpus AgreRank-paper (+CE, Eq. 6) vs Dense, RRF, Dense+CE, RRF+CE, Dense+CE blend — paired t-tests
      (Holm); recall can now change (re-query retrieves new passages)

    source scripts/env.sh && python scripts/phase1d_post.py
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from agreprf import agrerank as A  # noqa: E402
from phase1c_compare import holm  # noqa: E402
from phase1c_eval import CECache  # noqa: E402

KG = ROOT / "runs" / "kaggle_phase1d" / "phase1d"
SETS = ["dl19-passage", "dl20-passage"]
M = 200
DEFAULT = "tau0.8_alpha0.65"
BETAS = [0.4, 0.5, 0.6, 1.0]


def read_run(path, k=1000):
    run = {}
    for line in Path(path).read_text().splitlines():
        q, _, d, r, s, _ = line.split()
        if int(r) <= k:
            run.setdefault(q, {})[d] = float(s)
    return run


def evaluate(run_by_q, qrels, perq=False):
    import ir_measures
    from ir_measures import AP, R, RR, nDCG
    labels = {"nDCG@10": nDCG @ 10, "AP": AP(rel=2), "RR@10": RR(rel=2) @ 10, "R@100": R(rel=2) @ 100,
              "R@1000": R(rel=2) @ 1000}
    docs = [ir_measures.ScoredDoc(q, d, s) for q, ds in run_by_q.items() for d, s in ds.items()]
    agg = ir_measures.calc_aggregate(list(labels.values()), qrels, docs)
    out = {k: float(agg[m]) for k, m in labels.items()}
    if perq:
        out["_perq"] = {m.query_id: m.value for m in ir_measures.iter_calc([nDCG @ 10], qrels, docs)}
    return out


def ce_rerank(run_q, ce_fn, blend_gamma=None):
    """Baseline + CE on its own top-M (pure CE order, or γ-blend with Φ(first stage))."""
    ids = list(run_q)
    s = np.array([run_q[d] for d in ids])
    final = A.ce_on_top(s, M, lambda idx: ce_fn([ids[i] for i in idx]), blend_gamma=blend_gamma)
    return dict(zip(ids, final.tolist()))


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--kg", default=str(KG), help="Kaggle output folder")
    ap.add_argument("--no-ce", action="store_true", help="skip cross-encoder systems (e.g. on DRY_RUN outputs)")
    ap.add_argument("--out", default=str(ROOT / "results" / "phase1d_full.json"))
    args = ap.parse_args()
    kg = Path(args.kg)
    import ir_measures
    from pyserini.search import get_qrels_file, get_topics
    from pyserini.search.lucene import LuceneSearcher

    report = {}
    # ---- V1: dense vs 2CR (from the Kaggle notebook's own evaluation)
    report["V1_dense_full_vs_2CR"] = json.loads((kg / "dense_eval.json").read_text())

    # ---- encoding cross-check
    sv = np.load(kg / "sample_vectors.npz")
    with np.load(ROOT / "runs" / "pools" / "dl19-passage.k1000.npz") as z:
        cand, vecs = z["cand_ids"], z["doc_vecs"]
    first = {}
    for i, d in enumerate(cand):
        first.setdefault(str(d), i)
    cos = np.array([vecs[first[str(d)]] @ v for d, v in zip(sv["docids"], sv["vecs"])])
    report["encoding_crosscheck"] = {"n": int(len(cos)), "min_cos": float(cos.min()), "mean_cos": float(cos.mean())}
    print("encoding cross-check:", report["encoding_crosscheck"])

    exp = json.loads((kg / "expansions.json").read_text())
    p2 = np.load(kg / "pass2_stage3.npz")
    idx2, s2, o2 = p2["doc_idx"], p2["exp_scores"], p2["orig_scores"]
    docid_of = {int(k): v for k, v in json.loads((kg / "docids_used.json").read_text()).items()}
    meta = exp["meta"]
    searcher = LuceneSearcher.from_prebuilt_index("msmarco-v1-passage")

    for t in SETS:
        qrels = list(ir_measures.read_trec_qrels(get_qrels_file(t)))
        topics = {str(k): v["title"] for k, v in get_topics(t).items()}
        judged = {q.query_id for q in qrels}
        dense = {q: v for q, v in read_run(kg / f"run.dense-bge-base.{t}.txt").items() if q in judged}
        bm25 = {q: v for q, v in read_run(ROOT / "runs" / "phase1b" /
                                         f"run.msmarco-v1-passage.bm25-default.{t}.txt").items() if q in dense}
        texts = {}
        cache = CECache(ROOT / "runs" / "ce_cache" / f"{t}.json", texts)

        def ce_for(q):
            def f(dids):
                for d in dids:
                    if d not in texts:
                        texts[d] = json.loads(searcher.doc(d).raw())["contents"]
                cache.texts = texts
                return cache.scorer(q, topics[q], list(dids))(np.arange(len(dids)))
            return f

        res, systems = {}, {}
        # ---- V6: every configuration × β, no CE
        for c in exp["configs"]:
            for beta in BETAS:
                run = {}
                for j, m in enumerate(meta):
                    if m["config"] == c["name"] and m["topics"] == t:
                        st3 = A.full_stage3(s2[j], o2[j], beta)
                        run[m["qid"]] = {docid_of[int(i)]: float(x) for i, x in zip(idx2[j], st3)}
                res[f"{c['name']}_beta{beta}"] = evaluate(run, qrels)
                if c["name"] == DEFAULT and beta == 0.5:
                    systems["agrerank-paper-full"] = run
        # ---- baselines on the full corpus
        rrf = {}
        for q in dense:
            u = list(dict.fromkeys(list(bm25.get(q, {})) + list(dense[q])))
            sc = A.rrf([np.array([bm25.get(q, {}).get(d, -1e9) for d in u]),
                        np.array([dense[q].get(d, -1e9) for d in u])])
            top = np.argsort(-sc, kind="stable")[:1000]
            rrf[q] = {u[i]: float(sc[i]) for i in top}
        systems.update({"bm25": bm25, "dense-full": dense, "rrf-full": rrf})
        # ---- CE (skipped with --no-ce)
        if not args.no_ce:
            systems["dense-full+ce"] = {q: ce_rerank(dense[q], ce_for(q)) for q in dense}
            systems["rrf-full+ce"] = {q: ce_rerank(rrf[q], ce_for(q)) for q in rrf}
            systems["dense-full+ce-blend"] = {q: ce_rerank(dense[q], ce_for(q), 0.5) for q in dense}
            systems["agrerank-paper-full+ce"] = {}
            for q, ds in systems["agrerank-paper-full"].items():
                ids = list(ds)
                st3 = np.array([ds[d] for d in ids])
                top = np.argsort(-st3, kind="stable")[:M]
                fin = A.fuse_ce_paper(st3, ce_for(q)([ids[i] for i in top]), top, 0.5)
                systems["agrerank-paper-full+ce"][q] = dict(zip(ids, fin.tolist()))
            cache.save()

        evals = {n: evaluate(r, qrels, perq=True) for n, r in systems.items()}
        pairs = [("agrerank-paper-full+ce", "dense-full+ce"), ("agrerank-paper-full+ce", "rrf-full+ce"),
                 ("agrerank-paper-full+ce", "dense-full+ce-blend"), ("agrerank-paper-full", "dense-full"),
                 ("agrerank-paper-full", "rrf-full")]
        from scipy.stats import ttest_rel
        comps = []
        for a, b in [pr for pr in pairs if pr[0] in evals and pr[1] in evals]:
            qs = sorted(set(evals[a]["_perq"]) & set(evals[b]["_perq"]))
            x = np.array([evals[a]["_perq"][q] for q in qs])
            y = np.array([evals[b]["_perq"][q] for q in qs])
            comps.append({"system": a, "baseline": b, "delta": float(x.mean() - y.mean()),
                          "pct": float((x.mean() / y.mean() - 1) * 100), "p": float(ttest_rel(x, y).pvalue),
                          "wins": int((x > y + 1e-9).sum()), "losses": int((x < y - 1e-9).sum()), "n": len(qs)})
        for c_, ph in zip(comps, holm([c_["p"] for c_ in comps])):
            c_["p_holm"] = float(ph)
        report[t] = {"systems": {n: {k: v for k, v in e.items() if k != "_perq"} for n, e in evals.items()},
                     "V6_configs_no_ce": res, "comparisons": comps}
        print(f"\n== {t}")
        for n, e in evals.items():
            print(f"  {n:26s} nDCG@10 {e['nDCG@10']:.4f}  AP {e['AP']:.4f}  R@1000 {e['R@1000']:.4f}")
        for c_ in comps:
            print(f"  {c_['system']} vs {c_['baseline']}: {c_['pct']:+.1f}%  p {c_['p']:.3f}  p_holm {c_['p_holm']:.3f}"
                  f"  W/L {c_['wins']}/{c_['losses']}")
    Path(args.out).write_text(json.dumps(report, indent=1))
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
