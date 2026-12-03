"""Phase 1C: pool-mode systems on TREC DL19/20 + validation checks V2, V3, V4, V5, V7.

Systems (all on the same BM25 top-1000 pool):
  bm25 | rank_bm25 (released code's sparse signal) | dense | rrf
  agrerank-paper | agrerank-code                         (no CE)
  bm25+ce | dense+ce | rrf+ce                            (pure CE order on top-k, as released code)
  dense+ce-blend | rrf+ce-blend                          (γ = 0.5 blend, same as AgreRank: V7)
  agrerank-paper+ce | agrerank-code+ce
  *-rb variants: the same AgreRank variants using rank_bm25 as sparse signal (what the released code does)

    source scripts/env.sh
    python scripts/phase1c_eval.py --topics dl19-passage            # with CE (cached in runs/ce_cache)
    python scripts/phase1c_eval.py --topics dl19-passage --no-ce
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from agreprf import agrerank as A  # noqa: E402

CE_MODEL = "cross-encoder/ms-marco-MiniLM-L-12-v2"
CE_K = 200          # released code: --cross_encoder_k 200 in its documented usage → CE on 2 x 200 docs for AgreRank
M = 200             # paper rerank depth; also the CE depth of every baseline (code: top cross_encoder_k)


def load_pools(path: Path):
    # Read every array ONCE: each `z[key]` on an NpzFile decompresses the whole array again. Indexing z[...] inside
    # the per-query loop made ArguAna (1,406 queries) reach a 104 GB memory footprint and get killed.
    with np.load(path) as z:
        a = {k: z[k] for k in z.files}
    o = a["offsets"]
    dedup = "uniq_vecs" in a                           # BEIR pools store unique vectors + per-candidate row
    for i, qid in enumerate(a["qids"]):
        s = slice(o[i], o[i + 1])
        dv = a["uniq_vecs"][a["cand_vec_idx"][s]] if dedup else a["doc_vecs"][s]
        yield (str(qid), str(a["qtexts"][i]), a["cand_ids"][s], a["bm25"][s], a["rank_bm25"][s], a["q_vecs"][i], dv)


class CECache:
    """Cross-encoder logits cached per (qid, docid) in a JSON file."""

    def __init__(self, path: Path, texts: dict):
        self.path, self.texts, self.model = path, texts, None
        self.cache = json.loads(path.read_text()) if path.exists() else {}

    def scorer(self, qid, qtext, cand_ids):
        def f(idx):
            need = [cand_ids[i] for i in idx if f"{qid}\t{cand_ids[i]}" not in self.cache]
            if need:
                if self.model is None:
                    import torch
                    from sentence_transformers import CrossEncoder
                    dev = "mps" if torch.backends.mps.is_available() else "cpu"
                    self.model = CrossEncoder(CE_MODEL, max_length=512, device=dev)
                    self.model.activation_fct = torch.nn.Identity()        # raw logits; sigmoid applied in A
                logits = self.model.predict([(qtext, self.texts[d]) for d in need], batch_size=64,
                                            show_progress_bar=False)
                for d, s in zip(need, np.asarray(logits).reshape(-1)):
                    self.cache[f"{qid}\t{d}"] = float(s)
            return np.array([self.cache[f"{qid}\t{cand_ids[i]}"] for i in idx])
        return f

    def save(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self.cache))


def scored_docs(run):
    """run = list of (qid, cand_ids array, scores array) → ir_measures ScoredDoc generator (memory-light)."""
    import ir_measures
    for q, cand, sc in run:
        for d, s in zip(cand.tolist(), sc.tolist()):
            yield ir_measures.ScoredDoc(q, d, s)


def evaluate(runs: dict, qrels_key: str, rel: int):
    """rel = minimum grade counted as relevant for AP / RR / Recall: 2 on TREC DL (2CR -l 2), 1 on BEIR."""
    import ir_measures
    from ir_measures import nDCG, AP, RR, R
    from pyserini.search import get_qrels_file
    qrels = list(ir_measures.read_trec_qrels(get_qrels_file(qrels_key)))
    labels = {"nDCG@10": nDCG @ 10, "AP": AP(rel=rel), "RR@10": RR(rel=rel) @ 10,
              "R@100": R(rel=rel) @ 100, "R@1000": R(rel=rel) @ 1000}
    out, perq = {}, {}
    for name, run in runs.items():
        agg = ir_measures.calc_aggregate(list(labels.values()), qrels, scored_docs(run))
        out[name] = {lab: agg[m] for lab, m in labels.items()}
        perq[name] = {}
        for m in ir_measures.iter_calc([nDCG @ 10], qrels, scored_docs(run)):
            perq[name][m.query_id] = m.value
    return out, perq, qrels


def consensus_table(pools_meta, qrels, tau=0.8, rel_min=2):
    """V4: where do judged-relevant pool docs fall in the (BM25 high?, dense high?) 2x2 grid (paper Table 3)."""
    rel = {(q.query_id, q.doc_id) for q in qrels if q.relevance >= rel_min}
    grid = {"both": 0, "dense_only": 0, "bm25_only": 0, "neither": 0}
    for qid, cand, phi_s, phi_d in pools_meta:
        for d, s, dd in zip(cand, phi_s, phi_d):
            if (qid, d) in rel:
                key = "both" if (s > tau and dd > tau) else "dense_only" if dd > tau else "bm25_only" if s > tau else "neither"
                grid[key] += 1
    total = sum(grid.values())
    return {k: {"n": v, "frac": v / total if total else 0.0} for k, v in grid.items()} | {"total_relevant_in_pool": total}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--topics", required=True, help="dl19-passage | dl20-passage | beir:<dataset>")
    ap.add_argument("--k", type=int, default=1000)
    ap.add_argument("--no-ce", action="store_true")
    ap.add_argument("--encoder", default=None, help="Phase 1E: pool built with this encoder (runs/pools/<topic>.<enc>.k<k>.npz)")
    ap.add_argument("--cut", type=int, default=None, help="use only the BM25 top-N of each pool (paper's k = 500)")
    args = ap.parse_args()

    beir = args.topics.startswith("beir:")
    base = f"beir-{args.topics.split(':', 1)[1]}" if beir else args.topics
    qrels_key = f"beir-v1.0.0-{args.topics.split(':', 1)[1]}-test" if beir else args.topics
    rel_min = 1 if beir else 2
    pool_path = ROOT / "runs" / "pools" / f"{base}{'.' + args.encoder if args.encoder else ''}.k{args.k}.npz"
    tag = base + (f".{args.encoder}" if args.encoder else "") + (f".cut{args.cut}" if args.cut else "")
    texts_path = ROOT / "runs" / "pools" / f"{base}.k{args.k}.texts.json"         # texts + CE cache: per topic
    ce_cache = None if args.no_ce else CECache(ROOT / "runs" / "ce_cache" / f"{base}.json",
                                               json.loads(texts_path.read_text()))

    # runs[name] = [(qid, cand_ids, float32 scores), ...] — arrays, not dicts (SciDocs/ArguAna OOM'd with dicts)
    runs = {}
    def add(name, qid, cand, scores):
        runs.setdefault(name, []).append((qid, cand, np.asarray(scores, dtype=np.float32)))

    from scipy.stats import spearmanr
    meta, fallback, nseeds, seed_ids, rho = [], {"paper": 0, "code": 0}, [], {}, []
    p_paper = A.Params(rerank_depth=M)
    p_code = A.Params(rerank_depth=2 * CE_K)
    for qid, qtext, cand, bm25, rbm25, qv, dv in load_pools(pool_path):
        if args.cut:                                   # pools are stored in BM25 rank order
            cand, bm25, rbm25, dv = cand[:args.cut], bm25[:args.cut], rbm25[:args.cut], dv[:args.cut]
        dense = dv @ qv
        rrf = A.rrf([dense, bm25])
        rho.append(float(spearmanr(bm25, rbm25)[0]))
        add("bm25", qid, cand, bm25)
        add("rank_bm25", qid, cand, rbm25)
        add("dense", qid, cand, dense)
        add("rrf", qid, cand, rrf)
        ce = ce_cache.scorer(qid, qtext, cand) if ce_cache else None
        for variant, p in (("paper", p_paper), ("code", p_code)):
            for sp_name, sp in (("", bm25), ("-rb", rbm25)):
                out = A.agrerank(sp, qv, dv, variant=variant, p=p, ce=None)
                add(f"agrerank-{variant}{sp_name}", qid, cand, out.final)
                if sp_name == "":
                    fallback[variant] += int(out.seeds.fallback)
                    if variant == "paper":
                        nseeds.append(out.seeds.n_consensus)
                        seed_ids[qid] = [str(cand[i]) for i in out.seeds.idx]
                if ce:
                    out = A.agrerank(sp, qv, dv, variant=variant, p=p, ce=ce)
                    add(f"agrerank-{variant}{sp_name}+ce", qid, cand, out.final)
        if ce:
            add("bm25+ce", qid, cand, A.ce_on_top(bm25, M, ce))
            add("dense+ce", qid, cand, A.ce_on_top(dense, M, ce))
            add("rrf+ce", qid, cand, A.ce_on_top(rrf, M, ce))
            add("dense+ce-blend", qid, cand, A.ce_on_top(dense, M, ce, blend_gamma=0.5))
            add("rrf+ce-blend", qid, cand, A.ce_on_top(rrf, M, ce, blend_gamma=0.5))
        meta.append((qid, cand, A.percentile_paper(bm25), A.percentile_paper(dense)))
    if ce_cache:
        ce_cache.save()

    agg, perq, qrels = evaluate(runs, qrels_key, rel_min)
    rel = {(q.query_id, q.doc_id) for q in qrels if q.relevance >= rel_min}
    seed_prec = [np.mean([(q, d) in rel for d in ids]) for q, ids in seed_ids.items() if ids]
    report = {
        "topics": args.topics, "k": args.k, "n_queries": len(meta), "metrics": agg,
        "V4_consensus_table_tau0.8": consensus_table(meta, qrels, rel_min=rel_min), "rel_min": rel_min,
        "V5_fallback_queries": {**fallback, "n_queries": len(meta),
                                "consensus_seeds_median": float(np.median(nseeds)),
                                "consensus_seeds_min": int(np.min(nseeds))},
        "seed_precision_paper": float(np.mean(seed_prec)),
        "V2_spearman_pyserini_bm25_vs_rank_bm25": {"median": float(np.nanmedian(rho)), "mean": float(np.nanmean(rho)),
                                                   "frac_negative": float(np.mean(np.array(rho) < 0))},
    }
    res = ROOT / "results" / f"phase1c_{tag}.json"
    res.write_text(json.dumps(report, indent=2))
    (ROOT / "results" / f"phase1c_{tag}.perquery.json").write_text(json.dumps(perq))
    rundir = ROOT / "runs" / "phase1c"
    rundir.mkdir(parents=True, exist_ok=True)
    for name, run in runs.items():
        with open(rundir / f"{tag}.{name}.txt", "w") as f:
            for q, cand, sc in run:
                for r, i in enumerate(np.argsort(-sc, kind="stable")[:1000], 1):
                    f.write(f"{q} Q0 {cand[i]} {r} {sc[i]:.6f} {name}\n")

    print(f"{'system':28s} nDCG@10   AP     RR@10  R@100  R@1000   (rel >= {rel_min})")
    for name, m in agg.items():
        g = lambda k: m.get(k, float("nan"))  # noqa: E731
        print(f"{name:28s} {g('nDCG@10'):.4f}  {g('AP'):.4f}  {g('RR@10'):.4f}  {g('R@100'):.4f}  {g('R@1000'):.4f}")
    print(json.dumps({k: report[k] for k in ("V4_consensus_table_tau0.8", "V5_fallback_queries",
                                             "seed_precision_paper", "V2_spearman_pyserini_bm25_vs_rank_bm25")}, indent=1))
    print(f"saved {res}")


if __name__ == "__main__":
    main()
