"""Phase 2a (RQ1 feasibility): does sparse–dense agreement pick MORE RELEVANT feedback documents than the usual
choices (BM25 top-k, dense top-k, RRF top-k)? If not, agreement-selected PRF (M1–M3) has nothing to build on.

Inputs: full-corpus top-1000 runs (not the BM25 pools), i.e. the setting a first-stage PRF method actually sees.
  DL19/20: Pyserini BM25 default + BGE-base full-corpus dense (Phase 1D, Kaggle).  BEIR: Pyserini bm25-flat + BGE-base faiss.
Percentile per list as AgreRank Eq. 1 over the top-K list (rank 1 → 1, rank K → 0); docs absent from a list → 0.

Feedback selectors (k = feedback-set size):
  bm25@k, dense@k, rrf@k                     usual choices (RM3 default / VPRF / Roitman fused-list PRF)
  agree-prod@k                               top-k by Φ_s·Φ_d (no threshold)
  agree-τ@k                                  {Φ_s>τ ∧ Φ_d>τ} by Φ_s·Φ_d, capped at k, filled from RRF if short (scope §2)
  agree-τ-strict@k                           same, no fill (variable size; empty sets dropped from P, counted in "empty")
  intersect@k                                in BM25 top-k AND dense top-k (variable size)
  agrerank-seeds                             the paper's seeds (τ .8, ≤15 by weight, RRF top-10 fallback if < 5)
Metrics per query: P = fraction of feedback docs relevant (rel ≥ 2 on DL, ≥ 1 on BEIR; unjudged = non-relevant),
zero = no relevant doc in the set (the case where PRF drifts). τ is chosen on DL19 (tuning set) only.

    python scripts/phase2a_feedback_precision.py   → results/phase2a_feedback_precision.json + tables on stdout
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import ttest_rel

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from phase1c_compare import holm  # noqa: E402

K = 1000
KS = [3, 5, 10, 20]
TAUS = [0.8, 0.9, 0.95, 0.98, 0.99]
BEIR = ["trec-covid", "nfcorpus", "fiqa", "arguana", "webis-touche2020", "scidocs", "scifact"]
BASE = ["bm25", "dense", "rrf"]


def datasets():
    p1b, p1d = ROOT / "runs" / "phase1b", ROOT / "runs" / "kaggle_phase1d" / "phase1d"
    for t in ("dl19-passage", "dl20-passage"):
        yield t, t, 2, p1b / f"run.msmarco-v1-passage.bm25-default.{t}.txt", p1d / f"run.dense-bge-base.{t}.txt"
    for b in BEIR:
        yield f"beir-{b}", f"beir-v1.0.0-{b}-test", 1, p1b / f"run.beir.bm25-flat.{b}.txt", \
            p1b / f"run.beir.bge-base-en-v1.5.faiss.{b}.txt"


def read_run(path):
    """TREC run → {qid: [docid, ...]} in rank order, top-K."""
    run = defaultdict(list)
    for line in open(path):
        q, _, d, r, s, *_ = line.split()
        run[q].append((int(r), d))
    return {q: [d for _, d in sorted(v)][:K] for q, v in run.items()}


def selectors(bm, de):
    """bm, de: ranked docid lists for one query → {name: [docids]} (ordered, possibly variable size)."""
    phi_s = {d: 1 - i / (K - 1) for i, d in enumerate(bm)}
    phi_d = {d: 1 - i / (K - 1) for i, d in enumerate(de)}
    rrf = defaultdict(float)
    for lst in (bm, de):
        for i, d in enumerate(lst):
            rrf[d] += 1 / (60 + i + 1)
    rrf_order = sorted(rrf, key=lambda d: -rrf[d])
    both = [d for d in phi_s if d in phi_d]
    prod = sorted(both, key=lambda d: -phi_s[d] * phi_d[d])
    out = {}
    for k in KS:
        out[f"bm25@{k}"], out[f"dense@{k}"], out[f"rrf@{k}"] = bm[:k], de[:k], rrf_order[:k]
        out[f"agree-prod@{k}"] = prod[:k]
        top_d = set(de[:k])
        out[f"intersect@{k}"] = [d for d in rrf_order if d in top_d and d in set(bm[:k])]
        for tau in TAUS:
            cons = [d for d in prod if phi_s[d] > tau and phi_d[d] > tau][:k]
            out[f"agree-{tau}-strict@{k}"] = cons
            out[f"agree-{tau}@{k}"] = cons + [d for d in rrf_order if d not in set(cons)][: k - len(cons)]
    cons = [d for d in prod if phi_s[d] > 0.8 and phi_d[d] > 0.8]
    out["agrerank-seeds"] = cons[:15] if len(cons) >= 5 else rrf_order[:10]
    return out


def qrels_for(key, rel_min):
    import ir_measures
    from pyserini.search import get_qrels_file
    rel = defaultdict(set)
    for q in ir_measures.read_trec_qrels(get_qrels_file(key)):
        if q.relevance >= rel_min:
            rel[q.query_id].add(q.doc_id)
    return rel


def main():
    res, perq_all = {}, {}
    for name, qkey, rel_min, fbm, fde in datasets():
        bm, de, rel = read_run(fbm), read_run(fde), qrels_for(qkey, rel_min)
        qs = [q for q in bm if q in de and rel.get(q)]                    # judged queries with ≥1 relevant
        perq = defaultdict(dict)
        for q in qs:
            for s, docs in selectors(bm[q], de[q]).items():
                perq[s][q] = (sum(d in rel[q] for d in docs) / len(docs)) if docs else np.nan
        summ = {}
        for s, v in perq.items():
            x = np.array([v[q] for q in qs])
            summ[s] = {"P": float(np.nanmean(x)), "zero": float(np.mean(x[~np.isnan(x)] == 0)),
                       "empty": float(np.mean(np.isnan(x)))}
        res[name] = {"n_queries": len(qs), "selectors": summ}
        perq_all[name] = {s: [perq[s][q] for q in qs] for s in perq}
        print(f"{name}: {len(qs)} queries", flush=True)

    # τ (and fill / no-fill) chosen on DL19 at k = 10 only; then frozen for every other collection
    cands = [f"agree-{t}@10" for t in TAUS] + ["agree-prod@10"]
    best = max(cands, key=lambda s: res["dl19-passage"]["selectors"][s]["P"])
    pick = best.rsplit("@", 1)[0]
    res["_tuned_on_dl19"] = {"selector": pick, "criterion": "max P@10 feedback precision"}

    # significance: picked agreement selector vs bm25/dense/rrf at each k (paired t over queries, Holm over 3)
    for name in perq_all:
        tests = {}
        for k in KS:
            a = np.array(perq_all[name][f"{pick}@{k}"])
            ps, rows = [], {}
            for b in BASE:
                bb = np.array(perq_all[name][f"{b}@{k}"])
                ok = ~np.isnan(a) & ~np.isnan(bb)
                p = float(ttest_rel(a[ok], bb[ok]).pvalue) if np.any(a[ok] != bb[ok]) else 1.0
                rows[b] = {"delta": float(np.mean(a[ok] - bb[ok])), "p": p,
                           "wins": int((a[ok] > bb[ok]).sum()), "losses": int((a[ok] < bb[ok]).sum())}
                ps.append(p)
            for b, pa in zip(BASE, holm(np.array(ps))):
                rows[b]["p_holm"] = float(pa)
            tests[k] = rows
        res[name]["tests_vs_baselines"] = tests

    out = ROOT / "results" / "phase2a_feedback_precision.json"
    out.write_text(json.dumps(res, indent=1))

    print(f"\nagreement selector tuned on DL19 (P@10): {pick}")
    for k in KS:
        show = [f"bm25@{k}", f"dense@{k}", f"rrf@{k}", f"intersect@{k}", f"agree-prod@{k}", f"agree-0.8@{k}",
                f"{pick}@{k}"]
        show = list(dict.fromkeys(show))
        print(f"\n### Feedback precision, k = {k}   (zero-relevant rate in brackets; † Holm p<.05 vs that baseline)")
        print("| collection | n | " + " | ".join(s.split("@")[0] for s in show) + f" | {pick} − best(bm25,dense,rrf) |")
        print("|" + "---|" * (len(show) + 3))
        for name, r in res.items():
            if name.startswith("_"):
                continue
            sel, t = r["selectors"], r["tests_vs_baselines"][k]
            bestb = max(BASE, key=lambda b: sel[f"{b}@{k}"]["P"])
            cells = []
            for s in show:
                c = f"{sel[s]['P']:.3f} ({sel[s]['zero']:.2f})"
                b = s.split("@")[0]
                if b in BASE and t[b]["p_holm"] < 0.05:
                    c += "†"
                cells.append(c)
            d = t[bestb]
            print(f"| {name} | {r['n_queries']} | " + " | ".join(cells)
                  + f" | {d['delta']:+.3f} vs {bestb} (p_holm {d['p_holm']:.2f}, {d['wins']}/{d['losses']}) |")
    print(f"\nsaved {out}")


if __name__ == "__main__":
    main()
