"""Phase 2a, M4 feasibility: is query-level agreement a useful predictor of feedback quality (→ per-query PRF strength)?
Kendall τ (per collection) between a predictor and the target P(rrf@10) / P(dense@10) / P(bm25@10) = feedback precision.
Predictors: agreement overlap@10/20/50 (|BM25 top-k ∩ dense top-k|/k), RBO(p=.9), and standard post-retrieval QPP
baselines from the score lists: NQC-style std/|mean| of BM25 top-100 scores, dense top-1 score, dense top1−top10 gap.

    python scripts/phase2a_agreement_qpp.py → results/phase2a_agreement_qpp.json
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import kendalltau

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from phase2a_feedback_precision import datasets, qrels_for  # noqa: E402


def read_scored(path):
    run = defaultdict(list)
    for line in open(path):
        q, _, d, r, s, *_ = line.split()
        run[q].append((int(r), d, float(s)))
    return {q: sorted(v)[:1000] for q, v in run.items()}


def rbo(a, b, p=0.9, depth=100):
    sa, sb, s = set(), set(), 0.0
    for i in range(depth):
        sa.add(a[i]); sb.add(b[i])
        s += p ** i * len(sa & sb) / (i + 1)
    return (1 - p) * s


def main():
    res = {}
    for name, qkey, rel_min, fbm, fde in datasets():
        bm, de, rel = read_scored(fbm), read_scored(fde), qrels_for(qkey, rel_min)
        qs = [q for q in bm if q in de and rel.get(q) and len(bm[q]) >= 100 and len(de[q]) >= 100]
        X, Y = defaultdict(list), defaultdict(list)
        for q in qs:
            b = [d for _, d, _ in bm[q]]; d = [x for _, x, _ in de[q]]
            bs = np.array([s for *_, s in bm[q][:100]]); ds = np.array([s for *_, s in de[q][:10]])
            for k in (10, 20, 50):
                X[f"overlap@{k}"].append(len(set(b[:k]) & set(d[:k])) / k)
            X["rbo.9"].append(rbo(b, d))
            X["nqc_bm25"].append(bs.std() / abs(bs.mean()))
            X["dense_top1"].append(ds[0])
            X["dense_gap1_10"].append(ds[0] - ds[-1])
            rrf = defaultdict(float)
            for lst in (b, d):
                for i, x in enumerate(lst):
                    rrf[x] += 1 / (61 + i)
            ro = sorted(rrf, key=lambda x: -rrf[x])
            for nm, L in (("rrf", ro), ("dense", d), ("bm25", b)):
                Y[f"P_{nm}@10"].append(sum(x in rel[q] for x in L[:10]) / 10)
            Y["dense_minus_bm25"].append(Y["P_dense@10"][-1] - Y["P_bm25@10"][-1])
        res[name] = {"n": len(qs), "tau": {y: {x: float(kendalltau(X[x], Y[y])[0]) for x in X} for y in Y}}
        print(name, flush=True)
    (ROOT / "results" / "phase2a_agreement_qpp.json").write_text(json.dumps(res, indent=1))
    preds = list(next(iter(res.values()))["tau"]["P_rrf@10"])
    for y in ("P_rrf@10", "P_dense@10", "dense_minus_bm25"):
        print(f"\n### Kendall τ: predictor vs {y}")
        print("| collection | n | " + " | ".join(preds) + " |")
        print("|" + "---|" * (len(preds) + 2))
        for name, r in res.items():
            print(f"| {name} | {r['n']} | " + " | ".join(f"{r['tau'][y][p]:+.2f}" for p in preds) + " |")
        print("| **mean** | | " + " | ".join(f"**{np.mean([r['tau'][y][p] for r in res.values()]):+.2f}**" for p in preds) + " |")


if __name__ == "__main__":
    main()
