"""Phase 2a follow-up: is the strict agreement set (BM25 top-k ∩ dense top-k, or Φ>τ consensus) more precise than
the SAME NUMBER of top docs from one list? Per query with m = |set| > 0: P(set) vs P(bm25@m), P(dense@m), P(rrf@m).
Paired t over queries, Holm over the 3 baselines. Also: empty rate and mean size.

    python scripts/phase2a_size_matched.py → results/phase2a_size_matched.json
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
from phase2a_feedback_precision import K, datasets, qrels_for, read_run  # noqa: E402

SETS = [("intersect", k) for k in (5, 10, 20, 50)] + [("cons", t) for t in (0.98, 0.99)]
BASE = ["bm25", "dense", "rrf"]


def main():
    res = {}
    for name, qkey, rel_min, fbm, fde in datasets():
        bm, de, rel = read_run(fbm), read_run(fde), qrels_for(qkey, rel_min)
        qs = [q for q in bm if q in de and rel.get(q)]
        res[name] = {"n_queries": len(qs)}
        for kind, par in SETS:
            rows = defaultdict(list)
            sizes = []
            for q in qs:
                b, d = bm[q], de[q]
                rrf = defaultdict(float)
                for lst in (b, d):
                    for i, x in enumerate(lst):
                        rrf[x] += 1 / (61 + i)
                ro = sorted(rrf, key=lambda x: -rrf[x])
                if kind == "intersect":
                    sd = set(d[:par]); sb = set(b[:par])
                    s = [x for x in ro if x in sd and x in sb]
                else:                                   # Φ > τ in both lists = in the top (1−τ)(K−1)+1 of both
                    n = int((1 - par) * (K - 1)) + 1
                    sd = set(d[:n]); sb = set(b[:n])
                    s = [x for x in ro if x in sd and x in sb]
                sizes.append(len(s))
                if not s:
                    continue
                m = len(s)
                P = lambda L: sum(x in rel[q] for x in L) / len(L)  # noqa: E731
                rows["set"].append(P(s))
                for nm, L in (("bm25", b), ("dense", d), ("rrf", ro)):
                    rows[nm].append(P(L[:m]))
            a = np.array(rows["set"])
            r = {"empty": float(np.mean(np.array(sizes) == 0)), "mean_size": float(np.mean([x for x in sizes if x] or [0])),
                 "n_nonempty": len(a), "P_set": float(a.mean()) if len(a) else None}
            ps = []
            for nm in BASE:
                bb = np.array(rows[nm])
                p = float(ttest_rel(a, bb).pvalue) if len(a) > 1 and np.any(a != bb) else 1.0
                ps.append(p)
                r[nm] = {"P": float(bb.mean()) if len(bb) else None, "delta": float((a - bb).mean()) if len(a) else None,
                         "p": p, "wins": int((a > bb).sum()), "losses": int((a < bb).sum())}
            for nm, pa in zip(BASE, holm(np.array(ps))):
                r[nm]["p_holm"] = float(pa)
            res[name][f"{kind}@{par}"] = r
        print(name, flush=True)
    (ROOT / "results" / "phase2a_size_matched.json").write_text(json.dumps(res, indent=1))
    for kind, par in SETS:
        key = f"{kind}@{par}"
        print(f"\n### {key}: size-matched feedback precision (P_set vs top-m of each list; † Holm p<.05)")
        print("| collection | empty | mean m | P(set) | bm25@m | dense@m | rrf@m | Δ vs best |")
        print("|---|---|---|---|---|---|---|---|")
        for name, r in res.items():
            x = r[key]
            if not x["n_nonempty"]:
                continue
            cell = lambda nm: f"{x[nm]['P']:.3f}" + ("†" if x[nm]["p_holm"] < .05 else "")  # noqa: E731
            bb = max(BASE, key=lambda nm: x[nm]["P"])
            print(f"| {name} | {x['empty']:.2f} | {x['mean_size']:.1f} | {x['P_set']:.3f} | {cell('bm25')} | {cell('dense')} | "
                  f"{cell('rrf')} | {x[bb]['delta']:+.3f} vs {bb} ({x[bb]['wins']}/{x[bb]['losses']}) |")


if __name__ == "__main__":
    main()
