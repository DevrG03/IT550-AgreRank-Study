"""Phase 1C / V6: pool-mode sensitivity sweeps (τ, α, β, max_seeds) and the component ablation (paper Table 5).

Paper variant, BM25 top-1000 pool, prebuilt-index vectors. One parameter varied at a time from the defaults
(τ .8, α .65, β .5, 15 seeds). Sweeps run without the CE (fast, CPU); the ablation is run with and without the CE
(CE logits cached in runs/ce_cache; misses are scored on MPS — run alone, never next to another MPS job).

    source scripts/env.sh
    python scripts/phase1c_sweep.py --topics dl19-passage [--no-ce]
"""
import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from agreprf import agrerank as A  # noqa: E402
from phase1c_eval import M, CECache, evaluate, load_pools  # noqa: E402
from phase1c_compare import holm  # noqa: E402

SWEEPS = {
    "tau": [0.5, 0.6, 0.7, 0.8, 0.9, 0.95],
    "alpha": [0.3, 0.5, 0.65, 0.8, 0.9, 1.0],      # α = 1 → no expansion (gated dense)
    "beta": [0.0, 0.25, 0.5, 0.75, 1.0],           # β = 1 → no gating
    "max_seeds": [3, 5, 10, 15, 30, 50],
}
# ablation name -> agrerank kwargs (paper Table 5 rows, plus "− expansion" = α 1)
ABLATION = {
    "full": {},
    "-consensus(RRF seeds)": {"use_consensus": False},
    "-weighting(uniform)": {"use_weights": False},
    "-gating": {"use_gating": False},
    "-expansion(alpha=1)": {"p": {"alpha": 1.0}},
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--topics", default="dl19-passage")
    ap.add_argument("--no-ce", action="store_true")
    args = ap.parse_args()
    tag, rel_min = args.topics, 2
    pool_path = ROOT / "runs" / "pools" / f"{tag}.k1000.npz"
    ce_cache = None if args.no_ce else CECache(ROOT / "runs" / "ce_cache" / f"{tag}.json",
                                               json.loads(pool_path.with_suffix(".texts.json").read_text()))
    base = A.Params(rerank_depth=M)
    runs = {}

    def add(name, qid, cand, scores):
        runs.setdefault(name, []).append((qid, cand, np.asarray(scores, dtype=np.float32)))

    for qid, qtext, cand, bm25, _rb, qv, dv in load_pools(pool_path):
        add("dense", qid, cand, dv @ qv)
        for par, vals in SWEEPS.items():
            for v in vals:
                out = A.agrerank(bm25, qv, dv, "paper", p=replace(base, **{par: v}))
                add(f"sweep:{par}={v}", qid, cand, out.final)
        ce = ce_cache.scorer(qid, qtext, cand) if ce_cache else None
        for name, kw in ABLATION.items():
            kw = dict(kw)
            p = replace(base, **kw.pop("p", {}))
            add(f"abl:{name}", qid, cand, A.agrerank(bm25, qv, dv, "paper", p=p, **kw).final)
            if ce:
                add(f"abl:{name}+ce", qid, cand, A.agrerank(bm25, qv, dv, "paper", p=p, ce=ce, **kw).final)
        if ce:
            add("abl:-agrerank(dense+ce-blend)+ce", qid, cand, A.ce_on_top(dv @ qv, M, ce, blend_gamma=0.5))
    if ce_cache:
        ce_cache.save()

    agg, perq, _ = evaluate(runs, tag, rel_min)

    def paired(a, b):
        qs = sorted(perq[a])
        x, y = np.array([perq[a][q] for q in qs]), np.array([perq[b][q] for q in qs])
        return float(stats.ttest_rel(x, y).pvalue), int((x > y).sum()), int((x < y).sum())

    report = {"topics": tag, "n_queries": len(perq["dense"]), "metrics": agg, "sweeps": {}, "ablation": {}}
    print(f"== {tag}  (nDCG@10 / R@1000; paper variant, pool mode)")
    for par, vals in SWEEPS.items():
        rows = {str(v): {k: agg[f"sweep:{par}={v}"][k] for k in ("nDCG@10", "AP", "R@1000")} for v in vals}
        report["sweeps"][par] = rows
        print(f"  {par:10s} " + "  ".join(f"{v}:{r['nDCG@10']:.4f}" for v, r in rows.items()))
    print(f"  {'dense':10s} {agg['dense']['nDCG@10']:.4f}")

    for suffix in ("", "+ce"):
        full = f"abl:full{suffix}"
        if full not in agg:
            continue
        names = [n for n in agg if n.startswith("abl:") and n.endswith(suffix) and n != full
                 and (suffix or not n.endswith("+ce"))]
        ps = [paired(n, full) for n in names]
        adj = holm([p for p, _, _ in ps])
        print(f"  ablation{suffix or ' (no CE)'}: full {agg[full]['nDCG@10']:.4f}")
        for n, (p, w, l), pa in zip(names, ps, adj):
            d = agg[n]["nDCG@10"] - agg[full]["nDCG@10"]
            report["ablation"][n] = {"nDCG@10": agg[n]["nDCG@10"], "delta_vs_full": d, "p": p, "p_holm": float(pa),
                                     "wins": w, "losses": l}
            print(f"    {n:40s} {agg[n]['nDCG@10']:.4f}  Δ {d:+.4f}  p {p:.3f}  p_holm {pa:.3f}{'*' if pa < .05 else ' '}"
                  f"  W/L {w}/{l}")
    res = ROOT / "results" / f"phase1c_sweep_{tag}.json"
    res.write_text(json.dumps(report, indent=2))
    print(f"saved {res}")


if __name__ == "__main__":
    main()
