"""Paired comparisons of Phase 1C systems (per-query nDCG@10): mean Δ, % change, paired t-test, W/T/L,
Holm–Bonferroni correction across the comparisons of one collection.

    python scripts/phase1c_compare.py dl19-passage dl20-passage beir-scifact ...
Writes results/phase1c_compare.json and prints a table per collection.
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import ttest_rel

ROOT = Path(__file__).resolve().parents[1]

# (system, baseline): the claims under test (V3) and the controls
PAIRS = [
    ("agrerank-code+ce", "dense+ce"), ("agrerank-code+ce", "rrf+ce"),
    ("agrerank-paper+ce", "dense+ce"), ("agrerank-paper+ce", "rrf+ce"),
    ("agrerank-paper+ce", "dense+ce-blend"),                       # V7: same interpolation for the baseline
    ("agrerank-paper", "dense"), ("agrerank-code", "dense"), ("agrerank-paper", "rrf"),
    ("rank_bm25", "bm25"),                                         # V2
]


def holm(pvals):
    order = np.argsort(pvals)
    adj = np.empty(len(pvals))
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(pvals) - rank) * pvals[i]))
        adj[i] = running
    return adj


def compare(tag):
    pq = json.loads((ROOT / "results" / f"phase1c_{tag}.perquery.json").read_text())
    rows = []
    for a, b in PAIRS:
        if a not in pq or b not in pq:
            continue
        qs = sorted(set(pq[a]) & set(pq[b]))
        x, y = np.array([pq[a][q] for q in qs]), np.array([pq[b][q] for q in qs])
        p = float(ttest_rel(x, y).pvalue) if np.any(x != y) else 1.0
        rows.append({"system": a, "baseline": b, "n": len(qs), "mean_sys": x.mean(), "mean_base": y.mean(),
                     "delta": x.mean() - y.mean(), "pct": (x.mean() / y.mean() - 1) * 100 if y.mean() else np.nan,
                     "p": p, "wins": int((x > y + 1e-9).sum()), "losses": int((x < y - 1e-9).sum())})
    for r, a in zip(rows, holm([r["p"] for r in rows])):
        r["p_holm"] = float(a)
    return rows


def main():
    out = {}
    for tag in sys.argv[1:]:
        rows = compare(tag)
        out[tag] = rows
        print(f"\n== {tag}")
        for r in rows:
            sig = "*" if r["p_holm"] < 0.05 else " "
            print(f"  {r['system']:20s} vs {r['baseline']:15s} {r['mean_sys']:.4f} vs {r['mean_base']:.4f}  "
                  f"Δ {r['delta']:+.4f} ({r['pct']:+.1f}%)  p {r['p']:.3f}  p_holm {r['p_holm']:.3f}{sig}  "
                  f"W/L {r['wins']}/{r['losses']} (n={r['n']})")
    dst = ROOT / "results" / "phase1c_compare.json"
    old = json.loads(dst.read_text()) if dst.exists() else {}
    dst.write_text(json.dumps({**old, **out}, indent=1, default=float))


if __name__ == "__main__":
    main()
