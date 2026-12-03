"""Phase 2c significance: DL19-tuned fixed fusion (protocol A const) vs the paper's γ=.5 sigmoid blend, per first
stage; and AgreRank vs Dense under the SAME tuned fusion (does AgreRank's first stage still add anything?).
Paired t over queries, Holm over collections (10, DL19 excluded as tuning set).

    python scripts/phase2c_sig.py → results/phase2c_sig.md
"""
import sys
from pathlib import Path

import numpy as np
from scipy.stats import ttest_rel

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from phase1c_compare import holm  # noqa: E402
from phase2c_adaptive_gamma import COLL, FIRST, collect, fit, policy  # noqa: E402


def main():
    data = {n: collect(n, pf, qk) for n, pf, qk in COLL}
    T = data["dl19-passage"]
    par = {fs: fit(T, np.arange(len(T["qids"])), fs, "const") for fs in FIRST}
    tuned = {n: {fs: policy(D, fs, par[fs][0], "const", par[fs][1], 0) for fs in FIRST} for n, D in data.items()}
    test = [n for n in data if n != "dl19-passage"]
    out = [f"DL19-tuned fixed fusion per first stage: {par}", ""]
    for fs in FIRST:
        rows, ps = [], []
        for n in test:
            a, b = tuned[n][fs], data[n]["table"][(fs, "sig", 0.5)]
            p = ttest_rel(a, b).pvalue if np.any(a != b) else 1.0
            rows.append((n, b.mean(), a.mean(), (a > b).sum(), (a < b).sum())); ps.append(p)
        out += [f"## {fs}: tuned fusion vs paper γ=.5", "| collection | paper γ=.5 | tuned | Δ | W/L | p_holm |", "|---|---|---|---|---|---|"]
        for (n, b, a, w, l), ph in zip(rows, holm(np.array(ps))):
            out.append(f"| {n} | {b:.3f} | {a:.3f} | {a - b:+.3f}{'†' if ph < .05 else ''} | {w}/{l} | {ph:.3f} |")
        out.append("")
    for x, y in (("agrerank", "dense"), ("agrerank", "rrf")):
        rows, ps = [], []
        for n in test:
            a, b = tuned[n][x], tuned[n][y]
            p = ttest_rel(a, b).pvalue if np.any(a != b) else 1.0
            rows.append((n, a.mean(), b.mean(), (a > b).sum(), (a < b).sum())); ps.append(p)
        out += [f"## {x} vs {y}, both with their DL19-tuned fusion", f"| collection | {x} | {y} | Δ | W/L | p_holm |",
                "|---|---|---|---|---|---|"]
        for (n, a, b, w, l), ph in zip(rows, holm(np.array(ps))):
            out.append(f"| {n} | {a:.3f} | {b:.3f} | {a - b:+.3f}{'†' if ph < .05 else ''} | {w}/{l} | {ph:.3f} |")
        out.append("")
    md = "\n".join(out)
    (ROOT / "results" / "phase2c_sig.md").write_text(md)
    print(md)


if __name__ == "__main__":
    main()
