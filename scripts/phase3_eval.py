"""Phase 3a evaluation: does AgreRank (or any fusion) still matter with a modern reranker?

For every reranker (MiniLM-L12 = the paper's, from runs/ce_cache; the rest from Kaggle runs/kaggle_3/phase3/<tag>/):
Phase 2c's offline evaluation on the BGE-base pools with rerank depth M = 100 (all systems), first stages
dense / RRF / AgreRank (paper stage 3), fusions sig/z/wrrf × γ (γ = 1 → reranker only).
Per reranker and first stage the fusion is tuned on DL19 (protocol A) and applied to the other collections.
Reported: paper setting (AgreRank, sig γ=.5), reranker-only on dense, tuned dense / RRF / AgreRank;
AgreRank vs Dense under their tuned fusions (paired t, Holm over collections).

    python scripts/phase3_eval.py [runs/kaggle_3/phase3]  → results/phase3a_rerankers.{md,json}
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import ttest_rel

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import phase2c_adaptive_gamma as P2  # noqa: E402
from phase1c_compare import holm  # noqa: E402

P2.M = 100
DEV = "dl19-passage"


def rerankers(kdir):
    out = {"minilm-l12 (paper)": ROOT / "runs" / "ce_cache"}
    if kdir.exists():
        for d in sorted(p for p in kdir.iterdir() if p.is_dir()):
            out[d.name] = d
    return out


def main():
    kdir = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "runs" / "kaggle_3" / "phase3"
    res, lines = {}, ["# Phase 3a — modern rerankers on the AgreRank pools (BGE-base, rerank depth 100)", "",
                      "nDCG@10. Paper = AgreRank + sigmoid blend γ=.5 (as published). RR-only = reranker on dense "
                      "top-100. Tuned = fusion chosen on DL19 per first stage. † Holm p<.05 AgreRank vs Dense "
                      "(both tuned).", ""]
    for tag, cdir in rerankers(kdir).items():
        P2.CE_DIR = cdir
        data = {}
        for n, pf, qk in P2.COLL:
            if (cdir / f"{n}.json").exists():
                D = P2.collect(n, pf, qk)
                if len(D["qids"]):
                    data[n] = D
        if DEV not in data:
            print("skip", tag, "(no DL19)"); continue
        T = data[DEV]
        par = {fs: P2.fit(T, np.arange(len(T["qids"])), fs, "const") for fs in P2.FIRST}
        tuned = {n: {fs: P2.policy(D, fs, par[fs][0], "const", par[fs][1], 0) for fs in P2.FIRST}
                 for n, D in data.items()}
        rows, ps = [], []
        for n, D in data.items():
            a, b = tuned[n]["agrerank"], tuned[n]["dense"]
            p = float(ttest_rel(a, b).pvalue) if np.any(a != b) else 1.0
            rows.append({"collection": n, "n": len(D["qids"]), "missing": D["missing_ce_queries"],
                         "paper": float(D["table"][("agrerank", "sig", 0.5)].mean()),
                         "rr_only": float(D["table"][("dense", "sig", 1.0)].mean()),
                         "dense_tuned": float(b.mean()), "rrf_tuned": float(tuned[n]["rrf"].mean()),
                         "agre_tuned": float(a.mean()), "p": p, "wins": int((a > b).sum()), "losses": int((a < b).sum())})
            ps.append(p if n != DEV else 1.0)
        for r, ph in zip(rows, holm(np.array(ps))):
            r["p_holm"] = float(ph)
        res[tag] = {"fusion_on_dl19": {k: [str(v[0]), float(v[1])] for k, v in par.items()}, "rows": rows}
        lines += [f"## {tag}", f"DL19-tuned fusion: {res[tag]['fusion_on_dl19']}", "",
                  "| collection | n | paper AgreRank (γ=.5) | RR-only | Dense tuned | RRF tuned | AgreRank tuned | W/L |",
                  "|---|---|---|---|---|---|---|---|"]
        for r in rows:
            lines.append(f"| {r['collection']} | {r['n']} | {r['paper']:.3f} | {r['rr_only']:.3f} | {r['dense_tuned']:.3f} | "
                         f"{r['rrf_tuned']:.3f} | {r['agre_tuned']:.3f}{'†' if r['p_holm'] < .05 else ''} | "
                         f"{r['wins']}/{r['losses']} |")
        test = [r for r in rows if r["collection"] != DEV]
        if test:
            m = {k: np.mean([r[k] for r in test]) for k in ("paper", "rr_only", "dense_tuned", "rrf_tuned", "agre_tuned")}
            lines.append(f"| **mean excl. DL19 ({len(test)})** | | {m['paper']:.3f} | {m['rr_only']:.3f} | "
                         f"{m['dense_tuned']:.3f} | {m['rrf_tuned']:.3f} | {m['agre_tuned']:.3f} | |")
        lines.append("")
    (ROOT / "results" / "phase3a_rerankers.json").write_text(json.dumps(res, indent=1))
    (ROOT / "results" / "phase3a_rerankers.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
