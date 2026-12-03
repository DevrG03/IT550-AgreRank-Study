"""Phase 4 evaluation: approximate FAISS indexes vs exact search (kaggle/phase4_ann.py outputs).

Per collection and index variant: nDCG@10 of Dense, Dense+CE (CE only, top-200), Dense+CE-blend (Eq. 6),
AgreRank (re-query of the same index, gated), AgreRank+CE (Eq. 6), VPRF; top-10 overlap with exact; ms/query
(exact = torch brute force on GPU, ANN = FAISS on CPU); index size. † = Holm p<.05 vs exact (paired t-test,
Holm within collection × system). Summary: mean Δ vs exact over collections, and AgreRank+CE − Dense+CE-blend
per variant (does an ANN index change the AgreRank comparison?).

    python scripts/phase4_eval.py runs/kaggle_4/phase4 runs/kaggle_4c/phase4c → results/phase4_ann.{md,json}
(several run dirs are merged per collection; later dirs override variants with the same label)
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import ttest_rel

ROOT = Path(__file__).resolve().parents[1]
SYS = [("dense", "Dense"), ("dense_refine", "D-ref"), ("dense_ce", "D+CE"), ("dense_ce_blend", "D+CE-bl"),
       ("dense_refine_ce_blend", "D-ref+bl"), ("agre", "AgreRank"), ("agre_ce", "Agre+CE"), ("vprf", "VPRF")]
# D-ref = the ANN top-200 re-scored with the exact vectors (control for AgreRank's exact-vector gate); only in run c
ORDER = ["dl19-passage", "dl20-passage", "beir-trec-covid", "beir-nfcorpus", "beir-fiqa", "beir-arguana",
         "beir-webis-touche2020", "beir-scidocs", "beir-scifact"]


def holm(ps):
    ps = np.asarray(ps, dtype=float)
    o = np.argsort(ps)
    adj = np.empty(len(ps))
    run = 0.0
    for r, i in enumerate(o):
        run = max(run, min(1.0, (len(ps) - r) * ps[i]))
        adj[i] = run
    return adj


def pval(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return float(ttest_rel(a, b).pvalue) if np.any(a != b) else 1.0


def main():
    dirs = [Path(x) for x in sys.argv[1:]] or [ROOT / "runs" / "kaggle_4" / "phase4", ROOT / "runs" / "kaggle_4c" / "phase4c"]
    files = {}
    for d in dirs:
        for f in sorted(d.glob("res_*.json")):
            r = json.loads(f.read_text())
            cur = files.setdefault(f.stem[4:], {"n": r["n"], "variants": {}, "build": {}})
            cur["variants"].update(r["variants"])
            cur["build"].update(r.get("build", {}))
    names = [n for n in ORDER if n in files] + [n for n in files if n not in ORDER]
    out, lines = {}, ["# Phase 4 — approximate FAISS indexes vs exact search (BGE-base, MiniLM CE, top-200)", "",
                      "nDCG@10. † Holm p<.05 vs exact (within collection × system). ov10 = top-10 overlap with exact. "
                      "ms/q: exact = torch on T4 GPU, others = FAISS on 4 CPU cores. Δ(A−bl) = AgreRank+CE − "
                      "Dense+CE-blend under the same index.", ""]
    summ = {}
    for name in names:
        V = files[name]["variants"]
        build = files[name].get("build", {})
        if "exact" not in V:
            continue
        ex = V["exact"]
        labs = [v for v in V if v != "exact"]
        sig = {}
        for key, _ in SYS:
            have = [v for v in labs if key in V[v] and key in ex]
            adj = holm([pval(V[v][key], ex[key]) for v in have]) if have else []
            for v, p in zip(have, adj):
                sig[(v, key)] = p < 0.05
        lines += [f"## {name} (n = {files[name]['n']})", "",
                  "| index | " + " | ".join(s for _, s in SYS) + " | Δ(A−bl) (p) | ov10 | ms/q | MB |",
                  "|---|" + "---|" * (len(SYS) + 4)]
        out[name] = {}
        for v in ["exact"] + labs:
            R = V[v]
            spec = v.split("@")[0]
            mb = build.get(spec, {}).get("bytes")
            cells = []
            for key, _ in SYS:
                if key not in R:
                    cells.append("–")
                    continue
                m = float(np.mean(R[key]))
                cells.append(f"{m:.3f}{'†' if sig.get((v, key)) else ''}")
            dab = float(np.mean(np.array(R["agre_ce"]) - np.array(R["dense_ce_blend"])))
            pab = pval(R["agre_ce"], R["dense_ce_blend"])
            lines.append(f"| {v} | " + " | ".join(cells) +
                         f" | {dab:+.4f} ({pab:.2f}) | {np.mean(R['overlap10_exact']):.3f} | {R['ms_per_query']:.2f} | "
                         f"{'' if mb is None else f'{mb / 1e6:.0f}'} |")
            out[name][v] = {**{k: float(np.mean(R[k])) for k, _ in SYS if k in R}, "agre_minus_blend": dab,
                            "p_agre_blend": pab,
                            "ov10": float(np.mean(R["overlap10_exact"])), "ms_q": R["ms_per_query"], "bytes": mb,
                            "sig_vs_exact": {k: bool(sig.get((v, k), False)) for k, _ in SYS}}
            if v != "exact":
                for k, _ in SYS:
                    if k in out[name][v] and k in out[name]["exact"]:
                        summ.setdefault(v, {}).setdefault(k, []).append(out[name][v][k] - out[name]["exact"][k])
                summ.setdefault(v, {})
                summ[v].setdefault("_colls", []).append(name)
        lines.append("")
    lines += ["## Summary: mean Δ nDCG@10 vs exact over the collections where the variant ran", "",
              "| index | n coll | " + " | ".join(s for _, s in SYS) + " | improved (any system, †) |",
              "|---|---|" + "---|" * (len(SYS) + 1)]
    for v, S in summ.items():
        better = [f"{c}:{k}" for c in S["_colls"] for k, _ in SYS
                  if out[c][v]["sig_vs_exact"].get(k) and out[c][v][k] > out[c]["exact"][k]]
        lines.append(f"| {v} | {len(S['_colls'])} | " + " | ".join(f"{np.mean(S[k]):+.4f}" if S.get(k) else "–"
                                                                     for k, _ in SYS) +
                     f" | {', '.join(better) or 'none'} |")
    (ROOT / "results" / "phase4_ann.json").write_text(json.dumps(out, indent=1))
    (ROOT / "results" / "phase4_ann.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
