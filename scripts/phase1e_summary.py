"""Phase 1E summary: does the AgreRank gain survive stronger open encoders and the paper's own topics (DL21/22)?

For every (topic, encoder): nDCG@10 of the key systems, and AgreRank-paper+CE against each CE baseline
(paired t-test over queries, Holm-corrected over the comparisons within one pool; wins/losses per query).

    python scripts/phase1e_summary.py   → results/phase1e_summary.json + markdown table on stdout
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import ttest_rel

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from phase1c_compare import holm  # noqa: E402

TOPICS = ["dl19-passage", "dl20-passage", "dl21-passage", "dl22-passage"]
ENCS = ["bge-base", "bge-large", "gte-large", "stella-400m", "qwen3-4b"]
SHOW = ["bm25", "dense", "rrf", "agrerank-paper", "bm25+ce", "dense+ce", "rrf+ce", "dense+ce-blend", "agrerank-paper+ce"]
REF = "agrerank-paper+ce"
VS = ["dense+ce", "rrf+ce", "bm25+ce", "dense+ce-blend"]


def tag_for(topic, enc):
    if enc == "bge-base" and topic in ("dl19-passage", "dl20-passage"):
        return topic                                          # Phase 1 pool (same model, built on the Mac)
    return f"{topic}.{enc}"


def one(tag):
    rf = ROOT / "results" / f"phase1c_{tag}.json"
    if not rf.exists():
        return None
    agg = json.loads(rf.read_text())["metrics"]
    pq = json.loads((ROOT / "results" / f"phase1c_{tag}.perquery.json").read_text())
    qs = sorted(pq[REF])
    a = np.array([pq[REF][q] for q in qs])
    tests, p = {}, []
    for s in VS:
        b = np.array([pq[s].get(q, 0.0) for q in qs])
        pv = float(ttest_rel(a, b).pvalue) if np.any(a != b) else 1.0
        p.append(pv)
        tests[s] = {"delta": float(a.mean() - b.mean()), "p": pv, "wins": int((a > b).sum()), "losses": int((a < b).sum())}
    for s, pa in zip(VS, holm(np.array(p))):
        tests[s]["p_holm"] = float(pa)
    return {"n_queries": len(qs), "ndcg10": {s: agg[s]["nDCG@10"] for s in SHOW}, "agrerank_ce_vs": tests}


def main():
    out = {}
    for t in TOPICS:
        for e in ENCS:
            r = one(tag_for(t, e))
            if r:
                out[f"{t}|{e}"] = r
    cut = one("dl22-passage.bge-large.cut500")
    if cut:
        out["dl22-passage|bge-large|cut500"] = cut
    (ROOT / "results" / "phase1e_summary.json").write_text(json.dumps(out, indent=1))

    short = {"agrerank-paper": "Agre", "agrerank-paper+ce": "Agre+CE", "dense+ce-blend": "D+CE-bl"}
    print("| topic | encoder | " + " | ".join(short.get(s, s) for s in SHOW) + " | Agre+CE − D+CE-bl (p_holm, W/L) | Agre+CE − D+CE (p_holm) |")
    print("|" + "---|" * (len(SHOW) + 4))
    for k, r in out.items():
        t, e, *c = k.split("|")
        n = r["ndcg10"]
        best = max(n.values())
        cells = [f"**{n[s]:.3f}**" if n[s] == best else f"{n[s]:.3f}" for s in SHOW]
        bl, d = r["agrerank_ce_vs"]["dense+ce-blend"], r["agrerank_ce_vs"]["dense+ce"]
        sig = lambda x: "†" if x["p_holm"] < 0.05 else ""  # noqa: E731
        print(f"| {t.replace('-passage', '').upper()} | {e}{' @500' if c else ''} | " + " | ".join(cells)
              + f" | {bl['delta']:+.3f}{sig(bl)} ({bl['p_holm']:.2f}, {bl['wins']}/{bl['losses']})"
              + f" | {d['delta']:+.3f}{sig(d)} ({d['p_holm']:.2f}) |")
    print("† = Holm-adjusted p < .05 (4 comparisons per pool)")


if __name__ == "__main__":
    main()
