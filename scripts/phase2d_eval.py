"""Phase 2d evaluation (idea 3): CE-verified seeds + full-corpus dense re-query vs Dense+CE.

Inputs: runs/kaggle_2d/phase2d/{lists_<name>.json.gz, ce_<name>.json, log.json} (Kaggle) + runs/ce_cache/<name>.json.
Systems (final ranking always by a CE-based score over a candidate set):
  dense                      full-corpus BGE-base, no CE
  D+CE@200 / D+CE@300        CE over the dense top-200 / top-300 (300 = CE-budget control for the PRF arms)
  <arm>                      CE over dense top-200 ∪ re-query top-200 (arm config chosen on DL19 by the notebook)
Final score: CE only, or a fusion with the first-stage score (dense q·d for D+CE, re-query q'·d for the arms),
fusion ∈ {sig, z, wrrf} × γ chosen on DL19 per system (as phase2c, protocol A).
Diagnostics: seed precision, recall@|cand| of the candidate set, new relevant docs found by the re-query.
Significance: paired t over queries, Holm over the arms, vs D+CE@300 (budget-matched) and vs D+CE@200.

    python scripts/phase2d_eval.py [runs/kaggle_2d/phase2d]     → results/phase2d_ceprf.{json,md}
"""
import gzip
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import rankdata, ttest_rel

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from agreprf import ceprf as P  # noqa: E402
from phase1c_compare import holm  # noqa: E402

GRID = [round(x, 1) for x in np.arange(0, 1.01, 0.1)]
FUSIONS = [("ce", 1.0)] + [(f, g) for f in ("sig", "z", "wrrf") for g in GRID[:-1]]
DEV = "dl19-passage"
QRELS = {"dl19-passage": "dl19-passage", "dl20-passage": "dl20-passage"}


def qrels(name):
    import ir_measures
    from pyserini.search import get_qrels_file
    key = QRELS.get(name, f"beir-v1.0.0-{name[5:]}-test")
    q = defaultdict(dict)
    for r in ir_measures.read_trec_qrels(get_qrels_file(key)):
        q[r.query_id][r.doc_id] = max(int(r.relevance), 0)
    return q


def z(x):
    s = x.std()
    return (x - x.mean()) / s if s > 1e-12 else x * 0


def fuse(logits, first, fusion, g):
    if fusion == "ce":
        return logits
    if fusion == "sig":
        phi = (rankdata(first) - 1) / max(len(first) - 1, 1)
        return g / (1 + np.exp(-logits)) + (1 - g) * phi
    if fusion == "z":
        return g * z(logits) + (1 - g) * z(first)
    return g / (60 + rankdata(-logits, method="min")) + (1 - g) / (60 + rankdata(-first, method="min"))


def load(d, name):
    with gzip.open(d / f"lists_{name}.json.gz", "rt") as f:
        L = json.load(f)
    ce = json.loads((ROOT / "runs" / "ce_cache" / f"{name}.json").read_text())
    ce.update(json.loads((d / f"ce_{name}.json").read_text()))
    # ArguAna: queries are corpus documents; the full-corpus search returns the query itself (top-1 for 98 %).
    # Pyserini's official BEIR runs drop it, so we do too (added 2026-11-25 after the proofread).
    for q in L["qids"]:
        L["d0"][q] = [r for r in L["d0"][q] if str(r[0]) != str(q)]
        for per in L["union"].values():
            per[q] = [r for r in per[q] if str(r[0]) != str(q)]
    return L, ce


def candidates(L, ce):
    """{system: {qid: (docids, logits, first-stage scores)}}; docs without a CE logit (no text) are dropped."""
    out = defaultdict(dict)
    for q in L["qids"]:
        def pack(rows, col):
            rows = [r for r in rows if f"{q}\t{r[0]}" in ce]
            return ([r[0] for r in rows], np.array([ce[f"{q}\t{r[0]}"] for r in rows]),
                    np.array([r[col] for r in rows], dtype=float))
        out["D+CE@200"][q] = pack(L["d0"][q][:200], 1)
        out["D+CE@300"][q] = pack(L["d0"][q], 1)
        for cfg, per in L["union"].items():
            out[cfg][q] = pack(per[q], 2)
    return out


def per_query(cands, rel, fusion, g):
    v = []
    for q, (ids, lg, fs) in cands.items():
        s = fuse(lg, fs, fusion, g)
        v.append(P.ndcg10([ids[i] for i in np.argsort(-s, kind="stable")], rel[q]))
    return np.array(v)


def test(a, b):
    p = float(ttest_rel(a, b).pvalue) if np.any(a != b) else 1.0
    return {"delta": float((a - b).mean()), "p": p, "wins": int((a > b).sum()), "losses": int((a < b).sum())}


def main():
    d = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "runs" / "kaggle_2d" / "phase2d"
    log = json.loads((d / "log.json").read_text())
    sel = log["selected_on_dev"]
    names = [n for n in log["collections"]]
    res = {"selected_on_dev": sel, "collections": {}}
    arms = {f"{a} ({c.replace('|', ' ')})": c for a, c in sel.items()}
    arms["agre paper α=.65"] = "agre|a0.65"
    data = {}
    for name in names:
        L, ce = load(d, name)
        rel = qrels(name)
        L["qids"] = [q for q in L["qids"] if any(v > 0 for v in rel.get(q, {}).values())]
        data[name] = (L, candidates(L, ce), rel)
    # fusion per system chosen on DL19 (protocol A)
    systems = ["D+CE@200", "D+CE@300"] + list(arms.values())
    global DEV
    if DEV not in data:                                    # dry run: first (grid) collection is the dev set
        DEV = names[0]
    Ld, Cd, Rd = data[DEV]
    fus = {s: max(FUSIONS, key=lambda fg: per_query(Cd[s], Rd, *fg).mean()) for s in dict.fromkeys(systems)}
    res["fusion_on_dev"] = {s: list(v) for s, v in fus.items()}
    for name, (L, C, rel) in data.items():
        qs = L["qids"]
        o = {"n": len(qs), "ce_only": {}, "tuned": {}, "diag": {}}
        dense = np.array([P.ndcg10([r[0] for r in L["d0"][q]], rel[q]) for q in qs])
        o["dense"] = float(dense.mean())
        pq = {}
        for s in dict.fromkeys(systems):
            a = per_query(C[s], rel, "ce", 1.0); b = per_query(C[s], rel, *fus[s])
            o["ce_only"][s], o["tuned"][s] = float(a.mean()), float(b.mean())
            pq[s] = (a, b)
        for lab, cfg in arms.items():
            seeds = L["seeds"][cfg]
            sp = [np.mean([rel[q].get(x, 0) > 0 for x in seeds[q]]) if seeds[q] else np.nan for q in qs]
            nrel_d0 = [sum(rel[q].get(x, 0) > 0 for x in C["D+CE@200"][q][0]) for q in qs]
            nrel_un = [sum(rel[q].get(x, 0) > 0 for x in C[cfg][q][0]) for q in qs]
            o["diag"][lab] = {"seed_P": float(np.nanmean(sp)), "cand": float(np.mean([len(C[cfg][q][0]) for q in qs])),
                              "new_rel_per_q": float(np.mean(np.array(nrel_un) - np.array(nrel_d0))),
                              "q_with_new_rel": float(np.mean(np.array(nrel_un) > np.array(nrel_d0)))}
        o["diag"]["D+CE@300"] = {"new_rel_per_q": float(np.mean(
            [sum(rel[q].get(x, 0) > 0 for x in C["D+CE@300"][q][0]) - sum(rel[q].get(x, 0) > 0 for x in
                                                                          C["D+CE@200"][q][0]) for q in qs]))}
        tests = {}
        for mode, j in (("ce_only", 0), ("tuned", 1)):
            for ref in ("D+CE@300", "D+CE@200"):
                t = {lab: test(pq[cfg][j], pq[ref][j]) for lab, cfg in arms.items()}
                for lab, pa in zip(t, holm(np.array([x["p"] for x in t.values()]))):
                    t[lab]["p_holm"] = float(pa)
                tests[f"{mode} vs {ref}"] = t
            ce_lab = next(lab for lab in arms if lab.startswith("ce ("))
            ag_lab = "agre paper α=.65"
            tests[f"{mode} ce vs agre"] = test(pq[arms[ce_lab]][j], pq[arms[ag_lab]][j])
        o["tests"] = tests
        res["collections"][name] = o
    (ROOT / "results" / "phase2d_ceprf.json").write_text(json.dumps(res, indent=1))

    lines = ["# Phase 2d — idea 3: CE-verified seeds + full-corpus dense re-query", "",
             f"Configs chosen on DL19 (CE-only nDCG@10): {sel}", "",
             f"Fusion chosen on DL19 per system: {res['fusion_on_dev']}", ""]
    for mode in ("ce_only", "tuned"):
        lines += [f"## nDCG@10, final score = {'CE only' if mode == 'ce_only' else 'DL19-tuned fusion'}",
                  "† Holm p<.05 vs D+CE@300 (budget control), ‡ vs D+CE@200", "",
                  "| collection | n | dense | D+CE@200 | D+CE@300 | " + " | ".join(arms) + " |",
                  "|" + "---|" * (5 + len(arms))]
        for name, o in res["collections"].items():
            cells = []
            for lab, cfg in arms.items():
                c = f"{o[mode][cfg]:.3f}"
                t3, t2 = o["tests"][f"{mode} vs D+CE@300"][lab], o["tests"][f"{mode} vs D+CE@200"][lab]
                c += ("†" if t3["p_holm"] < .05 else "") + ("‡" if t2["p_holm"] < .05 else "")
                cells.append(c)
            lines.append(f"| {name} | {o['n']} | {o['dense']:.3f} | {o[mode]['D+CE@200']:.3f} | "
                         f"{o[mode]['D+CE@300']:.3f} | " + " | ".join(cells) + " |")
        ds = {lab: [o["tests"][f"{mode} vs D+CE@300"][lab]["delta"] for n, o in res["collections"].items() if n != DEV]
              for lab in arms}
        lines += ["", "Mean Δ vs D+CE@300 excluding DL19: " +
                  ", ".join(f"{lab} {np.mean(v):+.4f} ({sum(x > 0 for x in v)}/{len(v)} positive)"
                            for lab, v in ds.items()), ""]
    lines += ["## Diagnostics (seed precision; candidates; new relevant docs per query vs dense top-200)", "",
              "| collection | " + " | ".join(arms) + " | D+CE@300 new rel |", "|" + "---|" * (len(arms) + 2)]
    for name, o in res["collections"].items():
        lines.append(f"| {name} | " + " | ".join(
            f"P {o['diag'][lab]['seed_P']:.2f}, |C| {o['diag'][lab]['cand']:.0f}, +{o['diag'][lab]['new_rel_per_q']:.2f}"
            for lab in arms) + f" | +{o['diag']['D+CE@300']['new_rel_per_q']:.2f} |")
    (ROOT / "results" / "phase2d_ceprf.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
