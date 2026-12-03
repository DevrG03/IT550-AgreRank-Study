"""Phase 2c: improving AgreRank's final stage (where all of its gain comes from, Phase 1 V7 / 1E).

Ideas 1 + 2 from the 2026-11-18 discussion, evaluated offline from cached CE logits (runs/ce_cache) on the BM25 pools:
  first stages  dense (→ Dense+CE-blend) | agrerank (paper stage 3 → AgreRank+CE) | rrf (→ RRF+CE-blend)
  fusion        sig   γ·σ(CE) + (1−γ)·Φ(first stage)            (paper Eq. 6, Φ = percentile over the pool)
                z     γ·z(CE) + (1−γ)·z(first stage)             (z-scores over the reranked top-M)
                wrrf  γ/(60+r_CE) + (1−γ)/(60+r_first)           (weighted rank fusion over the top-M)
  γ             grid 0, .1, …, 1  (γ = 1: CE only, γ = 0: first stage only); M = 200 as the paper.
Idea 1 — per-query γ(q) = clip(γ0 + s·(pct(x_q) − ½)), snapped to the grid, s sign free; predictors x_q:
  ce_fs_tau  Kendall τ between CE logits and first-stage scores on the top-M   (CE–retriever agreement, new)
  ce_fs_ov10 overlap of CE top-10 and first-stage top-10                       (CE–retriever agreement, new)
  bd_ov20    BM25–dense overlap@20 of the pool                                 (AgreRank's own agreement signal)
  ce_max / ce_gap / ce_std  CE confidence (top σ(CE), top1−top10 logit gap, std of logits)
  const      best fixed γ (and fusion) — the controller must beat this.
Every controller is applied to every first stage, so a gain that only comes from the blend shows up for Dense+CE
as well (the V7 fairness rule). Protocol A: tune on DL19, apply elsewhere. Protocol B: 5-fold CV per collection.
nDCG@10 (trec_eval gains, linear; negative grades → 0) computed in numpy; checked against ir_measures (--check).

    python scripts/phase2c_adaptive_gamma.py --check     # γ=.5 sig equals phase1c dense+ce-blend / agrerank+ce
    python scripts/phase2c_adaptive_gamma.py             → results/phase2c_adaptive_gamma.{json,md}
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import kendalltau, rankdata, ttest_rel

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from agreprf import agrerank as A  # noqa: E402
from phase1c_compare import holm  # noqa: E402
from phase1c_eval import load_pools  # noqa: E402

M = 200
CE_DIR = ROOT / "runs" / "ce_cache"          # phase 3a swaps in other rerankers' scores
GRID = [round(x, 1) for x in np.arange(0, 1.01, 0.1)]
FIRST = ["dense", "agrerank", "rrf"]
FUSION = ["sig", "z", "wrrf"]
SLOPES = [-2, -1.5, -1, -0.6, -0.3, 0, 0.3, 0.6, 1, 1.5, 2]
PREDS = ["const", "ce_fs_tau", "ce_fs_ov10", "bd_ov20", "ce_max", "ce_gap", "ce_std"]
COLL = [("dl19-passage", "dl19-passage.k1000.npz", "dl19-passage"),
        ("dl20-passage", "dl20-passage.k1000.npz", "dl20-passage"),
        ("dl21-passage", "dl21-passage.bge-base.k1000.npz", "dl21-passage"),
        ("dl22-passage", "dl22-passage.bge-base.k1000.npz", "dl22-passage")] + \
       [(f"beir-{b}", f"beir-{b}.k1000.npz", f"beir-v1.0.0-{b}-test") for b in
        ["trec-covid", "nfcorpus", "fiqa", "arguana", "webis-touche2020", "scidocs", "scifact"]]


def qrels_graded(key):
    import ir_measures
    from pyserini.search import get_qrels_file
    q = defaultdict(dict)
    for r in ir_measures.read_trec_qrels(get_qrels_file(key)):
        q[r.query_id][r.doc_id] = max(r.relevance, 0)
    return q


def ndcg10(order_ids, rel):
    g = np.array([rel.get(d, 0) for d in order_ids[:10]], dtype=float)
    disc = 1 / np.log2(np.arange(2, 12))
    ideal = np.sort(np.array(list(rel.values()), dtype=float))[::-1][:10]
    idcg = (ideal * disc[:len(ideal)]).sum()
    return float((g * disc[:len(g)]).sum() / idcg) if idcg > 0 else 0.0


def z(x):
    s = x.std()
    return (x - x.mean()) / s if s > 1e-12 else x * 0


def fused(first, logits, fusion, gamma):
    """Scores for the top-M (first: first-stage scores of the top-M, already in the order of the full pool's Φ)."""
    if fusion == "sig":
        return gamma * A.sigmoid(logits) + (1 - gamma) * first
    if fusion == "z":
        return gamma * z(logits) + (1 - gamma) * z(first)
    r_ce, r_fs = rankdata(-logits, method="min"), rankdata(-first, method="min")
    return gamma / (60 + r_ce) + (1 - gamma) / (60 + r_fs)


def collect(name, pool_file, qkey):
    """Per query: nDCG@10 for every (first, fusion, γ) + predictor values. Returns dict of arrays."""
    ce = json.loads((CE_DIR / f"{name}.json").read_text())
    rels = qrels_graded(qkey)
    qids, table, feats, missing = [], defaultdict(list), defaultdict(list), 0
    for qid, qtext, cand, bm25, rbm25, qv, dv in load_pools(ROOT / "runs" / "pools" / pool_file):
        if not any(v > 0 for v in rels.get(qid, {}).values()):
            continue
        dense = dv @ qv
        firsts = {"dense": dense, "rrf": A.rrf([dense, bm25]),
                  "agrerank": A.agrerank(bm25, qv, dv, variant="paper", ce=None).final}
        rows = {}
        for fs, sc in firsts.items():
            top = np.argsort(-sc, kind="stable")[:M]
            keys = [f"{qid}\t{cand[i]}" for i in top]
            if any(k not in ce for k in keys):
                missing += 1
                break
            logits = np.array([ce[k] for k in keys])
            phi_top = A.percentile_paper(sc)[top]
            ids = [str(cand[i]) for i in top]
            for fu in FUSION:
                base = phi_top if fu == "sig" else sc[top]
                for g in GRID:
                    f = fused(base, logits, fu, g)
                    rows[(fs, fu, g)] = ndcg10([ids[i] for i in np.argsort(-f, kind="stable")], rels[qid])
            rows[("feat", fs)] = (float(kendalltau(logits, sc[top])[0]) if len(top) > 1 else 0.0,
                                  len(set(np.argsort(-logits)[:10]) & set(range(10))) / 10,
                                  float(A.sigmoid(logits).max()), float(np.sort(logits)[::-1][0] - np.sort(logits)[::-1][min(9, len(logits) - 1)]),
                                  float(logits.std()))
        else:
            qids.append(qid)
            for k, v in rows.items():
                if k[0] != "feat":
                    table[k].append(v)
            bo = np.argsort(-bm25, kind="stable")[:20]; do = np.argsort(-dense, kind="stable")[:20]
            for fs in FIRST:
                t, ov, mx, gap, sd = rows[("feat", fs)]
                for nm, v in (("ce_fs_tau", t), ("ce_fs_ov10", ov), ("ce_max", mx), ("ce_gap", gap), ("ce_std", sd)):
                    feats[(fs, nm)].append(v)
                feats[(fs, "bd_ov20")].append(len(set(bo) & set(do)) / 20)
                feats[(fs, "const")].append(0.0)
    return {"qids": qids, "table": {k: np.array(v) for k, v in table.items()},
            "feats": {k: np.nan_to_num(np.array(v)) for k, v in feats.items()}, "missing_ce_queries": missing}


def policy(D, fs, fu, pred, g0, s):
    x = D["feats"][(fs, pred)]
    pct = (rankdata(x) - 1) / max(len(x) - 1, 1) if pred != "const" else np.full(len(x), 0.5)
    gam = np.round(np.clip(g0 + s * (pct - 0.5), 0, 1) * 10) / 10
    return np.array([D["table"][(fs, fu, round(float(g), 1))][i] for i, g in enumerate(gam)])


def fit(D, idx, fs, pred):
    best, arg = -1, None
    for fu in FUSION:
        for g0 in GRID:
            for s in (SLOPES if pred != "const" else [0]):
                v = policy(D, fs, fu, pred, g0, s)[idx].mean()
                if v > best + 1e-12:
                    best, arg = v, (fu, g0, s)
    return arg


def main():
    check = "--check" in sys.argv
    data = {}
    for name, pf, qk in (COLL[:1] + COLL[4:5] if check else COLL):
        data[name] = collect(name, pf, qk)
        print(f"{name}: {len(data[name]['qids'])} queries, {data[name]['missing_ce_queries']} skipped (CE missing)", flush=True)
    if check:
        for name in data:
            ref = json.loads((ROOT / "results" / f"phase1c_{name}.json").read_text())["metrics"]
            for fs, sysname in (("dense", "dense+ce-blend"), ("agrerank", "agrerank-paper+ce"), ("rrf", "rrf+ce-blend")):
                print(f"  {name} {sysname}: ours {data[name]['table'][(fs, 'sig', 0.5)].mean():.4f}  phase1c "
                      f"{ref[sysname]['nDCG@10']:.4f}")
        return

    res, rng = {"A_params": {}, "collections": {}}, np.random.default_rng(0)
    T = data["dl19-passage"]
    pA = {(fs, p): fit(T, np.arange(len(T["qids"])), fs, p) for fs in FIRST for p in PREDS}
    res["A_params"] = {f"{fs}|{p}": v for (fs, p), v in pA.items()}
    for name, D in data.items():
        n = len(D["qids"])
        o = {"n": n, "fixed": {}, "A": {}, "B": {}, "oracle": {}, "tests": {}}
        folds = np.array_split(rng.permutation(n), 5)
        for fs in FIRST:
            o["fixed"][f"{fs}|sig|0.5 (paper)"] = float(D["table"][(fs, "sig", 0.5)].mean())
            o["fixed"][f"{fs}|first-stage only"] = float(D["table"][(fs, "sig", 0.0)].mean())
            o["fixed"][f"{fs}|CE only"] = float(D["table"][(fs, "sig", 1.0)].mean())
            o["oracle"][fs] = float(np.max(np.stack([D["table"][(fs, fu, g)] for fu in FUSION for g in GRID]), 0).mean())
            perA, perB = {}, {}
            for p in PREDS:
                perA[p] = policy(D, fs, *pA[(fs, p)][:1], p, *pA[(fs, p)][1:])
                m = np.zeros(n)
                for f in folds:
                    tr = np.setdiff1d(np.arange(n), f)
                    fu, g0, s = fit(D, tr, fs, p)
                    m[f] = policy(D, fs, fu, p, g0, s)[f]
                perB[p] = m
            paper = D["table"][(fs, "sig", 0.5)]
            for proto, per in (("A", perA), ("B", perB)):
                o[proto][fs] = {p: float(v.mean()) for p, v in per.items()}
                comps = [p for p in PREDS if p != "const"]
                t = {}
                for p in comps:
                    a, b = per[p], per["const"]
                    t[p] = {"delta_vs_const": float((a - b).mean()),
                            "p": float(ttest_rel(a, b).pvalue) if np.any(a != b) else 1.0}
                for p, pa in zip(comps, holm(np.array([t[p]["p"] for p in comps]))):
                    t[p]["p_holm"] = float(pa)
                for p in PREDS:                                       # vs the paper's fixed γ = .5 sigmoid blend
                    a = per[p]
                    t.setdefault(p, {})["delta_vs_paper"] = float((a - paper).mean())
                    t[p]["p_vs_paper"] = float(ttest_rel(a, paper).pvalue) if np.any(a != paper) else 1.0
                o["tests"][f"{proto}|{fs}"] = t
        res["collections"][name] = o
    (ROOT / "results" / "phase2c_adaptive_gamma.json").write_text(json.dumps(res, indent=1, default=str))

    lines = ["# Phase 2c — adaptive / re-normalised CE blending (nDCG@10)", "",
             "Protocol A params tuned on DL19 (fusion, γ0, slope): " +
             ", ".join(f"{k}: {v}" for k, v in res["A_params"].items()), ""]
    for fs in FIRST:
        lines += [f"## first stage = {fs}", "",
                  "| collection | n | first only | CE only | paper γ=.5 | A const | A ce_fs_tau | B const | B ce_fs_tau | "
                  "B ce_fs_ov10 | B bd_ov20 | B ce_gap | oracle |", "|" + "---|" * 13]
        for name, o in res["collections"].items():
            tB, tA = o["tests"][f"B|{fs}"], o["tests"][f"A|{fs}"]
            c = lambda proto, p, t: f"{o[proto][fs][p]:.3f}" + ("†" if p != "const" and t[p]["p_holm"] < .05 else "")  # noqa: E731
            lines.append(f"| {name} | {o['n']} | {o['fixed'][f'{fs}|first-stage only']:.3f} | {o['fixed'][f'{fs}|CE only']:.3f} | "
                         f"{o['fixed'][f'{fs}|sig|0.5 (paper)']:.3f} | {c('A', 'const', tA)} | {c('A', 'ce_fs_tau', tA)} | "
                         f"{c('B', 'const', tB)} | {c('B', 'ce_fs_tau', tB)} | {c('B', 'ce_fs_ov10', tB)} | "
                         f"{c('B', 'bd_ov20', tB)} | {c('B', 'ce_gap', tB)} | {o['oracle'][fs]:.3f} |")
        lines.append("")
        for proto in ("A", "B"):
            for p in PREDS:
                ds = [o["tests"][f"{proto}|{fs}"][p]["delta_vs_paper"] for nm, o in res["collections"].items()
                      if not (proto == "A" and nm == "dl19-passage")]
                dc = [o["tests"][f"{proto}|{fs}"][p].get("delta_vs_const", 0) for nm, o in res["collections"].items()
                      if not (proto == "A" and nm == "dl19-passage")]
                lines.append(f"- {proto} {p:10s}: Δ vs paper γ=.5 {np.mean(ds):+.4f} (better on {sum(d > 0 for d in ds)}/{len(ds)}); "
                             f"Δ vs const {np.mean(dc):+.4f} (better on {sum(d > 0 for d in dc)}/{len(dc)})")
        lines.append("")
    lines.append("† = Holm-adjusted p < .05 vs `const` of the same protocol (6 predictors).")
    md = "\n".join(lines)
    (ROOT / "results" / "phase2c_adaptive_gamma.md").write_text(md)
    print(md)


if __name__ == "__main__":
    main()
