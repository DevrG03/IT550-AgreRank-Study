"""Phase 3b/3c evaluation: System 1 (dense → Qwen3-Reranker-0.6B, z γ .7) vs System 2 (RankZephyr-7B listwise on the
System-1 top-20) and the System-1 → System-2 cascade that sends only "uncertain" queries to the LLM.

Escalation predictors (computed from System 1 only, no labels): bd_ov20 (BM25–dense top-20 overlap; low → escalate
if the sign says so), s1_gap (reranker top-1 − top-10 logit), s1_std, s1_dense_tau (Kendall τ reranker vs dense on
the top-100), random (expected = linear mix), oracle (escalate by realised S2 − S1 gain; upper bound).
The direction of each predictor is chosen on DL19 (protocol A); escalation budgets 0, 10, …, 100 % of queries.

    python scripts/phase3c_cascade.py [runs/kaggle_3b/phase3b] → results/phase3c_cascade.{json,md}
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import kendalltau, ttest_rel

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from phase1c_eval import load_pools  # noqa: E402
from phase2c_adaptive_gamma import COLL, ndcg10, qrels_graded, z  # noqa: E402
from phase3b_prepare_kaggle import GAMMA, LARGE, M, NAMES, S1  # noqa: E402

BUDGETS = [round(x, 1) for x in np.arange(0, 1.01, 0.1)]
PREDS = ["bd_ov20", "s1_gap", "s1_std", "s1_dense_tau"]


def collect(name, pool_file, qkey, perms):
    sc = json.loads((S1 / f"{name}.json").read_text())
    rels = qrels_graded(qkey)
    rows = []
    for qid, _qt, cand, bm25, _rb, qv, dv in load_pools(ROOT / "runs" / "pools" / pool_file):
        if not any(v > 0 for v in rels.get(qid, {}).values()) or qid not in perms:
            continue
        dense = dv @ qv
        top = np.argsort(-dense, kind="stable")[:M]
        lg = np.array([sc[f"{qid}\t{cand[i]}"] for i in top])
        f = GAMMA * z(lg) + (1 - GAMMA) * z(dense[top])
        s1 = [str(cand[top[i]]) for i in np.argsort(-f, kind="stable")]
        p = perms[qid]
        assert set(p) == set(s1[:len(p)]), qid
        s2 = p + s1[len(p):]
        srt = np.sort(lg)[::-1]
        bo, do = set(np.argsort(-bm25, kind="stable")[:20]), set(np.argsort(-dense, kind="stable")[:20])
        rows.append({"qid": qid, "s1": ndcg10(s1, rels[qid]), "s2": ndcg10(s2, rels[qid]),
                     "bd_ov20": len(bo & do) / 20, "s1_gap": float(srt[0] - srt[min(9, len(srt) - 1)]),
                     "s1_std": float(lg.std()), "s1_dense_tau": float(kendalltau(lg, dense[top])[0])})
    return rows


def cascade(rows, key, sign, budget):
    """Escalate the `budget` share of queries with the highest sign·predictor (most 'uncertain')."""
    n = len(rows)
    k = int(round(budget * n))
    if key == "oracle":
        order = np.argsort([-(r["s2"] - r["s1"]) for r in rows], kind="stable")
    else:
        order = np.argsort([-sign * r[key] for r in rows], kind="stable")
    esc = set(order[:k].tolist())
    return np.array([rows[i]["s2"] if i in esc else rows[i]["s1"] for i in range(n)])


def auc(rows, key, sign, budgets=BUDGETS):
    return float(np.mean([cascade(rows, key, sign, b).mean() for b in budgets]))


def main():
    d = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "runs" / "kaggle_3b" / "phase3b"
    data = {}
    dirs = [d] + [Path(x) for x in sys.argv[2:]]            # extra run dirs (e.g. the large-BEIR batches)
    for name, pool_file, qkey in COLL:
        f = next((x / f"perm_{name}.json" for x in dirs if (x / f"perm_{name}.json").exists()), d / "none")
        if name in NAMES + LARGE and f.exists():
            data[name] = collect(name, pool_file, qkey, json.loads(f.read_text()))
            print(name, len(data[name]), flush=True)
    dev = "dl19-passage" if "dl19-passage" in data else next(iter(data))
    signs = {p: max((1, -1), key=lambda s: auc(data[dev], p, s)) for p in PREDS}
    res = {"dev": dev, "signs": signs, "collections": {}}
    lines = ["# Phase 3b/3c — System 1 (BGE → Qwen3-Reranker-0.6B) vs System 2 (RankZephyr-7B on top-20) and the cascade",
             "", f"Predictor directions chosen on {dev}: {signs} (+1: escalate high values first).", "",
             "| collection | n | S1 | S2 (all queries) | Δ (p) | W/L | cascade @30 % : random / best predictor (which) "
             "/ oracle | budget for 90 % of S2 gain: random / best / oracle |", "|---|---|---|---|---|---|---|---|"]
    for name, rows in data.items():
        a, b = np.array([r["s1"] for r in rows]), np.array([r["s2"] for r in rows])
        p = float(ttest_rel(b, a).pvalue) if np.any(a != b) else 1.0
        curves = {k: [float(cascade(rows, k, signs.get(k, 1), x).mean()) for x in BUDGETS] for k in PREDS + ["oracle"]}
        curves["random"] = [float(a.mean() + x * (b.mean() - a.mean())) for x in BUDGETS]
        best = max(PREDS, key=lambda k: np.mean(curves[k]))
        gain = b.mean() - a.mean()

        def need(c):
            if gain <= 0:
                return "–"
            hit = [x for x, v in zip(BUDGETS, c) if v - a.mean() >= 0.9 * gain]
            return f"{int(hit[0] * 100)}%" if hit else ">100%"
        i30 = BUDGETS.index(0.3)
        res["collections"][name] = {"n": len(rows), "s1": float(a.mean()), "s2": float(b.mean()), "p": p,
                                    "wins": int((b > a).sum()), "losses": int((b < a).sum()), "curves": curves,
                                    "best_predictor": best}
        lines.append(f"| {name} | {len(rows)} | {a.mean():.3f} | {b.mean():.3f} | {gain:+.3f} ({p:.3f}) | "
                     f"{(b > a).sum()}/{(b < a).sum()} | {curves['random'][i30]:.3f} / {curves[best][i30]:.3f} ({best}) / "
                     f"{curves['oracle'][i30]:.3f} | {need(curves['random'])} / {need(curves[best])} / "
                     f"{need(curves['oracle'])} |")
    lines += ["", "Best predictor per collection is picked in hindsight for display; the DL19-chosen directions are fixed.",
              "Per-predictor curves (nDCG@10 at each budget) in results/phase3c_cascade.json."]
    (ROOT / "results" / "phase3c_cascade.json").write_text(json.dumps(res, indent=1))
    (ROOT / "results" / "phase3c_cascade.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
