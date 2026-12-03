"""Phase 2b/4 analysis on the RM3 λ grid (results/phase2b/*.json): fixed-λ baselines vs per-query λ(q) controllers.

Controller: λ(q) = clip(λ0 + s · (pct(x_q) − ½), 0, 1), snapped to the grid {0, .1, …, .9, 1}, where x_q is a
per-query predictor and pct its percentile among the collection's queries (unsupervised; makes the map transferable
across collections whose feature scales differ). λ = 1 means "no expansion" (= BM25). s is free in sign: the
direction (more or less expansion when agreement is high) is learned, not assumed (scope M4).
Predictors: agreement overlap@k / RBO (ours) vs QPP baselines from the first-stage scores (NQC-style std/mean,
BM25 top-1, dense top-1) and a constant (= best fixed λ). Upper bound: per-query oracle λ.

Protocols (nDCG@10 is the tuning target):
  A  tune (source, λ0, s) on DL19, apply to every other collection           (scope §5)
  B  5-fold cross-validation inside each collection (same folds for every controller)

    python scripts/phase2b_m4.py      → results/phase2b_m4.json + tables
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import rankdata, ttest_rel

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from phase1c_compare import holm  # noqa: E402

GRID = [round(x, 1) for x in np.arange(0, 1.01, 0.1)]
SOURCES = ["bm25", "dense", "rrf"]
L0S = GRID
SLOPES = [-2, -1.5, -1, -0.6, -0.3, 0, 0.3, 0.6, 1, 1.5, 2]
PRED = {
    "const": lambda f: 0.0,
    "overlap@10": lambda f: f["overlap@10"],
    "overlap@20": lambda f: f["overlap@20"],
    "rbo.9": lambda f: f["rbo.9"],
    "nqc_bm25": lambda f: f["bm25_std100"] / abs(f["bm25_mean100"]),
    "bm25_top1": lambda f: f["bm25_top1"],
    "dense_top1": lambda f: f["dense_top1"],
}
ORDER = ["bm25|1.0"]


def load():
    data = {}
    for p in sorted((ROOT / "results" / "phase2b").glob("*.json")):
        d = json.loads(p.read_text())
        qids = d["qids"]
        tab = {}                                           # (source, λ) → array over queries (nDCG@10, AP)
        for k, v in d["perquery"].items():
            src, lam = k.split("|")
            if src in SOURCES or src in ("dense-only", "bm25u"):
                tab[(src, None if lam == "None" else float(lam))] = np.array([v[q] for q in qids])
        for s in SOURCES:
            tab[(s, 1.0)] = tab[("bm25", 1.0)]             # λ = 1: no expansion = BM25
        feats = {n: np.array([fn(d["features"][q]) for q in qids], dtype=float) for n, fn in PRED.items()}
        data[d["name"]] = {"qids": qids, "tab": tab, "feats": feats}
    return data


def policy(D, src, pred, l0, s):
    x = D["feats"][pred]
    pct = (rankdata(x) - 1) / max(len(x) - 1, 1) if pred != "const" else np.full(len(x), 0.5)
    lam = np.clip(l0 + s * (pct - 0.5), 0, 1)
    lam = np.round(lam * 10) / 10
    m = np.stack([D["tab"][(src, round(float(l), 1))][i] for i, l in enumerate(lam)])
    return m, lam                                          # m: (n_q, 4 metrics)


def fit(D, idx, pred, sources=SOURCES):
    best, arg = -1, None
    for src in sources:
        for l0 in L0S:
            for s in (SLOPES if pred != "const" else [0]):
                m, _ = policy(D, src, pred, l0, s)
                v = m[idx, 0].mean()
                if v > best + 1e-12:
                    best, arg = v, (src, l0, s)
    return arg


def oracle(D):
    keys = [(s, l) for s in SOURCES for l in GRID]
    stack = np.stack([D["tab"][k] for k in keys])          # (n_keys, n_q, 4)
    i = stack[:, :, 0].argmax(0)
    return stack[i, np.arange(stack.shape[1])]


def test(a, b):
    p = float(ttest_rel(a, b).pvalue) if np.any(a != b) else 1.0
    return {"delta": float((a - b).mean()), "p": p, "wins": int((a > b).sum()), "losses": int((a < b).sum())}


def main():
    data = load()
    res = {"protocolA_params": {}, "collections": {}}
    tune = data.get("dl19-passage")
    paramsA = {p: fit(tune, np.arange(len(tune["qids"])), p) for p in PRED} if tune else {}
    res["protocolA_params"] = paramsA
    rng = np.random.default_rng(0)
    for name, D in data.items():
        n = len(D["qids"])
        rows = {"BM25": D["tab"][("bm25", 1.0)], "dense": D["tab"][("dense-only", None)],
                "RM3 default (λ=.5)": D["tab"][("bm25", 0.5)], "oracle λ(q)": oracle(D)}
        for s in SOURCES:
            for l in GRID[:-1]:
                rows[f"_fixed {s} λ={l}"] = D["tab"][(s, l)]
        # protocol A
        for p, (src, l0, s) in paramsA.items():
            rows[f"A:{p}"] = policy(D, src, p, l0, s)[0]
        # protocol B: 5-fold CV
        folds = np.array_split(rng.permutation(n), 5)
        for p in PRED:
            m = np.zeros((n, 4))
            for f in folds:
                tr = np.setdiff1d(np.arange(n), f)
                src, l0, s = fit(D, tr, p)
                m[f] = policy(D, src, p, l0, s)[0][f]
            rows[f"B:{p}"] = m
        best_fixed = max((k for k in rows if k.startswith("_fixed")), key=lambda k: rows[k][:, 0].mean())
        out = {"n": n, "mean": {k: rows[k].mean(0).round(4).tolist() for k in rows if not k.startswith("_")},
               "best_fixed_in_hindsight": [best_fixed, rows[best_fixed].mean(0).round(4).tolist()]}
        tests = {}
        for proto in (("A", "B") if paramsA else ("B",)):
            ref = rows[f"{proto}:const"][:, 0]
            comps = [p for p in PRED if p != "const"]
            t = {p: test(rows[f"{proto}:{p}"][:, 0], ref) for p in comps}
            for p, pa in zip(comps, holm(np.array([t[p]["p"] for p in comps]))):
                t[p]["p_holm"] = float(pa)
            t["vs_BM25"] = {p: test(rows[f"{proto}:{p}"][:, 0], rows["BM25"][:, 0]) for p in PRED}
            tests[proto] = t
        out["tests_vs_const"] = tests
        res["collections"][name] = out
    (ROOT / "results" / "phase2b_m4.json").write_text(json.dumps(res, indent=1, default=str))

    print("Protocol A params tuned on DL19 (source, λ0, slope):", {k: v for k, v in paramsA.items()})
    show = ["BM25", "dense", "RM3 default (λ=.5)", "A:const", "A:overlap@20", "A:nqc_bm25", "B:const", "B:overlap@20",
            "B:rbo.9", "B:nqc_bm25", "B:dense_top1", "oracle λ(q)"]
    print("\nnDCG@10 (A = tuned on DL19, B = 5-fold CV; const = best fixed (source, λ); † Holm p<.05 vs const of same protocol)")
    print("| collection | n | " + " | ".join(show) + " |")
    print("|" + "---|" * (len(show) + 2))
    for name, o in res["collections"].items():
        cells = []
        for k in show:
            if k not in o["mean"]:
                cells.append("–"); continue
            c = f"{o['mean'][k][0]:.3f}"
            if ":" in k and not k.endswith("const"):
                proto, p = k.split(":")
                if o["tests_vs_const"][proto][p]["p_holm"] < 0.05:
                    c += "†"
            cells.append(c)
        print(f"| {name} | {o['n']} | " + " | ".join(cells) + " |")
    for proto in (("A", "B") if paramsA else ("B",)):
        for p in [x for x in PRED if x != "const"]:
            ds = [o["tests_vs_const"][proto][p]["delta"] for nm, o in res["collections"].items()
                  if not (proto == "A" and nm == "dl19-passage")]
            print(f"{proto}:{p:12s} mean Δ vs const {np.mean(ds):+.4f}  positive on {sum(d > 0 for d in ds)}/{len(ds)}")


if __name__ == "__main__":
    main()
