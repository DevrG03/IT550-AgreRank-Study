"""Phase 5 evaluation: does a label-free, per-collection choice of (reranker, depth M, fusion weight γ) work?

    python scripts/phase5_eval.py runs/kaggle_5/phase5            # → results/phase5_calib.{md,json}

For every collection the config is selected on the SYNTHETIC queries of its corpus (source document = only positive,
metric RR@10) and applied to the REAL queries (nDCG@10, qrels from kaggle/phase2d_input). Compared with:
  dense            first stage only
  paper-style      MiniLM, M = 100, γ = 1 (CE only) and γ = .5
  fixed(DL19)      the single config that is best on DL19 with labels, used everywhere (the earlier protocol)
  qwen fixed       Qwen3-Reranker-0.6B, M = 100, γ = .7 (Phase 3a's best fixed pipeline)
  oracle           best config per collection chosen WITH the real labels (upper bound, not a method)
Also: Spearman correlation between synthetic and real mean score over the whole grid (is the synthetic set a good
proxy?), and regret = oracle − selected.
"""
import gzip
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr, ttest_rel

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from agreprf import calib as C  # noqa: E402

IN2D = ROOT / "kaggle" / "phase2d_input"
DEV = "dl19-passage"
VARIANTS = ("std", "hard", "both")
MATCH = ("hard", "both")


def holm(ps):
    ps = np.asarray(ps, dtype=float)
    o = np.argsort(ps)
    adj, run = np.empty_like(ps), 0.0
    for r, i in enumerate(o):
        run = max(run, (len(ps) - r) * ps[i])
        adj[i] = min(run, 1.0)
    return adj


def load(p):
    with gzip.open(p, "rt") as f:
        return json.load(f)


def usable(queries, tags):
    """Rerankers that have scores for every query of this set."""
    return [t for t in tags if all(t in q["rer"] for q in queries.values())]


def main():
    run = Path(sys.argv[1])
    man = json.loads((IN2D / "manifest.json").read_text())
    key = {c["name"]: c["index"] for c in man["collections"]}
    names = [c["name"] for c in man["collections"] if (run / f"real_{c['name']}.json.gz").exists()]
    res = {}
    real_perf = {}
    for n in names:
        real = load(run / f"real_{n}.json.gz")
        qrels = json.loads((IN2D / f"coll_{n}.json").read_text())["qrels"]
        rels = {q: {d: int(g) for d, g in qrels[q].items()} for q in real}
        synp = run / f"syn_{key[n]}.json.gz"
        syn = load(synp) if synp.exists() else {}
        tags = [t for t in usable(real, ["minilm", "qwen"]) if not syn or t in usable(syn, ["minilm", "qwen"])]
        grid = C.grid(tags)
        pr = C.perf(real, rels, grid, C.ndcg10)
        real_perf[n] = pr
        r = {"n": len(real), "n_syn": len(syn), "rerankers": tags}
        if syn:
            r["variants"] = {}
            for var in VARIANTS:
                part = {s: v for s, v in syn.items() if var == "both" or v.get("style", "std") == var}
                if not part:
                    continue
                ps = C.perf(part, C.syn_rels(part), grid, C.rr10)
                sel, sel_se = C.select(ps, grid), C.select(ps, grid, se_rule=True)
                r["variants"][var] = dict(
                    n=len(part), selected=list(sel), selected_se=list(sel_se),
                    src_in_top100=float(np.mean([v["src"] in v["docs"] for v in part.values()])),
                    proxy_spearman=float(spearmanr([ps[c].mean() for c in grid], [pr[c].mean() for c in grid])[0]),
                    rr10_dense=float(ps[C.NONE].mean()), rr10_selected=float(ps[sel].mean()))
                if var in MATCH:
                    # label-free difficulty matching on the dense top-1 score (real queries: no labels used)
                    sids = sorted(part)
                    w = C.match_weights([part[x]["first"][0] for x in sids],
                                        [real[q]["first"][0] for q in sorted(real)])
                    pw = C.weighted(ps, w)
                    selm = C.select(pw, grid)
                    r["variants"][var + "+match"] = dict(
                        n=len(part), n_eff=float(w.sum() ** 2 / (w ** 2).sum()), selected=list(selm),
                        selected_se=list(selm), src_in_top100=r["variants"][var]["src_in_top100"],
                        proxy_spearman=float(spearmanr([pw[c].mean() for c in grid],
                                                       [pr[c].mean() for c in grid])[0]),
                        rr10_dense=float(pw[C.NONE].mean()), rr10_selected=float(pw[selm].mean()))
        res[n] = r
    # the fixed config tuned WITH labels on DL19 (earlier protocol), restricted to rerankers available everywhere
    common = [t for t in ["minilm", "qwen"] if all(t in res[n]["rerankers"] for n in names)]
    gridc = C.grid(common)
    fixed = max(gridc, key=lambda c: real_perf[DEV][c].mean()) if DEV in real_perf else None
    for n in names:
        pr, r = real_perf[n], res[n]
        grid = C.grid(r["rerankers"])
        orc = max(grid, key=lambda c: pr[c].mean())
        sys_ = {"dense": C.NONE, "oracle": orc}
        if "minilm" in r["rerankers"]:
            sys_["minilm γ1"] = ("minilm", 100, 1.0)
            sys_["minilm γ.5"] = ("minilm", 100, 0.5)
        if "qwen" in r["rerankers"]:
            sys_["qwen γ.7"] = ("qwen", 100, 0.7)
        if fixed:
            sys_["fixed(DL19)"] = fixed
        for var, v in r.get("variants", {}).items():
            sys_[f"syn-{var}"] = tuple(v["selected"])
            sys_[f"syn-{var} 1SE"] = tuple(v["selected_se"])
        r["ndcg10"] = {k: float(pr[c].mean()) for k, c in sys_.items()}
        r["config"] = {k: list(c) for k, c in sys_.items()}
        r["tests"] = {}
        for a in [k for k in sys_ if k.startswith("syn-")]:
            for b in ("fixed(DL19)", "dense", "minilm γ1", "qwen γ.7"):
                if b in sys_:
                    d = pr[sys_[a]] - pr[sys_[b]]
                    p = float(ttest_rel(pr[sys_[a]], pr[sys_[b]])[1]) if d.std() > 0 else 1.0
                    r["tests"][f"{a} vs {b}"] = {"delta": float(d.mean()), "p": p}
            r["regret_" + a] = r["ndcg10"]["oracle"] - r["ndcg10"][a]
    # Holm over collections, per comparison
    comps = sorted({k for n in names for k in res[n]["tests"]})
    for k in comps:
        ns = [n for n in names if k in res[n]["tests"]]
        for n, ph in zip(ns, holm([res[n]["tests"][k]["p"] for n in ns])):
            res[n]["tests"][k]["p_holm"] = float(ph)
    test = [n for n in names if n != DEV]
    cols = ["dense", "minilm γ1", "minilm γ.5", "qwen γ.7", "fixed(DL19)"] + \
        [f"syn-{v}{s}" for v in VARIANTS for s in ("", " 1SE")] + [f"syn-{v}+match" for v in MATCH] + ["oracle"]
    cols = [c for c in cols if any(c in res[n]["ndcg10"] for n in names)]
    md = ["# Phase 5 — label-free per-collection calibration (synthetic queries)", "",
          f"Run: {run}. Fixed config tuned with labels on {DEV}: {fixed}. † Holm p<.05 vs fixed(DL19).", "",
          "## nDCG@10 on the real queries", "", "| collection | n | " + " | ".join(cols) + " |",
          "|---|---|" + "---|" * len(cols)]
    for n in names:
        cells = []
        for c in cols:
            v = res[n]["ndcg10"].get(c)
            t = res[n]["tests"].get(f"{c} vs fixed(DL19)")
            cells.append("–" if v is None else f"{v:.3f}" + ("†" if t and t["p_holm"] < .05 else ""))
        md.append(f"| {n} | {res[n]['n']} | " + " | ".join(cells) + " |")
    means = {c: float(np.mean([res[n]["ndcg10"][c] for n in test if c in res[n]["ndcg10"]])) for c in cols}
    md.append(f"| **mean (excl. {DEV})** | | " + " | ".join(f"**{means[c]:.3f}**" for c in cols) + " |")
    md += ["", "## What was selected, and how good a proxy the synthetic queries are", "",
           "| collection | variant | syn n | dense RR@10 (syn) | selected (reranker, M, γ) | 1-SE rule | oracle | "
           "regret | proxy Spearman |", "|---|---|---|---|---|---|---|---|---|"]
    for n in names:
        r = res[n]
        for var, v in r.get("variants", {}).items():
            md.append(f"| {n} | {var} | {v['n']} | {v['rr10_dense']:.2f} | {tuple(v['selected'])} | "
                      f"{tuple(v['selected_se'])} | {tuple(r['config']['oracle'])} | "
                      f"{r['regret_syn-' + var]:.3f} | {v['proxy_spearman']:.2f} |")
    md += ["", "## Paired tests (Δ nDCG@10, Holm over collections)", ""]
    for k in comps:
        ds = [res[n]["tests"][k]["delta"] for n in test if k in res[n]["tests"]]
        sig = [(n, res[n]["tests"][k]["delta"]) for n in names
               if k in res[n]["tests"] and res[n]["tests"][k]["p_holm"] < .05]
        md.append(f"- **{k}**: mean Δ {np.mean(ds):+.4f} over {len(ds)} test collections "
                  f"({sum(d > 0 for d in ds)} positive); significant: "
                  + (", ".join(f"{n} {d:+.3f}" for n, d in sig) or "none"))
    out = ROOT / "results"
    (out / "phase5_calib.md").write_text("\n".join(md) + "\n")
    (out / "phase5_calib.json").write_text(json.dumps({"fixed_dl19": fixed, "means": means, "collections": res},
                                                      indent=1))
    print("\n".join(md))


if __name__ == "__main__":
    main()
