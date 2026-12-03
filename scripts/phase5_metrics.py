"""Extra metrics for the main Phase 5 systems (course report): nDCG@10, MRR@10, Recall@10, MAP@100.

    python scripts/phase5_metrics.py runs/kaggle_5/phase5      # needs results/phase5_calib.json → results/phase5_metrics.md

Binary metrics use relevance >= 2 on TREC DL and >= 1 on BEIR (as in the rest of the project). Configs are read from
results/phase5_calib.json, so the selected configs are exactly the ones reported there.
"""
import gzip
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from agreprf import calib as C  # noqa: E402

IN2D = ROOT / "kaggle" / "phase2d_input"
SYSTEMS = ["dense", "minilm γ1", "fixed(DL19)", "qwen γ.7", "syn-hard", "oracle"]


def binary(rel, thr):
    return {d for d, g in rel.items() if g >= thr}


def mrr10(ranked, pos):
    return next((1.0 / (i + 1) for i, d in enumerate(ranked[:10]) if d in pos), 0.0)


def recall(ranked, pos, k):
    return len(pos & set(ranked[:k])) / len(pos) if pos else 0.0


def ap(ranked, pos, k=100):
    hits, s = 0, 0.0
    for i, d in enumerate(ranked[:k]):
        if d in pos:
            hits += 1
            s += hits / (i + 1)
    return s / len(pos) if pos else 0.0


def main():
    run = Path(sys.argv[1])
    cal = json.loads((ROOT / "results" / "phase5_calib.json").read_text())["collections"]
    rows, means = [], {s: [] for s in SYSTEMS}
    for n, r in cal.items():
        with gzip.open(run / f"real_{n}.json.gz", "rt") as f:
            real = json.load(f)
        qrels = json.loads((IN2D / f"coll_{n}.json").read_text())["qrels"]
        thr = 2 if n.startswith("dl") else 1
        for s in SYSTEMS:
            cfg = tuple(r["config"][s])
            m = {"nDCG@10": [], "MRR@10": [], "R@10": [], "MAP@100": []}
            for q in sorted(real):
                rel = {d: int(g) for d, g in qrels[q].items()}
                pos = binary(rel, thr)
                ranked = C.order(real[q], cfg)
                m["nDCG@10"].append(C.ndcg10(ranked, rel))
                m["MRR@10"].append(mrr10(ranked, pos))
                m["R@10"].append(recall(ranked, pos, 10))
                m["MAP@100"].append(ap(ranked, pos))
            v = {k: float(np.mean(x)) for k, x in m.items()}
            rows.append((n, s, v))
            if n != "dl19-passage":
                means[s].append(v)
    md = ["# Phase 5 — all metrics for the main systems", "",
          "Binary relevance: >= 2 on TREC DL, >= 1 on BEIR. Means exclude DL19 (the labelled tuning set).", "",
          "| collection | system | nDCG@10 | MRR@10 | R@10 | MAP@100 |", "|---|---|---|---|---|---|"]
    md += [f"| {n} | {s} | " + " | ".join(f"{v[k]:.3f}" for k in v) + " |" for n, s, v in rows]
    md += ["", "## Mean over the 8 test collections", "", "| system | nDCG@10 | MRR@10 | R@10 | MAP@100 |",
           "|---|---|---|---|---|"]
    for s in SYSTEMS:
        md.append(f"| {s} | " + " | ".join(f"{np.mean([v[k] for v in means[s]]):.3f}"
                                           for k in ("nDCG@10", "MRR@10", "R@10", "MAP@100")) + " |")
    (ROOT / "results" / "phase5_metrics.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
