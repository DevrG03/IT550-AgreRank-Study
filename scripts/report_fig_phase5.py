"""Figure for the course report: Phase 5 per-collection nDCG@10.  python scripts/report_fig_phase5.py"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
res = json.loads((ROOT / "results" / "phase5_calib.json").read_text())["collections"]
names = {"dl20-passage": "DL20", "beir-trec-covid": "TREC-COVID", "beir-webis-touche2020": "Touché",
         "beir-scifact": "SciFact", "beir-nfcorpus": "NFCorpus", "beir-fiqa": "FiQA", "beir-scidocs": "SciDocs",
         "beir-arguana": "ArguAna"}
systems = [("dense", "Dense only", "#bdbdbd"), ("fixed(DL19)", "Tuned on DL19 (labels)", "#7f7f7f"),
           ("qwen γ.7", "Fixed Qwen pipeline", "#6baed6"), ("syn-hard", "Ours: synthetic-query selection", "#08306b"),
           ("oracle", "Oracle (labels)", "#fdae6b")]
x = np.arange(len(names))
w = 0.16
fig, ax = plt.subplots(figsize=(9, 3.2))
for i, (k, lab, c) in enumerate(systems):
    ax.bar(x + (i - 2) * w, [res[n]["ndcg10"][k] for n in names], w, label=lab, color=c)
ax.set_xticks(x, list(names.values()))
ax.set_ylabel("nDCG@10")
ax.set_ylim(0, 1.12)
ax.spines[["top", "right"]].set_visible(False)
ax.legend(ncol=5, fontsize=7, frameon=False, loc="upper center")
fig.tight_layout()
fig.savefig(ROOT / "report" / "figs" / "phase5.pdf")
print("ok")
