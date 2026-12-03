"""Paper figure: cascade curves (mean nDCG@10 vs share of queries escalated to RankZephyr) from
results/phase3c_cascade.json → paper/figs/cascade.pdf

    python scripts/paper_fig_cascade.py
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
R = json.loads((ROOT / "results" / "phase3c_cascade.json").read_text())
C = R["collections"]
B = np.arange(0, 101, 10)
SERIES = [("bd_ov20", "BM25–dense overlap@20", "#2a78d6", "o"), ("s1_gap", "logit gap top1–top10", "#eb6834", "s"),
          ("s1_std", "logit std", "#1baf7a", "^"), ("s1_dense_tau", "Kendall τ (CE, dense)", "#eda100", "D")]
PANELS = [("(a) 10 test collections", [n for n in C if n != "dl19-passage"]),
          ("(b) DL20–22 + TREC-COVID (LLM helps)", ["dl20-passage", "dl21-passage", "dl22-passage", "beir-trec-covid"])]

plt.rcParams.update({"font.size": 7, "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": .6,
                     "xtick.major.width": .6, "ytick.major.width": .6, "pdf.fonttype": 42})
fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.1))
for ax, (title, names) in zip(axes, PANELS):
    mean = lambda k: np.mean([C[n]["curves"][k] for n in names], axis=0)  # noqa: E731
    ax.plot(B, mean("oracle"), color="#555555", lw=1.2, ls=":", label="oracle")
    ax.plot(B, mean("random"), color="#9a9a9a", lw=1.6, ls="--", label="random")
    for k, lab, col, mk in SERIES:
        ax.plot(B, mean(k), color=col, lw=1.0, marker=mk, ms=3, mew=0, label=lab)
    ax.set_title(title, fontsize=7.5, loc="left")
    ax.set_xlabel("queries escalated to RankZephyr (%)")
    ax.grid(axis="y", color="#e5e5e5", lw=.5)
    ax.set_xticks(B[::2])
axes[0].set_ylabel("mean nDCG@10")
h, lab = axes[0].get_legend_handles_labels()
fig.legend(h, lab, loc="upper center", ncol=6, frameon=False, fontsize=6.5, bbox_to_anchor=(.5, 1.06))
fig.tight_layout(rect=(0, 0, 1, .92))
out = ROOT / "paper" / "figs" / "cascade.pdf"
fig.savefig(out, bbox_inches="tight", metadata={"CreationDate": None, "Creator": None, "Producer": None})
fig.savefig(out.with_suffix(".png"), dpi=200, bbox_inches="tight")
print(out)
