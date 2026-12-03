# Phase 3b/3c — System 1 (BGE → Qwen3-Reranker-0.6B) vs System 2 (RankZephyr-7B on top-20) and the cascade

Predictor directions chosen on dl19-passage: {'bd_ov20': 1, 's1_gap': 1, 's1_std': 1, 's1_dense_tau': 1} (+1: escalate high values first).

| collection | n | S1 | S2 (all queries) | Δ (p) | W/L | cascade @30 % : random / best predictor (which) / oracle | budget for 90 % of S2 gain: random / best / oracle |
|---|---|---|---|---|---|---|---|
| dl19-passage | 43 | 0.732 | 0.753 | +0.020 (0.182) | 21/16 | 0.738 / 0.742 (s1_std) / 0.771 | 100% / 50% / 10% |
| dl20-passage | 54 | 0.713 | 0.771 | +0.058 (0.000) | 34/13 | 0.730 / 0.734 (s1_dense_tau) / 0.771 | 100% / 80% / 30% |
| dl21-passage | 53 | 0.679 | 0.724 | +0.045 (0.004) | 33/15 | 0.692 / 0.701 (s1_std) / 0.730 | 100% / 90% / 20% |
| dl22-passage | 76 | 0.583 | 0.638 | +0.055 (0.000) | 51/19 | 0.600 / 0.591 (s1_gap) / 0.639 | 100% / 90% / 30% |
| beir-trec-covid | 50 | 0.873 | 0.904 | +0.031 (0.017) | 24/10 | 0.882 / 0.885 (s1_dense_tau) / 0.912 | 90% / 90% / 20% |
| beir-nfcorpus | 308 | 0.399 | 0.400 | +0.001 (0.831) | 84/67 | 0.399 / 0.403 (s1_std) / 0.420 | 90% / 20% / 10% |
| beir-fiqa | 648 | 0.450 | 0.450 | +0.000 (0.994) | 173/136 | 0.450 / 0.449 (s1_std) / 0.498 | 100% / 60% / 10% |
| beir-arguana | 1406 | 0.711 | 0.590 | -0.121 (0.000) | 101/489 | 0.675 / 0.686 (s1_gap) / 0.726 | – / – / – |
| beir-webis-touche2020 | 49 | 0.300 | 0.325 | +0.025 (0.188) | 26/17 | 0.308 / 0.329 (bd_ov20) / 0.352 | 90% / 30% / 10% |
| beir-scidocs | 1000 | 0.230 | 0.221 | -0.009 (0.005) | 249/264 | 0.227 / 0.227 (s1_gap) / 0.253 | – / – / – |
| beir-scifact | 300 | 0.782 | 0.782 | +0.000 (0.979) | 38/26 | 0.782 / 0.784 (s1_dense_tau) / 0.811 | 90% / 10% / 10% |

Best predictor per collection is picked in hindsight for display; the DL19-chosen directions are fixed.
Per-predictor curves (nDCG@10 at each budget) in results/phase3c_cascade.json.
