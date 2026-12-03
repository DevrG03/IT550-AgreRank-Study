# Phase 2d — idea 3: CE-verified seeds + full-corpus dense re-query

Configs chosen on DL19 (CE-only nDCG@10): {'vprf': 'vprf|k3|a0.5', 'agre': 'agre|a0.5', 'ce': 'ce|k3|a0.5', 'ce_agree': 'ce_agree|k3|a0.5'}

Fusion chosen on DL19 per system: {'D+CE@200': ['z', np.float64(0.8)], 'D+CE@300': ['wrrf', np.float64(0.6)], 'vprf|k3|a0.5': ['wrrf', np.float64(0.6)], 'agre|a0.5': ['wrrf', np.float64(0.7)], 'ce|k3|a0.5': ['z', np.float64(0.7)], 'ce_agree|k3|a0.5': ['z', np.float64(0.7)], 'agre|a0.65': ['wrrf', np.float64(0.7)]}

## nDCG@10, final score = CE only
† Holm p<.05 vs D+CE@300 (budget control), ‡ vs D+CE@200

| collection | n | dense | D+CE@200 | D+CE@300 | vprf (vprf k3 a0.5) | agre (agre a0.5) | ce (ce k3 a0.5) | ce_agree (ce_agree k3 a0.5) | agre paper α=.65 |
|---|---|---|---|---|---|---|---|---|---|
| dl19-passage | 43 | 0.702 | 0.752 | 0.754 | 0.754 | 0.754 | 0.756 | 0.754 | 0.754 |
| dl20-passage | 54 | 0.677 | 0.742 | 0.740 | 0.744 | 0.742 | 0.745 | 0.745 | 0.742 |
| beir-scifact | 300 | 0.741 | 0.686 | 0.685 | 0.687 | 0.689 | 0.687 | 0.689 | 0.687 |
| beir-nfcorpus | 308 | 0.385 | 0.329 | 0.321 | 0.323‡ | 0.322‡ | 0.322‡ | 0.322‡ | 0.324†‡ |
| beir-arguana | 1406 | 0.638 | 0.303 | 0.293 | 0.301†‡ | 0.301†‡ | 0.298†‡ | 0.297†‡ | 0.302†‡ |
| beir-fiqa | 648 | 0.406 | 0.376 | 0.374 | 0.375 | 0.375 | 0.375 | 0.375 | 0.376 |
| beir-scidocs | 1000 | 0.217 | 0.174 | 0.172 | 0.173† | 0.173‡ | 0.172‡ | 0.172‡ | 0.173 |
| beir-trec-covid | 50 | 0.780 | 0.774 | 0.762 | 0.773 | 0.772 | 0.768 | 0.772 | 0.774 |
| beir-webis-touche2020 | 49 | 0.257 | 0.264 | 0.260 | 0.262 | 0.264 | 0.261 | 0.261 | 0.262 |

Mean Δ vs D+CE@300 excluding DL19: vprf (vprf k3 a0.5) +0.0037 (8/8 positive), agre (agre a0.5) +0.0040 (8/8 positive), ce (ce k3 a0.5) +0.0027 (8/8 positive), ce_agree (ce_agree k3 a0.5) +0.0032 (8/8 positive), agre paper α=.65 +0.0041 (8/8 positive)

## nDCG@10, final score = DL19-tuned fusion
† Holm p<.05 vs D+CE@300 (budget control), ‡ vs D+CE@200

| collection | n | dense | D+CE@200 | D+CE@300 | vprf (vprf k3 a0.5) | agre (agre a0.5) | ce (ce k3 a0.5) | ce_agree (ce_agree k3 a0.5) | agre paper α=.65 |
|---|---|---|---|---|---|---|---|---|---|
| dl19-passage | 43 | 0.702 | 0.769 | 0.768 | 0.766 | 0.770 | 0.775 | 0.766 | 0.774 |
| dl20-passage | 54 | 0.677 | 0.746 | 0.747 | 0.756 | 0.745 | 0.758 | 0.752 | 0.751 |
| beir-scifact | 300 | 0.741 | 0.719 | 0.722 | 0.726 | 0.721 | 0.714 | 0.718 | 0.719 |
| beir-nfcorpus | 308 | 0.385 | 0.362 | 0.375 | 0.376‡ | 0.360† | 0.351†‡ | 0.360† | 0.366† |
| beir-arguana | 1406 | 0.638 | 0.422 | 0.445 | 0.452†‡ | 0.420† | 0.419† | 0.407†‡ | 0.421† |
| beir-fiqa | 648 | 0.406 | 0.412 | 0.411 | 0.410 | 0.401‡ | 0.402‡ | 0.400‡ | 0.401†‡ |
| beir-scidocs | 1000 | 0.217 | 0.199 | 0.205 | 0.210†‡ | 0.195† | 0.198† | 0.197† | 0.197† |
| beir-trec-covid | 50 | 0.780 | 0.818 | 0.822 | 0.838 | 0.837 | 0.824 | 0.823 | 0.838 |
| beir-webis-touche2020 | 49 | 0.257 | 0.274 | 0.274 | 0.267 | 0.272 | 0.262 | 0.270 | 0.274 |

Mean Δ vs D+CE@300 excluding DL19: vprf (vprf k3 a0.5) +0.0043 (6/8 positive), agre (agre a0.5) -0.0063 (1/8 positive), ce (ce k3 a0.5) -0.0091 (2/8 positive), ce_agree (ce_agree k3 a0.5) -0.0092 (2/8 positive), agre paper α=.65 -0.0041 (3/8 positive)

## Diagnostics (seed precision; candidates; new relevant docs per query vs dense top-200)

| collection | vprf (vprf k3 a0.5) | agre (agre a0.5) | ce (ce k3 a0.5) | ce_agree (ce_agree k3 a0.5) | agre paper α=.65 | D+CE@300 new rel |
|---|---|---|---|---|---|---|
| dl19-passage | P 0.88, |C| 248, +4.91 | P 0.76, |C| 252, +6.93 | P 0.92, |C| 256, +6.88 | P 0.93, |C| 258, +6.72 | P 0.76, |C| 237, +4.91 | +6.72 |
| dl20-passage | P 0.87, |C| 246, +2.74 | P 0.61, |C| 249, +2.76 | P 0.90, |C| 249, +3.65 | P 0.88, |C| 248, +3.57 | P 0.61, |C| 234, +2.22 | +2.93 |
| beir-scifact | P 0.27, |C| 247, +0.01 | P 0.07, |C| 243, +0.01 | P 0.25, |C| 250, +0.01 | P 0.25, |C| 250, +0.01 | P 0.07, |C| 229, +0.01 | +0.00 |
| beir-nfcorpus | P 0.42, |C| 260, +1.37 | P 0.26, |C| 262, +1.36 | P 0.36, |C| 267, +1.41 | P 0.40, |C| 265, +1.46 | P 0.26, |C| 243, +1.00 | +1.96 |
| beir-arguana | P 0.19, |C| 229, +0.00 | P 0.06, |C| 236, +0.00 | P 0.08, |C| 235, +0.00 | P 0.11, |C| 243, +0.00 | P 0.06, |C| 225, +0.00 | +0.00 |
| beir-fiqa | P 0.25, |C| 261, +0.10 | P 0.07, |C| 264, +0.09 | P 0.22, |C| 270, +0.11 | P 0.21, |C| 270, +0.11 | P 0.07, |C| 245, +0.06 | +0.09 |
| beir-scidocs | P 0.20, |C| 245, +0.19 | P 0.08, |C| 241, +0.16 | P 0.15, |C| 251, +0.21 | P 0.15, |C| 252, +0.21 | P 0.08, |C| 229, +0.12 | +0.27 |
| beir-trec-covid | P 0.87, |C| 254, +18.82 | P 0.83, |C| 254, +21.84 | P 0.85, |C| 256, +20.24 | P 0.86, |C| 259, +21.88 | P 0.83, |C| 237, +16.36 | +27.84 |
| beir-webis-touche2020 | P 0.30, |C| 234, +0.16 | P 0.28, |C| 240, +0.47 | P 0.31, |C| 237, +0.47 | P 0.33, |C| 237, +0.43 | P 0.28, |C| 227, +0.35 | +1.22 |
