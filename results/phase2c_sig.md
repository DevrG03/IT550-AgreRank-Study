DL19-tuned fixed fusion per first stage: {'dense': ('wrrf', np.float64(0.6), 0), 'agrerank': ('z', np.float64(0.8), 0), 'rrf': ('wrrf', np.float64(0.8), 0)}

## dense: tuned fusion vs paper γ=.5
| collection | paper γ=.5 | tuned | Δ | W/L | p_holm |
|---|---|---|---|---|---|
| dl20-passage | 0.716 | 0.737 | +0.020 | 25/19 | 0.399 |
| dl21-passage | 0.653 | 0.670 | +0.017 | 32/19 | 0.399 |
| dl22-passage | 0.576 | 0.600 | +0.023† | 47/24 | 0.022 |
| beir-trec-covid | 0.816 | 0.814 | -0.003 | 17/23 | 1.000 |
| beir-nfcorpus | 0.367 | 0.374 | +0.007 | 88/67 | 0.663 |
| beir-fiqa | 0.384 | 0.402 | +0.018† | 171/69 | 0.001 |
| beir-arguana | 0.435 | 0.454 | +0.019† | 371/217 | 0.006 |
| beir-webis-touche2020 | 0.272 | 0.275 | +0.003 | 21/18 | 1.000 |
| beir-scidocs | 0.184 | 0.200 | +0.017† | 305/138 | 0.000 |
| beir-scifact | 0.713 | 0.720 | +0.006 | 40/24 | 1.000 |

## agrerank: tuned fusion vs paper γ=.5
| collection | paper γ=.5 | tuned | Δ | W/L | p_holm |
|---|---|---|---|---|---|
| dl20-passage | 0.717 | 0.743 | +0.026† | 29/18 | 0.036 |
| dl21-passage | 0.655 | 0.678 | +0.023 | 31/19 | 0.259 |
| dl22-passage | 0.576 | 0.605 | +0.029† | 44/26 | 0.028 |
| beir-trec-covid | 0.831 | 0.821 | -0.010 | 19/21 | 0.921 |
| beir-nfcorpus | 0.370 | 0.363 | -0.007 | 79/74 | 0.581 |
| beir-fiqa | 0.384 | 0.403 | +0.018† | 143/59 | 0.000 |
| beir-arguana | 0.436 | 0.413 | -0.024† | 229/267 | 0.000 |
| beir-webis-touche2020 | 0.277 | 0.269 | -0.008 | 21/17 | 0.921 |
| beir-scidocs | 0.184 | 0.191 | +0.007† | 225/138 | 0.001 |
| beir-scifact | 0.711 | 0.717 | +0.007 | 29/22 | 0.664 |

## rrf: tuned fusion vs paper γ=.5
| collection | paper γ=.5 | tuned | Δ | W/L | p_holm |
|---|---|---|---|---|---|
| dl20-passage | 0.690 | 0.728 | +0.038 | 31/20 | 0.074 |
| dl21-passage | 0.631 | 0.685 | +0.054† | 36/16 | 0.004 |
| dl22-passage | 0.526 | 0.593 | +0.066† | 52/21 | 0.000 |
| beir-trec-covid | 0.800 | 0.799 | -0.001 | 22/23 | 1.000 |
| beir-nfcorpus | 0.360 | 0.357 | -0.003 | 70/71 | 1.000 |
| beir-fiqa | 0.374 | 0.375 | +0.002 | 120/79 | 1.000 |
| beir-arguana | 0.419 | 0.375 | -0.044† | 184/299 | 0.000 |
| beir-webis-touche2020 | 0.379 | 0.292 | -0.087† | 16/30 | 0.002 |
| beir-scidocs | 0.174 | 0.176 | +0.003 | 185/116 | 0.190 |
| beir-scifact | 0.706 | 0.705 | -0.001 | 30/22 | 1.000 |

## agrerank vs dense, both with their DL19-tuned fusion
| collection | agrerank | dense | Δ | W/L | p_holm |
|---|---|---|---|---|---|
| dl20-passage | 0.743 | 0.737 | +0.006 | 20/17 | 1.000 |
| dl21-passage | 0.678 | 0.670 | +0.008 | 25/20 | 1.000 |
| dl22-passage | 0.605 | 0.600 | +0.006 | 37/29 | 1.000 |
| beir-trec-covid | 0.821 | 0.814 | +0.008 | 22/18 | 1.000 |
| beir-nfcorpus | 0.363 | 0.374 | -0.012† | 51/88 | 0.030 |
| beir-fiqa | 0.403 | 0.402 | +0.001 | 88/111 | 1.000 |
| beir-arguana | 0.413 | 0.454 | -0.042† | 109/382 | 0.000 |
| beir-webis-touche2020 | 0.269 | 0.275 | -0.007 | 13/18 | 1.000 |
| beir-scidocs | 0.191 | 0.200 | -0.009† | 130/260 | 0.000 |
| beir-scifact | 0.717 | 0.720 | -0.002 | 17/32 | 1.000 |

## agrerank vs rrf, both with their DL19-tuned fusion
| collection | agrerank | rrf | Δ | W/L | p_holm |
|---|---|---|---|---|---|
| dl20-passage | 0.743 | 0.728 | +0.015 | 26/19 | 0.196 |
| dl21-passage | 0.678 | 0.685 | -0.007 | 23/23 | 0.403 |
| dl22-passage | 0.605 | 0.593 | +0.013 | 46/24 | 0.196 |
| beir-trec-covid | 0.821 | 0.799 | +0.022† | 27/11 | 0.039 |
| beir-nfcorpus | 0.363 | 0.357 | +0.006 | 72/61 | 0.139 |
| beir-fiqa | 0.403 | 0.375 | +0.027† | 176/72 | 0.000 |
| beir-arguana | 0.413 | 0.375 | +0.038† | 327/118 | 0.000 |
| beir-webis-touche2020 | 0.269 | 0.292 | -0.024 | 10/26 | 0.069 |
| beir-scidocs | 0.191 | 0.176 | +0.015† | 272/107 | 0.000 |
| beir-scifact | 0.717 | 0.705 | +0.012 | 33/19 | 0.068 |
