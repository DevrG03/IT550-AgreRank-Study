# Phase 5 — all metrics for the main systems

Binary relevance: >= 2 on TREC DL, >= 1 on BEIR. Means exclude DL19 (the labelled tuning set).

| collection | system | nDCG@10 | MRR@10 | R@10 | MAP@100 |
|---|---|---|---|---|---|
| dl19-passage | dense | 0.702 | 0.837 | 0.264 | 0.395 |
| dl19-passage | minilm γ1 | 0.752 | 0.922 | 0.284 | 0.433 |
| dl19-passage | fixed(DL19) | 0.768 | 0.939 | 0.284 | 0.444 |
| dl19-passage | qwen γ.7 | 0.740 | 0.862 | 0.279 | 0.429 |
| dl19-passage | syn-hard | 0.765 | 0.922 | 0.283 | 0.441 |
| dl19-passage | oracle | 0.768 | 0.939 | 0.284 | 0.444 |
| dl20-passage | dense | 0.677 | 0.787 | 0.358 | 0.445 |
| dl20-passage | minilm γ1 | 0.744 | 0.866 | 0.394 | 0.488 |
| dl20-passage | fixed(DL19) | 0.746 | 0.854 | 0.397 | 0.492 |
| dl20-passage | qwen γ.7 | 0.713 | 0.800 | 0.395 | 0.481 |
| dl20-passage | syn-hard | 0.750 | 0.868 | 0.401 | 0.494 |
| dl20-passage | oracle | 0.753 | 0.863 | 0.399 | 0.483 |
| beir-scifact | dense | 0.741 | 0.705 | 0.874 | 0.698 |
| beir-scifact | minilm γ1 | 0.691 | 0.661 | 0.804 | 0.658 |
| beir-scifact | fixed(DL19) | 0.727 | 0.695 | 0.852 | 0.689 |
| beir-scifact | qwen γ.7 | 0.783 | 0.753 | 0.901 | 0.746 |
| beir-scifact | syn-hard | 0.782 | 0.753 | 0.893 | 0.746 |
| beir-scifact | oracle | 0.783 | 0.753 | 0.901 | 0.746 |
| beir-nfcorpus | dense | 0.385 | 0.582 | 0.180 | 0.187 |
| beir-nfcorpus | minilm γ1 | 0.337 | 0.542 | 0.162 | 0.163 |
| beir-nfcorpus | fixed(DL19) | 0.366 | 0.592 | 0.171 | 0.177 |
| beir-nfcorpus | qwen γ.7 | 0.415 | 0.628 | 0.198 | 0.207 |
| beir-nfcorpus | syn-hard | 0.409 | 0.619 | 0.195 | 0.199 |
| beir-nfcorpus | oracle | 0.415 | 0.628 | 0.198 | 0.207 |
| beir-arguana | dense | 0.638 | 0.561 | 0.885 | 0.566 |
| beir-arguana | minilm γ1 | 0.326 | 0.264 | 0.529 | 0.282 |
| beir-arguana | fixed(DL19) | 0.437 | 0.362 | 0.681 | 0.376 |
| beir-arguana | qwen γ.7 | 0.714 | 0.636 | 0.959 | 0.638 |
| beir-arguana | syn-hard | 0.715 | 0.635 | 0.962 | 0.637 |
| beir-arguana | oracle | 0.715 | 0.635 | 0.962 | 0.637 |
| beir-fiqa | dense | 0.406 | 0.486 | 0.481 | 0.346 |
| beir-fiqa | minilm γ1 | 0.381 | 0.452 | 0.452 | 0.325 |
| beir-fiqa | fixed(DL19) | 0.413 | 0.495 | 0.484 | 0.352 |
| beir-fiqa | qwen γ.7 | 0.458 | 0.533 | 0.545 | 0.390 |
| beir-fiqa | syn-hard | 0.462 | 0.534 | 0.550 | 0.393 |
| beir-fiqa | oracle | 0.462 | 0.534 | 0.550 | 0.393 |
| beir-scidocs | dense | 0.217 | 0.359 | 0.230 | 0.155 |
| beir-scidocs | minilm γ1 | 0.177 | 0.308 | 0.187 | 0.129 |
| beir-scidocs | fixed(DL19) | 0.201 | 0.343 | 0.211 | 0.145 |
| beir-scidocs | qwen γ.7 | 0.233 | 0.382 | 0.245 | 0.168 |
| beir-scidocs | syn-hard | 0.220 | 0.364 | 0.234 | 0.157 |
| beir-scidocs | oracle | 0.233 | 0.382 | 0.245 | 0.168 |
| beir-trec-covid | dense | 0.780 | 0.918 | 0.022 | 0.110 |
| beir-trec-covid | minilm γ1 | 0.789 | 0.916 | 0.021 | 0.109 |
| beir-trec-covid | fixed(DL19) | 0.821 | 0.960 | 0.022 | 0.112 |
| beir-trec-covid | qwen γ.7 | 0.864 | 0.970 | 0.024 | 0.123 |
| beir-trec-covid | syn-hard | 0.887 | 0.980 | 0.024 | 0.124 |
| beir-trec-covid | oracle | 0.889 | 0.980 | 0.024 | 0.125 |
| beir-webis-touche2020 | dense | 0.257 | 0.466 | 0.169 | 0.166 |
| beir-webis-touche2020 | minilm γ1 | 0.263 | 0.483 | 0.180 | 0.170 |
| beir-webis-touche2020 | fixed(DL19) | 0.272 | 0.507 | 0.181 | 0.175 |
| beir-webis-touche2020 | qwen γ.7 | 0.298 | 0.596 | 0.181 | 0.188 |
| beir-webis-touche2020 | syn-hard | 0.300 | 0.610 | 0.183 | 0.187 |
| beir-webis-touche2020 | oracle | 0.300 | 0.610 | 0.183 | 0.187 |

## Mean over the 8 test collections

| system | nDCG@10 | MRR@10 | R@10 | MAP@100 |
|---|---|---|---|---|
| dense | 0.513 | 0.608 | 0.400 | 0.334 |
| minilm γ1 | 0.464 | 0.562 | 0.341 | 0.290 |
| fixed(DL19) | 0.498 | 0.601 | 0.375 | 0.315 |
| qwen γ.7 | 0.560 | 0.662 | 0.431 | 0.368 |
| syn-hard | 0.565 | 0.670 | 0.430 | 0.367 |
| oracle | 0.569 | 0.673 | 0.433 | 0.368 |
