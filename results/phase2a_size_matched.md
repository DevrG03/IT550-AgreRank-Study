
### intersect@5: size-matched feedback precision (P_set vs top-m of each list; † Holm p<.05)
| collection | empty | mean m | P(set) | bm25@m | dense@m | rrf@m | Δ vs best |
|---|---|---|---|---|---|---|---|
| dl19-passage | 0.30 | 1.8 | 0.726 | 0.537 | 0.770 | 0.726 | -0.044 vs dense (5/4) |
| dl20-passage | 0.26 | 2.0 | 0.671 | 0.627 | 0.727 | 0.658 | -0.056 vs dense (5/6) |
| beir-trec-covid | 0.50 | 1.5 | 0.940 | 0.900 | 0.940 | 0.940 | +0.000 vs dense (1/1) |
| beir-nfcorpus | 0.20 | 2.1 | 0.586 | 0.525† | 0.570 | 0.584 | +0.002 vs rrf (4/4) |
| beir-fiqa | 0.39 | 1.5 | 0.402 | 0.304† | 0.438 | 0.410 | -0.036 vs dense (27/42) |
| beir-arguana | 0.10 | 2.2 | 0.251 | 0.168† | 0.300† | 0.256 | -0.048 vs dense (81/178) |
| beir-webis-touche2020 | 0.53 | 1.6 | 0.667 | 0.696 | 0.514 | 0.688 | -0.029 vs bm25 (4/4) |
| beir-scidocs | 0.24 | 1.9 | 0.247 | 0.195† | 0.254 | 0.253 | -0.007 vs dense (61/69) |
| beir-scifact | 0.07 | 2.2 | 0.427 | 0.399 | 0.415 | 0.436 | -0.009 vs rrf (1/6) |

### intersect@10: size-matched feedback precision (P_set vs top-m of each list; † Holm p<.05)
| collection | empty | mean m | P(set) | bm25@m | dense@m | rrf@m | Δ vs best |
|---|---|---|---|---|---|---|---|
| dl19-passage | 0.14 | 3.2 | 0.663 | 0.518 | 0.722 | 0.666 | -0.059 vs dense (8/10) |
| dl20-passage | 0.15 | 3.7 | 0.651 | 0.532 | 0.677 | 0.691 | -0.039 vs rrf (1/7) |
| beir-trec-covid | 0.32 | 2.2 | 0.956 | 0.814† | 0.919 | 0.956 | +0.000 vs rrf (0/0) |
| beir-nfcorpus | 0.10 | 3.6 | 0.487 | 0.437† | 0.470 | 0.486 | +0.001 vs rrf (6/5) |
| beir-fiqa | 0.19 | 2.4 | 0.291 | 0.200† | 0.313 | 0.293 | -0.023 vs dense (54/80) |
| beir-arguana | 0.03 | 4.7 | 0.162 | 0.116† | 0.189† | 0.165† | -0.027 vs dense (77/188) |
| beir-webis-touche2020 | 0.16 | 3.0 | 0.495 | 0.552 | 0.325† | 0.498 | -0.057 vs bm25 (12/15) |
| beir-scidocs | 0.10 | 3.4 | 0.184 | 0.144† | 0.198 | 0.184 | -0.014 vs dense (106/131) |
| beir-scifact | 0.03 | 3.7 | 0.296 | 0.275† | 0.282 | 0.297 | -0.001 vs rrf (1/2) |

### intersect@20: size-matched feedback precision (P_set vs top-m of each list; † Holm p<.05)
| collection | empty | mean m | P(set) | bm25@m | dense@m | rrf@m | Δ vs best |
|---|---|---|---|---|---|---|---|
| dl19-passage | 0.05 | 6.2 | 0.673 | 0.467† | 0.693 | 0.671 | -0.020 vs dense (13/9) |
| dl20-passage | 0.04 | 6.5 | 0.598 | 0.421† | 0.593 | 0.604 | -0.005 vs rrf (3/5) |
| beir-trec-covid | 0.12 | 4.1 | 0.936 | 0.775† | 0.873 | 0.937 | -0.002 vs rrf (2/1) |
| beir-nfcorpus | 0.06 | 6.3 | 0.401 | 0.371† | 0.405 | 0.411† | -0.009 vs rrf (4/21) |
| beir-fiqa | 0.06 | 4.4 | 0.195 | 0.125† | 0.220† | 0.204† | -0.025 vs dense (63/114) |
| beir-arguana | 0.00 | 9.0 | 0.106 | 0.079† | 0.115† | 0.109† | -0.009 vs dense (62/150) |
| beir-webis-touche2020 | 0.08 | 6.1 | 0.379 | 0.514† | 0.268† | 0.419† | -0.135 vs bm25 (10/25) |
| beir-scidocs | 0.03 | 6.4 | 0.127 | 0.098† | 0.143† | 0.131† | -0.016 vs dense (112/179) |
| beir-scifact | 0.01 | 6.8 | 0.170 | 0.161 | 0.173 | 0.169 | -0.003 vs dense (14/20) |

### intersect@50: size-matched feedback precision (P_set vs top-m of each list; † Holm p<.05)
| collection | empty | mean m | P(set) | bm25@m | dense@m | rrf@m | Δ vs best |
|---|---|---|---|---|---|---|---|
| dl19-passage | 0.00 | 14.8 | 0.522 | 0.372† | 0.573 | 0.557 | -0.052 vs dense (10/18) |
| dl20-passage | 0.00 | 15.0 | 0.409 | 0.304† | 0.474† | 0.418 | -0.065 vs dense (15/23) |
| beir-trec-covid | 0.00 | 10.5 | 0.868 | 0.648† | 0.831 | 0.885 | -0.017 vs rrf (2/8) |
| beir-nfcorpus | 0.03 | 13.5 | 0.327 | 0.300† | 0.313 | 0.328 | -0.000 vs rrf (21/29) |
| beir-fiqa | 0.00 | 11.0 | 0.106 | 0.066† | 0.126† | 0.115† | -0.020 vs dense (71/144) |
| beir-arguana | 0.00 | 18.7 | 0.054 | 0.045† | 0.057† | 0.055† | -0.003 vs dense (43/93) |
| beir-webis-touche2020 | 0.00 | 15.4 | 0.262 | 0.335† | 0.178† | 0.324† | -0.073 vs bm25 (16/26) |
| beir-scidocs | 0.00 | 15.2 | 0.079 | 0.063† | 0.093† | 0.082† | -0.014 vs dense (106/244) |
| beir-scifact | 0.00 | 16.1 | 0.072 | 0.065† | 0.073 | 0.073 | -0.001 vs rrf (0/5) |

### cons@0.98: size-matched feedback precision (P_set vs top-m of each list; † Holm p<.05)
| collection | empty | mean m | P(set) | bm25@m | dense@m | rrf@m | Δ vs best |
|---|---|---|---|---|---|---|---|
| dl19-passage | 0.05 | 6.2 | 0.673 | 0.467† | 0.693 | 0.671 | -0.020 vs dense (13/9) |
| dl20-passage | 0.04 | 6.5 | 0.598 | 0.421† | 0.593 | 0.604 | -0.005 vs rrf (3/5) |
| beir-trec-covid | 0.12 | 4.1 | 0.936 | 0.775† | 0.873 | 0.937 | -0.002 vs rrf (2/1) |
| beir-nfcorpus | 0.06 | 6.3 | 0.401 | 0.371† | 0.405 | 0.411† | -0.009 vs rrf (4/21) |
| beir-fiqa | 0.06 | 4.4 | 0.195 | 0.125† | 0.220† | 0.204† | -0.025 vs dense (63/114) |
| beir-arguana | 0.00 | 9.0 | 0.106 | 0.079† | 0.115† | 0.109† | -0.009 vs dense (62/150) |
| beir-webis-touche2020 | 0.08 | 6.1 | 0.379 | 0.514† | 0.268† | 0.419† | -0.135 vs bm25 (10/25) |
| beir-scidocs | 0.03 | 6.4 | 0.127 | 0.098† | 0.143† | 0.131† | -0.016 vs dense (112/179) |
| beir-scifact | 0.01 | 6.8 | 0.170 | 0.161 | 0.173 | 0.169 | -0.003 vs dense (14/20) |

### cons@0.99: size-matched feedback precision (P_set vs top-m of each list; † Holm p<.05)
| collection | empty | mean m | P(set) | bm25@m | dense@m | rrf@m | Δ vs best |
|---|---|---|---|---|---|---|---|
| dl19-passage | 0.14 | 3.2 | 0.663 | 0.518 | 0.722 | 0.666 | -0.059 vs dense (8/10) |
| dl20-passage | 0.15 | 3.7 | 0.651 | 0.532 | 0.677 | 0.691 | -0.039 vs rrf (1/7) |
| beir-trec-covid | 0.32 | 2.2 | 0.956 | 0.814† | 0.919 | 0.956 | +0.000 vs rrf (0/0) |
| beir-nfcorpus | 0.10 | 3.6 | 0.487 | 0.437† | 0.470 | 0.486 | +0.001 vs rrf (6/5) |
| beir-fiqa | 0.19 | 2.4 | 0.291 | 0.200† | 0.313 | 0.293 | -0.023 vs dense (54/80) |
| beir-arguana | 0.03 | 4.7 | 0.162 | 0.116† | 0.189† | 0.165† | -0.027 vs dense (77/188) |
| beir-webis-touche2020 | 0.16 | 3.0 | 0.495 | 0.552 | 0.325† | 0.498 | -0.057 vs bm25 (12/15) |
| beir-scidocs | 0.10 | 3.4 | 0.184 | 0.144† | 0.198 | 0.184 | -0.014 vs dense (106/131) |
| beir-scifact | 0.03 | 3.7 | 0.296 | 0.275† | 0.282 | 0.297 | -0.001 vs rrf (1/2) |
