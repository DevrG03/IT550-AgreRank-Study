# Phase 2c — adaptive / re-normalised CE blending (nDCG@10)

Protocol A params tuned on DL19 (fusion, γ0, slope): dense|const: ('wrrf', np.float64(0.6), 0), dense|ce_fs_tau: ('wrrf', np.float64(0.7), -0.3), dense|ce_fs_ov10: ('wrrf', np.float64(1.0), -1.5), dense|bd_ov20: ('z', np.float64(0.8), -0.3), dense|ce_max: ('sig', np.float64(1.0), 0.3), dense|ce_gap: ('wrrf', np.float64(0.8), 0.6), dense|ce_std: ('wrrf', np.float64(0.8), 0.6), agrerank|const: ('z', np.float64(0.8), 0), agrerank|ce_fs_tau: ('z', np.float64(0.8), 0.6), agrerank|ce_fs_ov10: ('z', np.float64(0.8), -1), agrerank|bd_ov20: ('z', np.float64(1.0), 0.3), agrerank|ce_max: ('sig', np.float64(1.0), 0.3), agrerank|ce_gap: ('z', np.float64(0.7), -0.3), agrerank|ce_std: ('z', np.float64(0.9), 0.3), rrf|const: ('wrrf', np.float64(0.8), 0), rrf|ce_fs_tau: ('wrrf', np.float64(0.8), 0), rrf|ce_fs_ov10: ('wrrf', np.float64(0.8), 0), rrf|bd_ov20: ('wrrf', np.float64(0.8), 0), rrf|ce_max: ('sig', np.float64(1.0), 0.3), rrf|ce_gap: ('wrrf', np.float64(1.0), 1), rrf|ce_std: ('wrrf', np.float64(0.8), 0)

## first stage = dense

| collection | n | first only | CE only | paper γ=.5 | A const | A ce_fs_tau | B const | B ce_fs_tau | B ce_fs_ov10 | B bd_ov20 | B ce_gap | oracle |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| dl19-passage | 43 | 0.699 | 0.755 | 0.729 | 0.760 | 0.762 | 0.750 | 0.752 | 0.753 | 0.749 | 0.756 | 0.791 |
| dl20-passage | 54 | 0.673 | 0.737 | 0.716 | 0.737 | 0.743 | 0.744 | 0.740 | 0.744 | 0.741 | 0.741 | 0.778 |
| dl21-passage | 53 | 0.627 | 0.683 | 0.653 | 0.670 | 0.680 | 0.683 | 0.673 | 0.681 | 0.673 | 0.685 | 0.723 |
| dl22-passage | 76 | 0.540 | 0.588 | 0.576 | 0.600 | 0.605 | 0.603 | 0.605 | 0.598 | 0.597 | 0.606 | 0.650 |
| beir-trec-covid | 50 | 0.806 | 0.754 | 0.816 | 0.814 | 0.802 | 0.823 | 0.803 | 0.825 | 0.838 | 0.813 | 0.883 |
| beir-nfcorpus | 308 | 0.383 | 0.345 | 0.367 | 0.374 | 0.367† | 0.385 | 0.383 | 0.384 | 0.384 | 0.387 | 0.422 |
| beir-fiqa | 648 | 0.406 | 0.368 | 0.384 | 0.402 | 0.398 | 0.419 | 0.418 | 0.415 | 0.416 | 0.416 | 0.477 |
| beir-arguana | 1406 | 0.642 | 0.304 | 0.435 | 0.454 | 0.418† | 0.640 | 0.642 | 0.640 | 0.640 | 0.641 | 0.714 |
| beir-webis-touche2020 | 49 | 0.265 | 0.259 | 0.272 | 0.275 | 0.276 | 0.285 | 0.277 | 0.285 | 0.302 | 0.299 | 0.345 |
| beir-scidocs | 1000 | 0.216 | 0.169 | 0.184 | 0.200 | 0.193† | 0.217 | 0.219 | 0.215 | 0.217 | 0.218 | 0.262 |
| beir-scifact | 300 | 0.746 | 0.688 | 0.713 | 0.720 | 0.714 | 0.759 | 0.761 | 0.752 | 0.754 | 0.752 | 0.807 |

- A const     : Δ vs paper γ=.5 +0.0129 (better on 9/10); Δ vs const +0.0000 (better on 0/10)
- A ce_fs_tau : Δ vs paper γ=.5 +0.0079 (better on 7/10); Δ vs const -0.0050 (better on 4/10)
- A ce_fs_ov10: Δ vs paper γ=.5 -0.0103 (better on 4/10); Δ vs const -0.0232 (better on 2/10)
- A bd_ov20   : Δ vs paper γ=.5 +0.0055 (better on 7/10); Δ vs const -0.0074 (better on 4/10)
- A ce_max    : Δ vs paper γ=.5 -0.0182 (better on 4/10); Δ vs const -0.0311 (better on 1/10)
- A ce_gap    : Δ vs paper γ=.5 +0.0018 (better on 6/10); Δ vs const -0.0111 (better on 3/10)
- A ce_std    : Δ vs paper γ=.5 -0.0024 (better on 5/10); Δ vs const -0.0153 (better on 2/10)
- B const     : Δ vs paper γ=.5 +0.0420 (better on 11/11); Δ vs const +0.0000 (better on 0/11)
- B ce_fs_tau : Δ vs paper γ=.5 +0.0388 (better on 10/11); Δ vs const -0.0031 (better on 5/11)
- B ce_fs_ov10: Δ vs paper γ=.5 +0.0406 (better on 11/11); Δ vs const -0.0014 (better on 4/11)
- B bd_ov20   : Δ vs paper γ=.5 +0.0423 (better on 11/11); Δ vs const +0.0003 (better on 2/11)
- B ce_max    : Δ vs paper γ=.5 +0.0384 (better on 10/11); Δ vs const -0.0036 (better on 3/11)
- B ce_gap    : Δ vs paper γ=.5 +0.0425 (better on 10/11); Δ vs const +0.0006 (better on 7/11)
- B ce_std    : Δ vs paper γ=.5 +0.0452 (better on 11/11); Δ vs const +0.0033 (better on 5/11)

## first stage = agrerank

| collection | n | first only | CE only | paper γ=.5 | A const | A ce_fs_tau | B const | B ce_fs_tau | B ce_fs_ov10 | B bd_ov20 | B ce_gap | oracle |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| dl19-passage | 43 | 0.704 | 0.755 | 0.730 | 0.760 | 0.761 | 0.751 | 0.746 | 0.757 | 0.749 | 0.753 | 0.785 |
| dl20-passage | 54 | 0.675 | 0.732 | 0.717 | 0.743 | 0.729 | 0.742 | 0.742 | 0.743 | 0.732 | 0.738 | 0.776 |
| dl21-passage | 53 | 0.631 | 0.684 | 0.655 | 0.678 | 0.674 | 0.684 | 0.674 | 0.679 | 0.688 | 0.679 | 0.726 |
| dl22-passage | 76 | 0.539 | 0.589 | 0.576 | 0.605 | 0.592† | 0.605 | 0.596 | 0.599 | 0.605 | 0.604 | 0.653 |
| beir-trec-covid | 50 | 0.841 | 0.760 | 0.831 | 0.821 | 0.810 | 0.843 | 0.827 | 0.837 | 0.858† | 0.850 | 0.895 |
| beir-nfcorpus | 308 | 0.382 | 0.345 | 0.370 | 0.363 | 0.366 | 0.386 | 0.384 | 0.387 | 0.385 | 0.385 | 0.423 |
| beir-fiqa | 648 | 0.402 | 0.369 | 0.384 | 0.403 | 0.394† | 0.417 | 0.415 | 0.415 | 0.417 | 0.417 | 0.473 |
| beir-arguana | 1406 | 0.642 | 0.305 | 0.436 | 0.413 | 0.437† | 0.637 | 0.639 | 0.636 | 0.640 | 0.640 | 0.716 |
| beir-webis-touche2020 | 49 | 0.260 | 0.261 | 0.277 | 0.269 | 0.257 | 0.272 | 0.282 | 0.272 | 0.294 | 0.286 | 0.338 |
| beir-scidocs | 1000 | 0.216 | 0.169 | 0.184 | 0.191 | 0.191 | 0.220 | 0.219 | 0.218 | 0.219 | 0.219 | 0.262 |
| beir-scifact | 300 | 0.741 | 0.689 | 0.711 | 0.717 | 0.720 | 0.744 | 0.747 | 0.755 | 0.753 | 0.749 | 0.800 |

- A const     : Δ vs paper γ=.5 +0.0062 (better on 6/10); Δ vs const +0.0000 (better on 0/10)
- A ce_fs_tau : Δ vs paper γ=.5 +0.0029 (better on 7/10); Δ vs const -0.0033 (better on 4/10)
- A ce_fs_ov10: Δ vs paper γ=.5 -0.0026 (better on 6/10); Δ vs const -0.0087 (better on 3/10)
- A bd_ov20   : Δ vs paper γ=.5 -0.0185 (better on 3/10); Δ vs const -0.0247 (better on 1/10)
- A ce_max    : Δ vs paper γ=.5 -0.0201 (better on 3/10); Δ vs const -0.0263 (better on 1/10)
- A ce_gap    : Δ vs paper γ=.5 +0.0146 (better on 10/10); Δ vs const +0.0084 (better on 7/10)
- A ce_std    : Δ vs paper γ=.5 -0.0097 (better on 4/10); Δ vs const -0.0159 (better on 1/10)
- B const     : Δ vs paper γ=.5 +0.0391 (better on 10/11); Δ vs const +0.0000 (better on 0/11)
- B ce_fs_tau : Δ vs paper γ=.5 +0.0363 (better on 10/11); Δ vs const -0.0027 (better on 3/11)
- B ce_fs_ov10: Δ vs paper γ=.5 +0.0386 (better on 10/11); Δ vs const -0.0005 (better on 4/11)
- B bd_ov20   : Δ vs paper γ=.5 +0.0425 (better on 11/11); Δ vs const +0.0034 (better on 5/11)
- B ce_max    : Δ vs paper γ=.5 +0.0406 (better on 10/11); Δ vs const +0.0015 (better on 4/11)
- B ce_gap    : Δ vs paper γ=.5 +0.0407 (better on 11/11); Δ vs const +0.0016 (better on 5/11)
- B ce_std    : Δ vs paper γ=.5 +0.0405 (better on 11/11); Δ vs const +0.0015 (better on 6/11)

## first stage = rrf

| collection | n | first only | CE only | paper γ=.5 | A const | A ce_fs_tau | B const | B ce_fs_tau | B ce_fs_ov10 | B bd_ov20 | B ce_gap | oracle |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| dl19-passage | 43 | 0.669 | 0.756 | 0.713 | 0.762 | 0.762 | 0.758 | 0.753 | 0.757 | 0.745 | 0.757 | 0.790 |
| dl20-passage | 54 | 0.618 | 0.738 | 0.690 | 0.728 | 0.728 | 0.731 | 0.741 | 0.745 | 0.727 | 0.729 | 0.781 |
| dl21-passage | 53 | 0.600 | 0.685 | 0.631 | 0.685 | 0.685 | 0.680 | 0.675 | 0.683 | 0.679 | 0.681 | 0.725 |
| dl22-passage | 76 | 0.435 | 0.590 | 0.526 | 0.593 | 0.593 | 0.591 | 0.591 | 0.595 | 0.592 | 0.595 | 0.640 |
| beir-trec-covid | 50 | 0.798 | 0.755 | 0.800 | 0.799 | 0.799 | 0.824 | 0.814 | 0.817 | 0.822 | 0.815 | 0.875 |
| beir-nfcorpus | 308 | 0.376 | 0.344 | 0.360 | 0.357 | 0.357 | 0.378 | 0.379 | 0.377 | 0.377 | 0.380 | 0.412 |
| beir-fiqa | 648 | 0.352 | 0.367 | 0.374 | 0.375 | 0.375 | 0.391 | 0.388 | 0.386† | 0.388 | 0.386† | 0.445 |
| beir-arguana | 1406 | 0.560 | 0.305 | 0.419 | 0.375 | 0.375 | 0.570 | 0.567 | 0.570 | 0.570 | 0.570 | 0.672 |
| beir-webis-touche2020 | 49 | 0.387 | 0.261 | 0.379 | 0.292 | 0.292 | 0.381 | 0.386 | 0.379 | 0.383 | 0.385 | 0.439 |
| beir-scidocs | 1000 | 0.193 | 0.167 | 0.174 | 0.176 | 0.176 | 0.195 | 0.191† | 0.192 | 0.192† | 0.195 | 0.228 |
| beir-scifact | 300 | 0.735 | 0.687 | 0.706 | 0.705 | 0.705 | 0.740 | 0.738 | 0.741 | 0.737 | 0.740 | 0.787 |

- A const     : Δ vs paper γ=.5 +0.0027 (better on 5/10); Δ vs const +0.0000 (better on 0/10)
- A ce_fs_tau : Δ vs paper γ=.5 +0.0027 (better on 5/10); Δ vs const +0.0000 (better on 0/10)
- A ce_fs_ov10: Δ vs paper γ=.5 +0.0027 (better on 5/10); Δ vs const +0.0000 (better on 0/10)
- A bd_ov20   : Δ vs paper γ=.5 +0.0027 (better on 5/10); Δ vs const +0.0000 (better on 0/10)
- A ce_max    : Δ vs paper γ=.5 -0.0127 (better on 3/10); Δ vs const -0.0154 (better on 1/10)
- A ce_gap    : Δ vs paper γ=.5 -0.0034 (better on 4/10); Δ vs const -0.0061 (better on 1/10)
- A ce_std    : Δ vs paper γ=.5 +0.0027 (better on 5/10); Δ vs const +0.0000 (better on 0/10)
- B const     : Δ vs paper γ=.5 +0.0426 (better on 11/11); Δ vs const +0.0000 (better on 0/11)
- B ce_fs_tau : Δ vs paper γ=.5 +0.0412 (better on 11/11); Δ vs const -0.0014 (better on 3/11)
- B ce_fs_ov10: Δ vs paper γ=.5 +0.0428 (better on 11/11); Δ vs const +0.0003 (better on 4/11)
- B bd_ov20   : Δ vs paper γ=.5 +0.0401 (better on 11/11); Δ vs const -0.0024 (better on 2/11)
- B ce_max    : Δ vs paper γ=.5 +0.0412 (better on 10/11); Δ vs const -0.0014 (better on 3/11)
- B ce_gap    : Δ vs paper γ=.5 +0.0420 (better on 11/11); Δ vs const -0.0005 (better on 6/11)
- B ce_std    : Δ vs paper γ=.5 +0.0426 (better on 11/11); Δ vs const +0.0001 (better on 4/11)

† = Holm-adjusted p < .05 vs `const` of the same protocol (6 predictors).