# Phase 3a — modern rerankers on the AgreRank pools (BGE-base, rerank depth 100)

nDCG@10. Paper = AgreRank + sigmoid blend γ=.5 (as published). RR-only = reranker on dense top-100. Tuned = fusion chosen on DL19 per first stage. † Holm p<.05 AgreRank vs Dense (both tuned).

## minilm-l12 (paper)
DL19-tuned fusion: {'dense': ['z', 0.7], 'agrerank': ['z', 0.8], 'rrf': ['wrrf', 0.8]}

| collection | n | paper AgreRank (γ=.5) | RR-only | Dense tuned | RRF tuned | AgreRank tuned | W/L |
|---|---|---|---|---|---|---|---|
| dl19-passage | 43 | 0.730 | 0.754 | 0.759 | 0.761 | 0.759 | 16/17 |
| dl20-passage | 54 | 0.716 | 0.736 | 0.735 | 0.726 | 0.740 | 20/17 |
| dl21-passage | 53 | 0.655 | 0.680 | 0.672 | 0.682 | 0.676 | 26/18 |
| dl22-passage | 76 | 0.576 | 0.592 | 0.599 | 0.591 | 0.607 | 40/24 |
| beir-trec-covid | 50 | 0.833 | 0.778 | 0.818 | 0.805 | 0.825 | 18/18 |
| beir-nfcorpus | 308 | 0.373 | 0.347 | 0.372 | 0.358 | 0.366† | 38/63 |
| beir-fiqa | 648 | 0.386 | 0.372 | 0.411 | 0.376 | 0.403 | 74/115 |
| beir-arguana | 1406 | 0.441 | 0.324 | 0.484 | 0.392 | 0.429† | 49/413 |
| beir-webis-touche2020 | 49 | 0.277 | 0.265 | 0.274 | 0.293 | 0.270 | 14/19 |
| beir-scidocs | 1000 | 0.185 | 0.173 | 0.202 | 0.176 | 0.194† | 113/221 |
| beir-scifact | 300 | 0.711 | 0.688 | 0.734 | 0.707 | 0.722 | 14/33 |
| **mean excl. DL19 (10)** | | 0.515 | 0.496 | 0.530 | 0.511 | 0.523 | |

## bge-reranker-v2-m3
DL19-tuned fusion: {'dense': ['sig', 0.6], 'agrerank': ['sig', 0.8], 'rrf': ['wrrf', 0.9]}

| collection | n | paper AgreRank (γ=.5) | RR-only | Dense tuned | RRF tuned | AgreRank tuned | W/L |
|---|---|---|---|---|---|---|---|
| dl19-passage | 43 | 0.755 | 0.748 | 0.760 | 0.752 | 0.760 | 15/16 |
| dl20-passage | 54 | 0.742 | 0.739 | 0.746 | 0.739 | 0.743 | 21/15 |
| dl21-passage | 53 | 0.685 | 0.686 | 0.687 | 0.689 | 0.692 | 27/18 |
| dl22-passage | 76 | 0.610 | 0.622 | 0.617 | 0.619 | 0.620 | 26/31 |
| beir-trec-covid | 50 | 0.852 | 0.827 | 0.845 | 0.823 | 0.846 | 18/18 |
| beir-nfcorpus | 308 | 0.381 | 0.355 | 0.384 | 0.361 | 0.379 | 53/77 |
| beir-fiqa | 648 | 0.444 | 0.423 | 0.440 | 0.426 | 0.436 | 44/96 |
| beir-arguana | 1406 | 0.578 | 0.421 | 0.555 | 0.501 | 0.519† | 60/406 |
| beir-webis-touche2020 | 49 | 0.307 | 0.338 | 0.314 | 0.358 | 0.323 | 23/14 |
| beir-scidocs | 1000 | 0.197 | 0.178 | 0.195 | 0.177 | 0.189† | 90/207 |
| beir-scifact | 300 | 0.748 | 0.728 | 0.751 | 0.744 | 0.743 | 5/32 |
| **mean excl. DL19 (10)** | | 0.554 | 0.532 | 0.554 | 0.544 | 0.549 | |

## laya
DL19-tuned fusion: {'dense': ['sig', 0.1], 'agrerank': ['z', 0.3], 'rrf': ['z', 0.4]}

| collection | n | paper AgreRank (γ=.5) | RR-only | Dense tuned | RRF tuned | AgreRank tuned | W/L |
|---|---|---|---|---|---|---|---|
| dl19-passage | 43 | 0.659 | 0.578 | 0.726 | 0.715 | 0.725 | 19/16 |
| dl20-passage | 54 | 0.616 | 0.526 | 0.678 | 0.660 | 0.696 | 29/18 |
| **mean excl. DL19 (1)** | | 0.616 | 0.526 | 0.678 | 0.660 | 0.696 | |

## laya-choice
DL19-tuned fusion: {'dense': ['z', 0.4], 'agrerank': ['z', 0.4], 'rrf': ['z', 0.4]}

| collection | n | paper AgreRank (γ=.5) | RR-only | Dense tuned | RRF tuned | AgreRank tuned | W/L |
|---|---|---|---|---|---|---|---|
| dl19-passage | 43 | 0.670 | 0.563 | 0.730 | 0.715 | 0.725 | 15/15 |
| dl20-passage | 54 | 0.620 | 0.507 | 0.682 | 0.649 | 0.675 | 18/19 |
| **mean excl. DL19 (1)** | | 0.620 | 0.507 | 0.682 | 0.649 | 0.675 | |

## qwen3-reranker-0.6b
DL19-tuned fusion: {'dense': ['z', 0.7], 'agrerank': ['z', 0.7], 'rrf': ['z', 0.8]}

| collection | n | paper AgreRank (γ=.5) | RR-only | Dense tuned | RRF tuned | AgreRank tuned | W/L |
|---|---|---|---|---|---|---|---|
| dl19-passage | 43 | 0.722 | 0.709 | 0.732 | 0.731 | 0.734 | 16/12 |
| dl20-passage | 54 | 0.695 | 0.671 | 0.713 | 0.693 | 0.710 | 20/17 |
| dl21-passage | 53 | 0.652 | 0.654 | 0.679 | 0.674 | 0.672 | 15/21 |
| dl22-passage | 76 | 0.579 | 0.550 | 0.583 | 0.548 | 0.577 | 31/33 |
| beir-trec-covid | 50 | 0.895 | 0.907 | 0.873 | 0.882 | 0.895 | 21/8 |
| beir-nfcorpus | 308 | 0.395 | 0.393 | 0.399 | 0.395 | 0.399 | 52/39 |
| beir-fiqa | 648 | 0.440 | 0.418 | 0.450 | 0.430 | 0.451 | 82/81 |
| beir-arguana | 1406 | 0.697 | 0.681 | 0.711 | 0.680 | 0.710 | 71/97 |
| beir-webis-touche2020 | 49 | 0.296 | 0.275 | 0.300 | 0.333 | 0.297 | 23/9 |
| beir-scidocs | 1000 | 0.223 | 0.215 | 0.230 | 0.218 | 0.229 | 131/107 |
| beir-scifact | 300 | 0.771 | 0.769 | 0.782 | 0.776 | 0.784 | 17/12 |
| **mean excl. DL19 (10)** | | 0.564 | 0.553 | 0.572 | 0.563 | 0.572 | |

## qwen3-reranker-4b
DL19-tuned fusion: {'dense': ['wrrf', 0.8], 'agrerank': ['z', 0.8], 'rrf': ['wrrf', 0.9]}

| collection | n | paper AgreRank (γ=.5) | RR-only | Dense tuned | RRF tuned | AgreRank tuned | W/L |
|---|---|---|---|---|---|---|---|
| dl19-passage | 43 | 0.757 | 0.756 | 0.766 | 0.769 | 0.764 | 17/17 |
| dl20-passage | 54 | 0.757 | 0.739 | 0.757 | 0.751 | 0.752 | 18/21 |
| dl21-passage | 53 | 0.699 | 0.694 | 0.696 | 0.703 | 0.694 | 20/23 |
| dl22-passage | 76 | 0.607 | 0.604 | 0.620 | 0.614 | 0.626 | 38/27 |
| beir-trec-covid | 50 | 0.896 | 0.893 | 0.891 | 0.890 | 0.899 | 16/13 |
| beir-nfcorpus | 308 | 0.409 | 0.405 | 0.408 | 0.406 | 0.413 | 75/56 |
| beir-webis-touche2020 | 49 | 0.352 | 0.351 | 0.351 | 0.361 | 0.352 | 14/26 |
| beir-scifact | 300 | 0.795 | 0.794 | 0.799 | 0.803 | 0.800 | 22/21 |
| **mean excl. DL19 (7)** | | 0.645 | 0.640 | 0.646 | 0.647 | 0.648 | |

