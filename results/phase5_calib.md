# Phase 5 — label-free per-collection calibration (synthetic queries)

Run: runs/kaggle_5/phase5. Fixed config tuned with labels on dl19-passage: ('minilm', 100, 0.8). † Holm p<.05 vs fixed(DL19).

## nDCG@10 on the real queries

| collection | n | dense | minilm γ1 | minilm γ.5 | qwen γ.7 | fixed(DL19) | syn-std | syn-std 1SE | syn-hard | syn-hard 1SE | syn-both | syn-both 1SE | syn-hard+match | syn-both+match | oracle |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| dl19-passage | 43 | 0.702 | 0.752 | 0.740 | 0.740 | 0.768 | 0.730† | 0.763 | 0.765 | 0.765 | 0.765 | 0.765 | 0.765 | 0.765 | 0.768 |
| dl20-passage | 54 | 0.677 | 0.744 | 0.716 | 0.713 | 0.746 | 0.699† | 0.745 | 0.750 | 0.750 | 0.750 | 0.750 | 0.750 | 0.750 | 0.753 |
| beir-scifact | 300 | 0.741 | 0.691 | 0.756 | 0.783 | 0.727 | 0.739 | 0.744 | 0.782† | 0.773† | 0.782† | 0.739 | 0.782† | 0.782† | 0.783 |
| beir-nfcorpus | 308 | 0.385 | 0.337 | 0.386 | 0.415 | 0.366 | 0.375† | 0.375† | 0.409† | 0.396† | 0.412† | 0.396† | 0.415† | 0.415† | 0.415 |
| beir-arguana | 1406 | 0.638 | 0.326 | 0.583 | 0.714 | 0.437 | 0.704† | 0.714† | 0.715† | 0.711† | 0.704† | 0.714† | 0.711† | 0.704† | 0.715 |
| beir-fiqa | 648 | 0.406 | 0.381 | 0.425 | 0.458 | 0.413 | 0.453† | 0.453† | 0.462† | 0.462† | 0.453† | 0.453† | 0.462† | 0.453† | 0.462 |
| beir-scidocs | 1000 | 0.217 | 0.177 | 0.221 | 0.233 | 0.201 | 0.228† | 0.196 | 0.220† | 0.214† | 0.228† | 0.211† | 0.220† | 0.228† | 0.233 |
| beir-trec-covid | 50 | 0.780 | 0.789 | 0.817 | 0.864 | 0.821 | 0.889† | 0.878† | 0.887† | 0.799 | 0.887† | 0.887† | 0.809 | 0.887† | 0.889 |
| beir-webis-touche2020 | 49 | 0.257 | 0.263 | 0.277 | 0.298 | 0.272 | 0.288 | 0.268 | 0.300 | 0.291 | 0.288 | 0.274 | 0.297 | 0.297 | 0.300 |
| **mean (excl. dl19-passage)** | | **0.513** | **0.464** | **0.522** | **0.560** | **0.498** | **0.547** | **0.547** | **0.565** | **0.549** | **0.563** | **0.553** | **0.556** | **0.564** | **0.569** |

## What was selected, and how good a proxy the synthetic queries are

| collection | variant | syn n | dense RR@10 (syn) | selected (reranker, M, γ) | 1-SE rule | oracle | regret | proxy Spearman |
|---|---|---|---|---|---|---|---|---|
| dl19-passage | std | 200 | 0.40 | ('qwen', 100, 0.9) | ('minilm', 50, 0.8) | ('minilm', 100, 0.8) | 0.037 | 0.78 |
| dl19-passage | hard | 200 | 0.38 | ('minilm', 100, 0.9) | ('minilm', 100, 0.9) | ('minilm', 100, 0.8) | 0.003 | 0.80 |
| dl19-passage | hard+match | 200 | 0.41 | ('minilm', 100, 0.9) | ('minilm', 100, 0.9) | ('minilm', 100, 0.8) | 0.003 | 0.68 |
| dl19-passage | both | 400 | 0.39 | ('minilm', 100, 0.9) | ('minilm', 100, 0.9) | ('minilm', 100, 0.8) | 0.003 | 0.81 |
| dl19-passage | both+match | 400 | 0.39 | ('minilm', 100, 0.9) | ('minilm', 100, 0.9) | ('minilm', 100, 0.8) | 0.003 | 0.77 |
| dl20-passage | std | 200 | 0.40 | ('qwen', 100, 0.9) | ('minilm', 50, 0.8) | ('minilm', 50, 0.9) | 0.054 | 0.71 |
| dl20-passage | hard | 200 | 0.38 | ('minilm', 100, 0.9) | ('minilm', 100, 0.9) | ('minilm', 50, 0.9) | 0.004 | 0.74 |
| dl20-passage | hard+match | 200 | 0.44 | ('minilm', 100, 0.9) | ('minilm', 100, 0.9) | ('minilm', 50, 0.9) | 0.004 | 0.72 |
| dl20-passage | both | 400 | 0.39 | ('minilm', 100, 0.9) | ('minilm', 100, 0.9) | ('minilm', 50, 0.9) | 0.004 | 0.74 |
| dl20-passage | both+match | 400 | 0.41 | ('minilm', 100, 0.9) | ('minilm', 100, 0.9) | ('minilm', 50, 0.9) | 0.004 | 0.74 |
| beir-scifact | std | 200 | 0.97 | ('minilm', 10, 0.8) | ('minilm', 10, 0.7) | ('qwen', 100, 0.7) | 0.045 | 0.15 |
| beir-scifact | hard | 200 | 0.93 | ('qwen', 20, 0.9) | ('qwen', 10, 0.8) | ('qwen', 100, 0.7) | 0.001 | 0.53 |
| beir-scifact | hard+match | 200 | 0.77 | ('qwen', 20, 0.9) | ('qwen', 20, 0.9) | ('qwen', 100, 0.7) | 0.001 | 0.67 |
| beir-scifact | both | 400 | 0.95 | ('qwen', 100, 0.8) | ('minilm', 10, 0.8) | ('qwen', 100, 0.7) | 0.001 | 0.40 |
| beir-scifact | both+match | 400 | 0.79 | ('qwen', 20, 0.9) | ('qwen', 20, 0.9) | ('qwen', 100, 0.7) | 0.001 | 0.50 |
| beir-nfcorpus | std | 200 | 0.89 | ('minilm', 20, 0.9) | ('minilm', 20, 0.9) | ('qwen', 100, 0.7) | 0.039 | 0.07 |
| beir-nfcorpus | hard | 200 | 0.86 | ('qwen', 20, 0.9) | ('qwen', 10, 1.0) | ('qwen', 100, 0.7) | 0.006 | 0.82 |
| beir-nfcorpus | hard+match | 200 | 0.70 | ('qwen', 100, 0.7) | ('qwen', 100, 0.7) | ('qwen', 100, 0.7) | 0.000 | 0.57 |
| beir-nfcorpus | both | 400 | 0.88 | ('qwen', 50, 0.9) | ('qwen', 10, 1.0) | ('qwen', 100, 0.7) | 0.003 | 0.65 |
| beir-nfcorpus | both+match | 400 | 0.60 | ('qwen', 100, 0.7) | ('qwen', 100, 0.7) | ('qwen', 100, 0.7) | 0.000 | 0.20 |
| beir-arguana | std | 200 | 0.72 | ('qwen', 100, 0.9) | ('qwen', 100, 0.7) | ('qwen', 100, 0.8) | 0.011 | 0.69 |
| beir-arguana | hard | 200 | 0.77 | ('qwen', 100, 0.8) | ('qwen', 50, 0.7) | ('qwen', 100, 0.8) | 0.000 | 0.64 |
| beir-arguana | hard+match | 200 | 0.82 | ('qwen', 50, 0.7) | ('qwen', 50, 0.7) | ('qwen', 100, 0.8) | 0.004 | 0.55 |
| beir-arguana | both | 400 | 0.75 | ('qwen', 100, 0.9) | ('qwen', 100, 0.7) | ('qwen', 100, 0.8) | 0.011 | 0.67 |
| beir-arguana | both+match | 400 | 0.79 | ('qwen', 100, 0.9) | ('qwen', 100, 0.9) | ('qwen', 100, 0.8) | 0.011 | 0.67 |
| beir-fiqa | std | 200 | 0.54 | ('qwen', 100, 0.9) | ('qwen', 100, 0.9) | ('qwen', 100, 0.8) | 0.009 | 0.45 |
| beir-fiqa | hard | 200 | 0.51 | ('qwen', 100, 0.8) | ('qwen', 100, 0.8) | ('qwen', 100, 0.8) | 0.000 | 0.70 |
| beir-fiqa | hard+match | 200 | 0.53 | ('qwen', 100, 0.8) | ('qwen', 100, 0.8) | ('qwen', 100, 0.8) | 0.000 | 0.68 |
| beir-fiqa | both | 400 | 0.52 | ('qwen', 100, 0.9) | ('qwen', 100, 0.9) | ('qwen', 100, 0.8) | 0.009 | 0.56 |
| beir-fiqa | both+match | 400 | 0.54 | ('qwen', 100, 0.9) | ('qwen', 100, 0.9) | ('qwen', 100, 0.8) | 0.009 | 0.53 |
| beir-scidocs | std | 200 | 0.90 | ('qwen', 100, 0.9) | ('minilm', 20, 1.0) | ('qwen', 100, 0.7) | 0.005 | 0.03 |
| beir-scidocs | hard | 200 | 0.84 | ('qwen', 50, 1.0) | ('minilm', 10, 0.9) | ('qwen', 100, 0.7) | 0.013 | 0.10 |
| beir-scidocs | hard+match | 200 | 0.77 | ('qwen', 50, 1.0) | ('qwen', 50, 1.0) | ('qwen', 100, 0.7) | 0.013 | 0.24 |
| beir-scidocs | both | 400 | 0.87 | ('qwen', 100, 0.9) | ('minilm', 10, 1.0) | ('qwen', 100, 0.7) | 0.005 | 0.06 |
| beir-scidocs | both+match | 400 | 0.78 | ('qwen', 50, 0.9) | ('qwen', 50, 0.9) | ('qwen', 100, 0.7) | 0.005 | 0.20 |
| beir-trec-covid | std | 200 | 0.69 | ('qwen', 100, 1.0) | ('qwen', 50, 0.9) | ('qwen', 100, 1.0) | 0.000 | 0.75 |
| beir-trec-covid | hard | 200 | 0.58 | ('qwen', 100, 0.9) | ('minilm', 10, 0.6) | ('qwen', 100, 1.0) | 0.002 | 0.57 |
| beir-trec-covid | hard+match | 200 | 0.59 | ('minilm', 100, 0.9) | ('minilm', 100, 0.9) | ('qwen', 100, 1.0) | 0.080 | 0.43 |
| beir-trec-covid | both | 400 | 0.63 | ('qwen', 100, 0.9) | ('qwen', 100, 0.9) | ('qwen', 100, 1.0) | 0.002 | 0.71 |
| beir-trec-covid | both+match | 400 | 0.61 | ('qwen', 100, 0.9) | ('qwen', 100, 0.9) | ('qwen', 100, 1.0) | 0.002 | 0.68 |
| beir-webis-touche2020 | std | 200 | 0.25 | ('qwen', 100, 0.9) | ('minilm', 10, 1.0) | ('qwen', 100, 0.8) | 0.011 | 0.60 |
| beir-webis-touche2020 | hard | 200 | 0.23 | ('qwen', 100, 0.8) | ('qwen', 20, 0.8) | ('qwen', 100, 0.8) | 0.000 | 0.85 |
| beir-webis-touche2020 | hard+match | 200 | 0.25 | ('qwen', 50, 0.7) | ('qwen', 50, 0.7) | ('qwen', 100, 0.8) | 0.003 | 0.17 |
| beir-webis-touche2020 | both | 400 | 0.24 | ('qwen', 100, 0.9) | ('minilm', 50, 0.7) | ('qwen', 100, 0.8) | 0.011 | 0.77 |
| beir-webis-touche2020 | both+match | 400 | 0.22 | ('qwen', 50, 0.7) | ('qwen', 50, 0.7) | ('qwen', 100, 0.8) | 0.003 | 0.22 |

## Paired tests (Δ nDCG@10, Holm over collections)

- **syn-both 1SE vs dense**: mean Δ +0.0401 over 8 test collections (6 positive); significant: dl19-passage +0.064, dl20-passage +0.073, beir-nfcorpus +0.011, beir-arguana +0.076, beir-fiqa +0.046, beir-trec-covid +0.106
- **syn-both 1SE vs fixed(DL19)**: mean Δ +0.0549 over 8 test collections (8 positive); significant: beir-nfcorpus +0.029, beir-arguana +0.277, beir-fiqa +0.039, beir-scidocs +0.010, beir-trec-covid +0.066
- **syn-both 1SE vs minilm γ1**: mean Δ +0.0892 over 8 test collections (8 positive); significant: beir-scifact +0.048, beir-nfcorpus +0.058, beir-arguana +0.388, beir-fiqa +0.072, beir-scidocs +0.034, beir-trec-covid +0.098
- **syn-both 1SE vs qwen γ.7**: mean Δ -0.0070 over 8 test collections (2 positive); significant: dl20-passage +0.037, beir-scifact -0.045, beir-nfcorpus -0.019, beir-scidocs -0.022, beir-trec-covid +0.023
- **syn-both vs dense**: mean Δ +0.0501 over 8 test collections (8 positive); significant: dl19-passage +0.064, dl20-passage +0.073, beir-scifact +0.041, beir-nfcorpus +0.027, beir-arguana +0.065, beir-fiqa +0.046, beir-scidocs +0.011, beir-trec-covid +0.106
- **syn-both vs fixed(DL19)**: mean Δ +0.0649 over 8 test collections (8 positive); significant: beir-scifact +0.056, beir-nfcorpus +0.046, beir-arguana +0.267, beir-fiqa +0.039, beir-scidocs +0.027, beir-trec-covid +0.066
- **syn-both vs minilm γ1**: mean Δ +0.0992 over 8 test collections (8 positive); significant: beir-scifact +0.091, beir-nfcorpus +0.074, beir-arguana +0.377, beir-fiqa +0.072, beir-scidocs +0.051, beir-trec-covid +0.098
- **syn-both vs qwen γ.7**: mean Δ +0.0031 over 8 test collections (2 positive); significant: dl20-passage +0.037, beir-arguana -0.011, beir-scidocs -0.005, beir-trec-covid +0.023
- **syn-both+match 1SE vs dense**: mean Δ +0.0516 over 8 test collections (8 positive); significant: dl19-passage +0.064, dl20-passage +0.073, beir-scifact +0.041, beir-nfcorpus +0.030, beir-arguana +0.065, beir-fiqa +0.046, beir-scidocs +0.011, beir-trec-covid +0.106, beir-webis-touche2020 +0.040
- **syn-both+match 1SE vs fixed(DL19)**: mean Δ +0.0664 over 8 test collections (8 positive); significant: beir-scifact +0.055, beir-nfcorpus +0.049, beir-arguana +0.267, beir-fiqa +0.039, beir-scidocs +0.027, beir-trec-covid +0.066
- **syn-both+match 1SE vs minilm γ1**: mean Δ +0.1007 over 8 test collections (8 positive); significant: beir-scifact +0.091, beir-nfcorpus +0.077, beir-arguana +0.377, beir-fiqa +0.072, beir-scidocs +0.051, beir-trec-covid +0.098
- **syn-both+match 1SE vs qwen γ.7**: mean Δ +0.0045 over 8 test collections (2 positive); significant: dl20-passage +0.037, beir-arguana -0.011, beir-scidocs -0.005, beir-trec-covid +0.023
- **syn-both+match vs dense**: mean Δ +0.0516 over 8 test collections (8 positive); significant: dl19-passage +0.064, dl20-passage +0.073, beir-scifact +0.041, beir-nfcorpus +0.030, beir-arguana +0.065, beir-fiqa +0.046, beir-scidocs +0.011, beir-trec-covid +0.106, beir-webis-touche2020 +0.040
- **syn-both+match vs fixed(DL19)**: mean Δ +0.0664 over 8 test collections (8 positive); significant: beir-scifact +0.055, beir-nfcorpus +0.049, beir-arguana +0.267, beir-fiqa +0.039, beir-scidocs +0.027, beir-trec-covid +0.066
- **syn-both+match vs minilm γ1**: mean Δ +0.1007 over 8 test collections (8 positive); significant: beir-scifact +0.091, beir-nfcorpus +0.077, beir-arguana +0.377, beir-fiqa +0.072, beir-scidocs +0.051, beir-trec-covid +0.098
- **syn-both+match vs qwen γ.7**: mean Δ +0.0045 over 8 test collections (2 positive); significant: dl20-passage +0.037, beir-arguana -0.011, beir-scidocs -0.005, beir-trec-covid +0.023
- **syn-hard 1SE vs dense**: mean Δ +0.0367 over 8 test collections (7 positive); significant: dl19-passage +0.064, dl20-passage +0.073, beir-scifact +0.032, beir-nfcorpus +0.011, beir-arguana +0.072, beir-fiqa +0.055, beir-trec-covid +0.019, beir-webis-touche2020 +0.034
- **syn-hard 1SE vs fixed(DL19)**: mean Δ +0.0515 over 8 test collections (7 positive); significant: beir-scifact +0.047, beir-nfcorpus +0.029, beir-arguana +0.274, beir-fiqa +0.049, beir-scidocs +0.012
- **syn-hard 1SE vs minilm γ1**: mean Δ +0.0858 over 8 test collections (8 positive); significant: beir-scifact +0.082, beir-nfcorpus +0.058, beir-arguana +0.384, beir-fiqa +0.081, beir-scidocs +0.036
- **syn-hard 1SE vs qwen γ.7**: mean Δ -0.0104 over 8 test collections (2 positive); significant: dl20-passage +0.037, beir-nfcorpus -0.019, beir-scidocs -0.019, beir-trec-covid -0.065
- **syn-hard vs dense**: mean Δ +0.0527 over 8 test collections (8 positive); significant: dl19-passage +0.064, dl20-passage +0.073, beir-scifact +0.041, beir-nfcorpus +0.024, beir-arguana +0.076, beir-fiqa +0.055, beir-trec-covid +0.106, beir-webis-touche2020 +0.042
- **syn-hard vs fixed(DL19)**: mean Δ +0.0675 over 8 test collections (8 positive); significant: beir-scifact +0.055, beir-nfcorpus +0.043, beir-arguana +0.277, beir-fiqa +0.049, beir-scidocs +0.019, beir-trec-covid +0.066
- **syn-hard vs minilm γ1**: mean Δ +0.1018 over 8 test collections (8 positive); significant: beir-scifact +0.091, beir-nfcorpus +0.071, beir-arguana +0.388, beir-fiqa +0.081, beir-scidocs +0.043, beir-trec-covid +0.098
- **syn-hard vs qwen γ.7**: mean Δ +0.0057 over 8 test collections (5 positive); significant: dl20-passage +0.037, beir-scidocs -0.013, beir-trec-covid +0.023
- **syn-hard+match 1SE vs dense**: mean Δ +0.0429 over 8 test collections (8 positive); significant: dl19-passage +0.064, dl20-passage +0.073, beir-scifact +0.041, beir-nfcorpus +0.030, beir-arguana +0.072, beir-fiqa +0.055, beir-webis-touche2020 +0.040
- **syn-hard+match 1SE vs fixed(DL19)**: mean Δ +0.0577 over 8 test collections (7 positive); significant: beir-scifact +0.055, beir-nfcorpus +0.049, beir-arguana +0.274, beir-fiqa +0.049, beir-scidocs +0.019
- **syn-hard+match 1SE vs minilm γ1**: mean Δ +0.0920 over 8 test collections (8 positive); significant: beir-scifact +0.091, beir-nfcorpus +0.077, beir-arguana +0.384, beir-fiqa +0.081, beir-scidocs +0.043, beir-trec-covid +0.020
- **syn-hard+match 1SE vs qwen γ.7**: mean Δ -0.0041 over 8 test collections (2 positive); significant: dl20-passage +0.037, beir-scidocs -0.013
- **syn-hard+match vs dense**: mean Δ +0.0429 over 8 test collections (8 positive); significant: dl19-passage +0.064, dl20-passage +0.073, beir-scifact +0.041, beir-nfcorpus +0.030, beir-arguana +0.072, beir-fiqa +0.055, beir-webis-touche2020 +0.040
- **syn-hard+match vs fixed(DL19)**: mean Δ +0.0577 over 8 test collections (7 positive); significant: beir-scifact +0.055, beir-nfcorpus +0.049, beir-arguana +0.274, beir-fiqa +0.049, beir-scidocs +0.019
- **syn-hard+match vs minilm γ1**: mean Δ +0.0920 over 8 test collections (8 positive); significant: beir-scifact +0.091, beir-nfcorpus +0.077, beir-arguana +0.384, beir-fiqa +0.081, beir-scidocs +0.043, beir-trec-covid +0.020
- **syn-hard+match vs qwen γ.7**: mean Δ -0.0041 over 8 test collections (2 positive); significant: dl20-passage +0.037, beir-scidocs -0.013
- **syn-std 1SE vs dense**: mean Δ +0.0340 over 8 test collections (6 positive); significant: dl19-passage +0.062, dl20-passage +0.068, beir-arguana +0.076, beir-fiqa +0.046, beir-scidocs -0.021, beir-trec-covid +0.098
- **syn-std 1SE vs fixed(DL19)**: mean Δ +0.0488 over 8 test collections (5 positive); significant: beir-nfcorpus +0.009, beir-arguana +0.277, beir-fiqa +0.039, beir-trec-covid +0.057
- **syn-std 1SE vs minilm γ1**: mean Δ +0.0831 over 8 test collections (8 positive); significant: beir-scifact +0.053, beir-nfcorpus +0.038, beir-arguana +0.388, beir-fiqa +0.072, beir-scidocs +0.019, beir-trec-covid +0.089
- **syn-std 1SE vs qwen γ.7**: mean Δ -0.0130 over 8 test collections (2 positive); significant: dl20-passage +0.032, beir-scifact -0.039, beir-nfcorpus -0.039, beir-scidocs -0.037
- **syn-std vs dense**: mean Δ +0.0341 over 8 test collections (6 positive); significant: beir-arguana +0.065, beir-fiqa +0.046, beir-scidocs +0.011, beir-trec-covid +0.109
- **syn-std vs fixed(DL19)**: mean Δ +0.0489 over 8 test collections (7 positive); significant: dl19-passage -0.037, dl20-passage -0.047, beir-nfcorpus +0.009, beir-arguana +0.267, beir-fiqa +0.039, beir-scidocs +0.027, beir-trec-covid +0.068
- **syn-std vs minilm γ1**: mean Δ +0.0832 over 8 test collections (7 positive); significant: dl20-passage -0.045, beir-scifact +0.048, beir-nfcorpus +0.038, beir-arguana +0.377, beir-fiqa +0.072, beir-scidocs +0.051, beir-trec-covid +0.100
- **syn-std vs qwen γ.7**: mean Δ -0.0129 over 8 test collections (1 positive); significant: beir-scifact -0.045, beir-nfcorpus -0.039, beir-arguana -0.011, beir-scidocs -0.005
