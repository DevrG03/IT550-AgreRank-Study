Protocol A params tuned on DL19 (source, λ0, slope): {'const': ('dense', np.float64(0.4), 0), 'overlap@10': ('dense', np.float64(0.5), 0.3), 'overlap@20': ('dense', np.float64(0.4), 0), 'rbo.9': ('dense', np.float64(0.4), 0), 'nqc_bm25': ('dense', np.float64(0.4), 0), 'bm25_top1': ('dense', np.float64(0.4), 0), 'dense_top1': ('dense', np.float64(0.4), -0.3)}

nDCG@10 (A = tuned on DL19, B = 5-fold CV; const = best fixed (source, λ); † Holm p<.05 vs const of same protocol)
| collection | n | BM25 | dense | RM3 default (λ=.5) | A:const | A:overlap@20 | A:nqc_bm25 | B:const | B:overlap@20 | B:rbo.9 | B:nqc_bm25 | B:dense_top1 | oracle λ(q) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| beir-arguana | 1406 | 0.397 | 0.636 | 0.229 | 0.247 | 0.247 | 0.247 | 0.397 | 0.397 | 0.397 | 0.397 | 0.397 | 0.484 |
| beir-fiqa | 648 | 0.236 | 0.406 | 0.192 | 0.235 | 0.235 | 0.235 | 0.250 | 0.254 | 0.249 | 0.250 | 0.248 | 0.347 |
| beir-nfcorpus | 308 | 0.338 | 0.385 | 0.363 | 0.376 | 0.376 | 0.376 | 0.378 | 0.381 | 0.376 | 0.377 | 0.377 | 0.456 |
| beir-scidocs | 1000 | 0.149 | 0.217 | 0.149 | 0.176 | 0.176 | 0.176 | 0.178 | 0.176 | 0.177 | 0.177 | 0.177 | 0.242 |
| beir-scifact | 300 | 0.679 | 0.741 | 0.646 | 0.618 | 0.618 | 0.618 | 0.707 | 0.715 | 0.718 | 0.706 | 0.708 | 0.794 |
| beir-trec-covid | 50 | 0.595 | 0.781 | 0.593 | 0.726 | 0.726 | 0.726 | 0.715 | 0.717 | 0.712 | 0.716 | 0.716 | 0.849 |
| beir-webis-touche2020 | 49 | 0.442 | 0.257 | 0.481 | 0.463 | 0.463 | 0.463 | 0.467 | 0.459 | 0.467 | 0.462 | 0.465 | 0.584 |
| dl19-passage | 43 | 0.506 | 0.702 | 0.521 | 0.666 | 0.666 | 0.666 | 0.666 | 0.666 | 0.662 | 0.662 | 0.665 | 0.725 |
| dl20-passage | 54 | 0.480 | 0.677 | 0.490 | 0.619 | 0.619 | 0.619 | 0.615 | 0.599 | 0.608 | 0.616 | 0.606 | 0.727 |
A:overlap@10   mean Δ vs const +0.0098  positive on 7/8
A:overlap@20   mean Δ vs const +0.0000  positive on 0/8
A:rbo.9        mean Δ vs const +0.0000  positive on 0/8
A:nqc_bm25     mean Δ vs const +0.0000  positive on 0/8
A:bm25_top1    mean Δ vs const +0.0000  positive on 0/8
A:dense_top1   mean Δ vs const +0.0016  positive on 4/8
B:overlap@10   mean Δ vs const -0.0013  positive on 3/9
B:overlap@20   mean Δ vs const -0.0010  positive on 4/9
B:rbo.9        mean Δ vs const -0.0006  positive on 2/9
B:nqc_bm25     mean Δ vs const -0.0012  positive on 3/9
B:bm25_top1    mean Δ vs const -0.0033  positive on 2/9
B:dense_top1   mean Δ vs const -0.0015  positive on 2/9
