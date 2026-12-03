# AgreRank Table 3 on the released diagnostic set (BGE-base instead of text-embedding-3-large)

Released: {'queries': 41, 'relevant': 56, 'types': {'single_chunk': 25, 'multi_chunk': 16}}; chunking 250 tokens → 1249 chunks (paper: 1,249).

| setting | relevant in both-high | dense-only | BM25-only | both-low | not retrieved | |both-high| per q | P(both-high) | P(dense top-m, same size) | share of named paper's chunks in both-high |
|---|---|---|---|---|---|---|---|---|---|
| as_released | 53/57 (93.0%) | 3.5% | 3.5% | 0.0% | 0.0% | 70 | 0.020 | 0.019 | 0.62 |
| pool100 | 45/57 (78.9%) | 1.8% | 12.3% | 7.0% | 0.0% | 16 | 0.073 | 0.066 | 0.26 |
| no_title | 43/57 (75.4%) | 5.3% | 10.5% | 5.3% | 3.5% | 46 | 0.020 | 0.020 | 0.29 |

Paper Table 3: both-high 141/145 (97 %), dense-only 0.7 %, BM25-only 1.4 %, neither 0.7 %.
