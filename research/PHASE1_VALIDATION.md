# Phase 1: AgreRank re-implementation and validation (V1–V8)

Base paper: AgreRank (Subedi & Shen, SIGIR 2026). All numbers are nDCG@10 unless stated. Significance uses a paired
t-test with Holm correction within each dataset (* = p_holm < .05). Setup: BGE-base-en-v1.5 (prebuilt Pyserini index
vectors), BM25 (Pyserini), cross-encoder ms-marco-MiniLM-L-12-v2, rerank depth 200. "Pool mode" re-scores the BM25
top-1000; "full mode" re-queries the full 8.8M-passage MS MARCO index (Kaggle T4).
Details and every decision are in LAB_NOTEBOOK.md; the raw numbers are in `results/`.

## Verdicts

| Check | Paper claim | Our result | Verdict |
|---|---|---|---|
| V1 | Baselines are standard | Every BM25, RM3 and BGE run (DL19/20, 7 BEIR sets, full-corpus MS MARCO) matches Pyserini 2CR to 4 decimals | **Reproduced** |
| V2 | Low BM25 numbers (.254/.132) are real | `rank_bm25` on the pool (what the released code uses) is worse than Pyserini BM25 on 8/9 sets (significant on 6; DL19 −29 %, DL20 −23 %); ArguAna is the exception (+12 %) | **Artefact confirmed**: the paper's BM25 baseline is weakened |
| V3 | AgreRank beats RRF+CE / Dense+CE by 3–6 % | DL19/20 pool: n.s. (−3.3 % … +1.6 %). DL19/20 full corpus: n.s. (−0.5 %, −2.6 %). BEIR: significant gains over pure CE on 6/7 sets (+2.5 % … +43 %), but vs Dense+CE-blend all 7 sets are n.s. (−0.4 % … +1.8 %) | **Not reproduced** |
| V4 | Consensus region holds 97 % of relevant docs | 96–97 % only on SciFact/ArguAna (≈1 relevant doc per query); 27–76 % elsewhere (DL19 65 %, DL20 69 %) | **Mostly not reproduced** |
| V5 | Fallback is rare (~10 %) | 0 % on DL and on 6/7 BEIR sets; 30 % on NFCorpus. Released code never applies the fallback | **Reproduced** (rarer than claimed) |
| V6 | Robust to τ, α, β; every component helps | Robust, yes: τ has no effect in [.5, .9]; α, β and seed count change nDCG@10 by ≤ .013 (n.s.). Ablation: removing consensus, weighting, gating or expansion is n.s. on DL19/20, with and without CE; in full mode too | **Robustness reproduced; component claims not reproduced** |
| V7 | Gain is not just CE interpolation | Dense+CE with the same γ = .5 blend matches AgreRank+CE everywhere (n.s.); with α = 1 AgreRank+CE *is* Dense+CE-blend | **Gain explained by the blend** |
| V8 | Paper and released code describe the same method | They differ in 6 ways: seed set, fallback, no ANN re-query, CE fusion (gaps 10–13 in research/AGRERANK_GAPS.md), plus rank_bm25 and the percentile definition. Scores differ by ≤ .03 and neither variant is consistently better | **Different methods, similar scores** |

## Main numbers

**TREC DL (pool mode / full corpus)**

| System | DL19 pool | DL20 pool | DL19 full | DL20 full |
|---|---|---|---|---|
| BM25 | .5058 | .4796 | .5058 | .4796 |
| Dense (BGE) | .6995 | .6728 | .7016 | .6768 |
| RRF | .6682 | .6184 | .6848 | .6310 |
| AgreRank-paper | .7044 | .6753 | .7296 | .6803 |
| Dense+CE | .7549 | .7369 | .7520 | .7418 |
| RRF+CE | .7556 | .7381 | .7546 | .7426 |
| Dense+CE-blend | .7287 | .7162 | .7376 | .7229 |
| AgreRank-paper+CE | .7305 | .7169 | .7480 | .7226 |
| AgreRank-code+CE | .7552 | .7486 | — | — |

**BEIR (pool mode)**

| Dataset | BM25 | Dense | RRF | AgreRank-p | Dense+CE | Dense+CE-blend | AgreRank-p+CE |
|---|---|---|---|---|---|---|---|
| TREC-COVID | .5947 | .8076 | .7968 | .8409 | .7543 | .8161 | .8311 |
| Touché-2020 | .4422 | .2655 | .3852 | .2583 | .2595 | .2721 | .2757 |
| SciFact | .6789 | .7460 | .7405 | .7405 | .6884 | .7134 | .7107 |
| NFCorpus | .3218 | .3642 | .3577 | .3633 | .3285 | .3495 | .3517 |
| FiQA | .2361 | .4062 | .3533 | .4020 | .3680 | .3843 | .3845 |
| SciDocs | .1490 | .2156 | .1934 | .2160 | .1692 | .1837 | .1843 |
| ArguAna | .3970 | .6395 | .5608 | .6400 | .3034 | .4338 | .4349 |

Cross-encoder scores for FiQA, SciDocs and ArguAna were computed on Kaggle (T4, fp32; matches the Mac to 4e-6).
On 6 of 7 BEIR sets the MS MARCO cross-encoder is *worse* than BGE alone (ArguAna .30 vs .64), which is why any
γ-blend beats pure CE.

## What this means for the project
1. Without a CE, AgreRank is a dense pseudo-relevance-feedback step. It equals Dense on most sets, with one significant
   gain (TREC-COVID, where seed precision is .81) and one large loss vs RRF (Touché).
2. With a CE, the reported gains come from interpolating the CE with the first-stage score, not from agreement.
3. The agreement signal only helps when the seeds are actually relevant (seed precision .81 on TREC-COVID vs
   .06–.50 elsewhere), and fewer seeds work better. This is the opening for Phases 2–6: use agreement to *select*
   the feedback and set its *strength* per query, instead of using it as a fixed seed filter.

## Phase 1E — stronger open encoders + the paper's own topics (DL21/22, MS MARCO v2)
Pool mode (BM25 top-1000, 2CR-exact BM25: DL21 .4458, DL22 .2692). Encoders: BGE-base, BGE-large, gte-large-en-v1.5,
Stella-400M v5, Qwen3-Embedding-4B (fp16). Full table: results/phase1e_summary.md.

| Check | Result |
|---|---|
| AgreRank+CE vs Dense+CE-blend (V7 generalised) | 0/21 pools significant (Holm); mean Δ +.0015 |
| AgreRank+CE vs Dense+CE / RRF+CE | 0/21 significant; mean Δ −.006 / −.007 |
| Paper DL22 AgreRank .627 | reproduced with Qwen3-4B (.618), but Dense+CE-blend gets .625 |
| Paper Table 6c DL22 @500 (RRF+CE .505 vs AgreRank .579) | not reproduced: RRF+CE .562 vs AgreRank+CE .549 (bge-large) |
| Verdict | The reported gain comes from the γ=.5 CE blend and the paper's weak BM25, not from agreement-based PRF, regardless of encoder. |
